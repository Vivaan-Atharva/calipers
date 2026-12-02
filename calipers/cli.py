"""calipers command line.

    calipers build   --set pilot --n 20 --difficulty 1 [--families F1,F2] [--seed 1]
    calipers check   --set pilot                  # manifest + regenerate every task and compare bytes
    calipers rebuild --set final [--out DIR]      # rebuild from build_config.json, compare manifest.sha256
    calipers eval    --tasks tasks/pilot/tasks.jsonl --out results/pilot --models g35l,scout --runs 10
    calipers certify --results results/pilot --tasks tasks/pilot
    calipers report  --results results/pilot --tasks tasks/pilot [--out report.html]
    calipers keys                                 # paste API keys once (hidden); saved to .env
    calipers mutate  --set final                  # mutation testing (wrong answers + planted bugs)
    calipers demo    --seed 4417
    calipers dial sweep  --set dial --n 8                    # same strips, one knob easy -> hard
    calipers dial fit    --results results/dial --tasks dial # accuracy curve per model
    calipers dial target --results results/dial --model g35l --axis noise --acc 0.3 --n 20 --set noise_g35l_30
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _tasks_dir(name_or_path: str) -> Path:
    p = Path(name_or_path)
    if p.exists() or "/" in name_or_path:
        return p
    return ROOT / "tasks" / name_or_path


def cmd_build(a) -> int:
    from calipers.gen.task import build_set
    out = _tasks_dir(a.set)
    if out.exists() and any(out.iterdir()):
        if not a.force:
            print(f"{out} is not empty; pass --force to overwrite", file=sys.stderr)
            return 2
        shutil.rmtree(out)
    fams = a.families.split(",") if a.families else None
    diffs = [int(x) for x in str(a.difficulty).split(",")]
    funnel = build_set(out, a.n, fams, diffs, a.seed, validate=not a.no_validate)
    print(json.dumps({k: funnel[k] for k in ("generated", "passed_all", "pre_validation_rejects")}))
    return 0


def cmd_rebuild(a) -> int:
    from calipers.gen.task import build_set, compare_manifests
    src = _tasks_dir(a.set)
    cfg = json.loads((src / "build_config.json").read_text())
    out = Path(a.out) if a.out else Path(tempfile.mkdtemp(prefix="calipers_rebuild_"))
    if out.exists() and any(out.iterdir()):
        shutil.rmtree(out)
    kind = cfg.get("kind", "standard")
    if kind == "dial_sweep":
        from calipers.dial.sweep import build_sweep
        build_sweep(out, cfg["axes"], cfg["n_per_level"], cfg["seed0"], cfg.get("validate", True),
                    log=lambda *x: None)
    elif kind == "dial_target":
        from calipers.dial.sweep import build_target
        build_target(out, cfg["axis"], cfg["value"], cfg["n"], cfg["seed0"], cfg.get("validate", True),
                     target=cfg.get("target"), log=lambda *x: None)
    else:
        build_set(out, cfg["n_per_family"], cfg["families"], cfg["difficulties"], cfg["seed0"],
                  validate=cfg.get("validate", True), log=lambda *x: None)
    diffs = compare_manifests(src / "manifest.sha256", out / "manifest.sha256")
    if diffs:
        print(f"REBUILD MISMATCH ({len(diffs)} files):")
        for d in diffs[:20]:
            print("  " + d)
        return 1
    n = len((out / "manifest.sha256").read_text().splitlines())
    print(f"REBUILD OK: {n} files byte-identical to {src / 'manifest.sha256'} (rebuilt in {out})")
    return 0


def cmd_check(a) -> int:
    """Verify file hashes, then regenerate each task from its seed and compare image bytes + checks."""
    from PIL import Image
    from calipers.gen.task import build_one, compare_manifests, write_manifest
    src = _tasks_dir(a.set)
    tmp = Path(tempfile.mkdtemp(prefix="calipers_check_"))
    shutil.copy(src / "manifest.sha256", tmp / "orig.sha256")
    write_manifest(src)  # recompute in place, then compare to the saved one
    diffs = compare_manifests(tmp / "orig.sha256", src / "manifest.sha256")
    shutil.copy(tmp / "orig.sha256", src / "manifest.sha256")
    if diffs:
        print("files changed since build:", *diffs[:10], sep="\n  ")
        return 1
    bad = 0
    recs = [json.loads(l) for l in (src / "tasks.jsonl").read_text().splitlines() if l.strip()]
    for r in recs[: a.limit or None]:
        tweak = None
        if r.get("dial_axis"):
            from calipers.dial.axes import apply
            tweak = (lambda ax, v: (lambda sp: apply(ax, sp, v)))(r["dial_axis"], r["dial_value"])
        rec, img, *_rest, reason = build_one(r["family"], r["seed"], r["difficulty"], tweak=tweak)
        with Image.open(src / r["image"]) as saved:
            same = img is not None and saved.convert(img.mode).tobytes() == img.tobytes()
        if reason is not None or not same or rec["answer"] != r["answer"]:
            bad += 1
            print(f"  {r['task_id']}: reason={reason} same_pixels={same}")
    print(f"CHECK {'OK' if bad == 0 else 'FAILED'}: {len(recs[: a.limit or None]) - bad} tasks reproduce and pass V1-V3")
    return 0 if bad == 0 else 1


def cmd_eval(a, rest) -> int:
    from calipers.eval.run import main as eval_main
    return eval_main(rest) or 0


def cmd_certify(a) -> int:
    from calipers.certify.audit import run_audit
    tasks = _tasks_dir(a.tasks) / "tasks.jsonl" if a.tasks else None
    au = run_audit(a.results, tasks)
    print(au.get("headline", ""))
    if tasks and Path(tasks).exists():
        from calipers.certify.failures import run_failures
        fs = run_failures(a.results, tasks)
        for m, d in fs["by_model"].items():
            top = sorted(d["counts"].items(), key=lambda kv: -kv[1])[:3]
            print(f"  {m}: {d['wrong']} wrong of {d['graded']}; top: " + ", ".join(f"{k} {v}" for k, v in top))
    print(f"-> {Path(a.results) / 'certificate.csv'}, {Path(a.results) / 'audit.json'}")
    return 0


def cmd_report(a) -> int:
    from calipers.report.build import build_report
    out = Path(a.out) if a.out else Path(a.results) / "report.html"
    build_report(a.results, str(_tasks_dir(a.tasks)), str(out),
                 text_only_csv=a.text_only, human_csv=a.human)
    print(f"report -> {out}")
    return 0


def cmd_demo(a) -> int:
    from calipers.demo.build import build_demo
    out = build_demo(seed=a.seed, family=a.family, out_dir=a.out, live_model=a.model)
    print(f"demo -> {out}")
    return 0


def cmd_dial(a) -> int:
    from calipers.dial import sweep
    if a.dial_cmd == "sweep":
        out = _tasks_dir(a.set)
        if out.exists() and any(out.iterdir()):
            if not a.force:
                print(f"{out} is not empty; pass --force to overwrite", file=sys.stderr)
                return 2
            shutil.rmtree(out)
        axes = a.axes.split(",") if a.axes else ["noise", "p_amp", "avb_margin"]
        sweep.build_sweep(out, axes, a.n, a.seed)
        return 0
    if a.dial_cmd == "fit":
        from calipers.dial.fit import run_fit
        fit = run_fit(a.results, _tasks_dir(a.tasks), n_boot=a.boot)
        for ax, e in fit["axes"].items():
            for m, d in e["models"].items():
                t = d["targets"].get(f"{a.acc:g}") or next(iter(d["targets"].values()))
                print(f"{ax:11s} {m:28s} {d['trend']:15s} accuracy {t['target_acc']:.0%} at "
                      f"{e['knob']} = {t['value']:.3g} {e['unit']}  [{t['status']}]")
        print(f"-> {Path(a.results) / 'dial.json'}")
        return 0
    if a.dial_cmd == "target":
        from calipers.dial.fit import run_fit, target_info, _logistic  # noqa: F401
        import numpy as np
        from calipers.dial.axes import AXES, value_at
        fit_path = Path(a.results) / "dial.json"
        fit = json.loads(fit_path.read_text()) if fit_path.exists() else run_fit(a.results, _tasks_dir(a.tasks))
        e = fit["axes"][a.axis]
        model = next((m for m in e["models"] if a.model in m), None)
        if model is None:
            print(f"model {a.model!r} not in the fit for {a.axis}: {', '.join(e['models'])}", file=sys.stderr)
            return 2
        d = e["models"][model]
        info = d["targets"].get(f"{a.acc:g}")
        if info is None:   # target not precomputed: solve from the point fit
            ax = AXES[a.axis]
            pos = float(np.clip((np.log(a.acc / (1 - a.acc)) - d["a"]) / d["b"], 0, 1)) if d["b"] < 0 else 1.0
            info = {"status": "ok" if d["b"] < 0 else "no clear trend", "value": value_at(ax, pos), "target_acc": a.acc}
        print(f"{model}: {a.acc:.0%} accuracy predicted at {e['knob']} = {info['value']:.4g} {e['unit']} "
              f"[{info['status']}]")
        if not str(info["status"]).startswith("ok") and not a.force:
            print("target not reachable inside the swept range; pass --force to build at the nearest end anyway")
            return 1
        out = _tasks_dir(a.set)
        if out.exists() and any(out.iterdir()):
            shutil.rmtree(out)
        sweep.build_target(out, a.axis, round(info["value"], 4), a.n, a.seed,
                           target={"model": model, "target_acc": a.acc, "status": info["status"]})
        return 0
    return 2


def cmd_mutate(a) -> int:
    from calipers.validate import mutation
    out = Path(a.out)
    if a.layer in ("answers", "both"):
        r = mutation.run_answer_mutants(_tasks_dir(a.set), out, limit=a.limit)
        print(f"answer mutants: {r['killed']}/{r['n_mutants']} killed ({r['score']:.1%}); "
              f"V1 alone {r['v1_alone']:.1%}, V2 alone {r['v2_alone']:.1%} -> {out / 'answer_mutants.json'}")
    if a.layer in ("code", "both"):
        r = mutation.run_code_mutants(out)
        print(f"code mutants: {r['killed']}/{r['n_mutants']} killed ({r['score']:.1%}) -> {out / 'code_mutants.json'}")
    return 0


def cmd_keys(a) -> int:
    from calipers import keys
    if a.show:
        keys.show()
    else:
        keys.set_keys()
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    from calipers.keys import load_env
    load_env()  # API keys from .env (see `calipers keys`); shell variables take precedence
    p = argparse.ArgumentParser(prog="calipers", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build")
    b.add_argument("--set", default="pilot")
    b.add_argument("--n", type=int, default=20, help="accepted tasks per family per difficulty")
    b.add_argument("--difficulty", default="1", help="e.g. 1 or 0,1,2")
    b.add_argument("--families", default="")
    b.add_argument("--seed", type=int, default=1)
    b.add_argument("--no-validate", action="store_true")
    b.add_argument("--force", action="store_true")

    r = sub.add_parser("rebuild")
    r.add_argument("--set", default="final")
    r.add_argument("--out", default="")

    c = sub.add_parser("check")
    c.add_argument("--set", default="pilot")
    c.add_argument("--limit", type=int, default=0)

    sub.add_parser("eval", add_help=False)

    ce = sub.add_parser("certify")
    ce.add_argument("--results", required=True)
    ce.add_argument("--tasks", default="")

    rp = sub.add_parser("report")
    rp.add_argument("--results", required=True)
    rp.add_argument("--tasks", required=True)
    rp.add_argument("--out", default="")
    rp.add_argument("--text-only", default=None)
    rp.add_argument("--human", default=None)

    d = sub.add_parser("demo")
    d.add_argument("--seed", type=int, default=4417)
    d.add_argument("--family", default="F1")
    d.add_argument("--out", default=str(ROOT / "demo_out"))
    d.add_argument("--model", default="", help="model short name for a live call, e.g. g35l")

    mu = sub.add_parser("mutate", help="mutation testing: wrong answers vs V1/V2, planted bugs vs the tests")
    mu.add_argument("--layer", choices=["answers", "code", "both"], default="both")
    mu.add_argument("--set", default="final")
    mu.add_argument("--out", default=str(ROOT / "results" / "mutation"))
    mu.add_argument("--limit", type=int, default=0, help="answers layer: only the first N tasks")

    k = sub.add_parser("keys", help="enter API keys once (hidden input); saved to .env")
    k.add_argument("--show", action="store_true", help="show which keys are set (first 6 chars only)")

    dl = sub.add_parser("dial", help="difficulty dial: sweep, fit, target")
    dsub = dl.add_subparsers(dest="dial_cmd", required=True)
    ds = dsub.add_parser("sweep")
    ds.add_argument("--set", default="dial")
    ds.add_argument("--n", type=int, default=8, help="paired strips per axis (each built at every level)")
    ds.add_argument("--axes", default="")
    ds.add_argument("--seed", type=int, default=1)
    ds.add_argument("--force", action="store_true")
    df = dsub.add_parser("fit")
    df.add_argument("--results", required=True)
    df.add_argument("--tasks", default="dial")
    df.add_argument("--boot", type=int, default=400)
    df.add_argument("--acc", type=float, default=0.5)
    dt = dsub.add_parser("target")
    dt.add_argument("--results", required=True)
    dt.add_argument("--tasks", default="dial")
    dt.add_argument("--model", required=True)
    dt.add_argument("--axis", required=True)
    dt.add_argument("--acc", type=float, default=0.3, help="target accuracy, e.g. 0.3 = 70%% failure")
    dt.add_argument("--n", type=int, default=20)
    dt.add_argument("--set", required=True)
    dt.add_argument("--seed", type=int, default=1)
    dt.add_argument("--force", action="store_true")

    if argv and argv[0] == "eval":
        return cmd_eval(None, argv[1:])
    a = p.parse_args(argv)
    return {"build": cmd_build, "rebuild": cmd_rebuild, "check": cmd_check,
            "certify": cmd_certify, "report": cmd_report, "demo": cmd_demo, "dial": cmd_dial, "keys": cmd_keys,
            "mutate": cmd_mutate}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
