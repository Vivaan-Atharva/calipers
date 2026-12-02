"""Judge-facing demo page: ONE self-contained HTML file (calipers demo --seed N).

    build_demo(seed, family="F1", out_dir="demo_out", live_model="", payload=None) -> index.html path

Without ``payload`` the page is assembled live: build the task (timed per stage), run V1-V3,
optionally ask one model (30 s timeout, cached fallback), and read the certificate + flip
audit from a results dir. Every step has a fallback, so the demo never crashes on stage:
pre-built task -> cached checks -> cached model reply -> clearly labelled sample data.

    python -m calipers.demo.build --seed 4417 [--model g35l] [--results results/final] [--sample]
"""
from __future__ import annotations

import base64
import csv
import datetime as _dt
import importlib
import inspect
import io
import json
import math
import os
import re
import threading
import time
from pathlib import Path


def _font_css() -> str:
    from calipers.report.build import font_css
    return str(font_css()) + "\n"


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

FAMILY_NAMES = {"F1": "ventricular rate", "F2": "PR interval", "F3": "QRS duration",
                "F4": "QTc (Bazett)", "F5": "first-degree AV block rule", "F6": "ST deviation",
                "F7": "premature beats", "F8": "calibration trap"}
MODEL_ALIASES = {"g38": "gemini-3.8-flash", "g35l": "gemini-3.5-flash-lite",
                 "scout": "meta-llama/llama-4-scout-17b-16e-instruct", "qwen": "qwen3-vl:8b",
                 "nemo": "nemotron-3.5-super-vl"}
CHECK_TITLES = {"v1_neurokit": "V1 · Generator vs NeuroKit2", "v2_pixels": "V2 · Pixel re-measurement",
                "v3_ocr": "V3 · OCR of the printed calibration"}
LABELS_ORDER = ("HARD", "UNSTABLE", "EASY", "NO_DATA")


# ----------------------------------------------------------------------------- small helpers
def _plain(x):
    """JSON-safe copy: numpy -> python, NaN/inf -> None, tuples -> lists, URLs defanged."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_plain(v) for v in x]
    if hasattr(x, "item") and callable(getattr(x, "item")) and not isinstance(x, (str, bytes)):
        try:
            x = x.item()
        except (TypeError, ValueError):
            return str(x)
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, bytes):
        return None
    if isinstance(x, str):
        return re.sub(r"(?i)\b(https?):(?=//)", r"\1[:]", x)   # page must hold no http(s) URLs
    return x


def _try_import(name: str):
    try:
        return importlib.import_module(name)
    except Exception:
        return None


def _num(x):
    if x is None or isinstance(x, bool):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _truthy(x) -> bool:
    return str(x).strip().lower() in ("true", "1", "yes", "y", "t")


def _fmt(v, unit: str = "") -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "yes" if v else "no"
    f = _num(v)
    if f is None:
        return str(v)
    u = unit.lower()
    if u in ("ms",):
        s = f"{f:.0f}" if abs(f - round(f)) < 0.05 or abs(f) >= 100 else f"{f:.1f}"
    elif u in ("bpm",):
        s = f"{f:.1f}"
    elif u in ("mv",):
        s = f"{f:.3f}"
    elif u in ("mm", "s"):
        s = f"{f:.2f}".rstrip("0").rstrip(".") if abs(f) < 10 else f"{f:.1f}"
    elif float(f).is_integer():
        s = str(int(f))
    else:
        s = f"{f:.4g}"
    return f"{s} {unit}".strip()


def _wilson(k: float, n: int, z: float = 1.959964):
    if not n:
        return 0.0, 1.0
    p, z2 = k / n, z * z
    d = 1 + z2 / n
    c = (p + z2 / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / d
    return (0.0 if k == 0 else max(0.0, c - h)), (1.0 if k == n else min(1.0, c + h))


def _label(k, n):
    if not n:
        return "NO_DATA"
    lo, hi = _wilson(k, n)
    return "HARD" if hi < 0.5 else ("EASY" if lo > 0.5 else "UNSTABLE")


def _flip3(k: int, n: int):
    """P(3-run majority differs from the n-run majority), hypergeometric; None on tie/n<3."""
    if n < 3 or 2 * k == n:
        return None
    c = math.comb(n, 3)
    if 2 * k > n:      # n runs pass; 3 runs fail if X <= 1
        return (math.comb(n - k, 3) + k * math.comb(n - k, 2)) / c
    return (math.comb(k, 2) * (n - k) + math.comb(k, 3)) / c


def _question(rec: dict):
    from calipers.types import Question
    return Question(family=rec.get("family", ""), text=rec.get("question", ""), answer=rec.get("answer"),
                    answer_type=rec.get("answer_type", "number"), unit=rec.get("unit", ""),
                    tolerance_abs=float(rec.get("tolerance_abs") or 0.0),
                    labels=tuple(rec.get("labels") or ()))


def _parse_answer(text: str, rec: dict):
    mod = _try_import("calipers.eval.parse")
    if mod and hasattr(mod, "parse_answer"):
        try:
            return mod.parse_answer(text, _question(rec))
        except Exception:
            pass
    m = None
    for m in re.finditer(r"(?im)^\s*\**\s*ANSWER\s*:\s*\**\s*(.+?)\s*$", text or ""):
        pass
    if not m:
        return None
    val = m.group(1).strip().strip("*").strip()
    if rec.get("answer_type") == "label":
        v = val.lower().strip(" .")
        return v if not rec.get("labels") or v in [str(x).lower() for x in rec["labels"]] else None
    nm = re.search(r"[-+]?\d+(?:\.\d+)?", val)
    if not nm:
        return None
    f = float(nm.group(0))
    return int(round(f)) if rec.get("answer_type") == "integer" else f


def is_correct_rec(rec: dict, parsed) -> bool | None:
    """families.is_correct if available, else tolerance / label equality."""
    if parsed is None:
        return False
    fam = _try_import("calipers.gen.families")
    if fam and hasattr(fam, "is_correct"):
        try:
            return bool(fam.is_correct(_question(rec), parsed))
        except Exception:
            pass
    if rec.get("answer_type") == "label":
        return str(parsed).strip().lower() == str(rec.get("answer")).strip().lower()
    a, p = _num(rec.get("answer")), _num(parsed)
    if a is None or p is None:
        return None
    return abs(p - a) <= float(rec.get("tolerance_abs") or 0.0) + 1e-9


def _answer_line(text: str) -> str:
    lines = [l.strip() for l in (text or "").splitlines() if re.match(r"(?i)^\s*\**\s*ANSWER\s*:", l)]
    return lines[-1].replace("*", "") if lines else ""


def _safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def _cache_dirs(cache_dir):
    if cache_dir:
        return [Path(cache_dir)]
    out = []
    for p in (ROOT / "demo_cache", Path.cwd() / "demo_cache"):
        if p.resolve() not in [q.resolve() for q in out]:
            out.append(p)
    return out


# ----------------------------------------------------------------------------- step 1-2: task
class _StageTimer:
    """Temporarily wrap module functions build_one calls, to time each stage exactly."""

    def __init__(self, targets):
        self.targets, self.times, self.saved = targets, {}, []

    def __enter__(self):
        for modname, attr, label in self.targets:
            mod = _try_import(modname)
            fn = getattr(mod, attr, None) if mod else None
            if not callable(fn):
                continue

            def wrap(*a, __fn=fn, __label=label, **k):
                t0 = time.perf_counter()
                try:
                    return __fn(*a, **k)
                finally:
                    self.times[__label] = self.times.get(__label, 0.0) + time.perf_counter() - t0
            self.saved.append((mod, attr, fn))
            setattr(mod, attr, wrap)
        return self

    def __exit__(self, *exc):
        for mod, attr, fn in self.saved:
            setattr(mod, attr, fn)
        return False


def _check_dict(c) -> dict:
    if isinstance(c, dict):
        return {"name": c.get("name", "?"), "ok": bool(c.get("ok")), "reason": c.get("reason", "") or "",
                "details": c.get("details") or {}}
    return {"name": getattr(c, "name", "?"), "ok": bool(getattr(c, "ok", False)),
            "reason": getattr(c, "reason", "") or "", "details": getattr(c, "details", {}) or {}}


def _png_bytes(img, path: Path) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    render = _try_import("calipers.gen.render")
    try:
        if render and hasattr(render, "save_png"):
            render.save_png(img, path)
        else:
            img.save(path, format="PNG")
    except Exception:
        img.save(path, format="PNG")
    return path.read_bytes()


def _build_task(seed, family, out: Path, cache_dirs, notes, timings):
    """Return (rec, png_bytes, checks, source)."""
    t_start = time.perf_counter()
    try:
        from calipers.gen.task import build_one
    except Exception as e:  # generator not importable -> pre-built task
        notes.append(f"Generator unavailable ({type(e).__name__}); showing a pre-built task.")
        return _prebuilt(seed, family, notes)
    targets = [("calipers.gen.signal", "generate", "Generate signal"),
               ("calipers.gen.render", "render", "Render strip"),
               ("calipers.validate.run", "validate_task", "Verify V1–V3")]
    tried = []
    for s in range(seed, seed + 25):
        try:
            with _StageTimer(targets) as st:
                t0 = time.perf_counter()
                rec, img, _sig, _meta, checks, reason = build_one(family, s, difficulty=1)
                total = time.perf_counter() - t0
        except Exception as e:
            notes.append(f"Live build failed ({type(e).__name__}: {str(e)[:120]}); trying without checks.")
            try:
                rec, img, _sig, _meta, checks, reason = build_one(family, s, difficulty=1, validate=False)
                total, st = time.perf_counter() - t0, None
            except Exception:
                return _prebuilt(seed, family, notes)
            checks = _cached_checks(rec, cache_dirs) if rec else []
            if checks:
                notes.append("Check results loaded from cache.")
        if rec is None:
            tried.append(f"{s} ({reason})")
            continue
        if tried:
            notes.append(f"Seed(s) {', '.join(tried)} rejected before validation; using seed {s}.")
        stage = dict(st.times) if st else {}
        for label in ("Generate signal", "Render strip", "Verify V1–V3"):
            if label in stage:
                timings.append({"stage": label, "seconds": stage[label]})
        timings.append({"stage": "Assemble task" if stage else "Build task",
                        "seconds": max(0.0, total - sum(stage.values()))})
        cks = [_check_dict(c) for c in checks]
        if cks and st is not None:
            _write_json(cache_dirs[0] / f"{_safe_name(rec['task_id'])}_checks.json", cks)
        png = _png_bytes(img, out / "strip.png")
        return rec, png, cks, f"fresh build ({time.perf_counter() - t_start:.2f} s)"
    notes.append("No accepted seed near the requested one; showing a pre-built task.")
    return _prebuilt(seed, family, notes)


def _cached_checks(rec, cache_dirs):
    for d in cache_dirs:
        p = d / f"{_safe_name(rec['task_id'])}_checks.json"
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                pass
    return [_check_dict(c) for c in rec.get("checks") or []]


def _prebuilt(seed, family, notes):
    best = None
    for jl in sorted((ROOT / "tasks").glob("*/tasks.jsonl")):
        try:
            for line in jl.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                score = (r.get("family") == family) * 2 + (r.get("seed") == seed) * 4
                if (jl.parent / r.get("image", "")).is_file() and (best is None or score > best[0]):
                    best = (score, r, jl.parent)
        except Exception:
            continue
    if best is None:
        notes.append("No pre-built task found either: showing a SAMPLE strip (not generator output).")
        p = sample_payload(seed)
        return p["task"], p["image_png"], p["checks"], "sample strip"
    _, r, d = best
    return r, (d / r["image"]).read_bytes(), [_check_dict(c) for c in r.get("checks") or []], \
        f"pre-built task from {d.relative_to(ROOT) if d.is_relative_to(ROOT) else d}"


def _write_json(path: Path, obj) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_plain(obj), indent=2) + "\n", encoding="utf-8")
    except Exception:
        pass


# ----------------------------------------------------------------------------- step 4: model
def _match_call(fn, values: dict):
    """Call fn with the arguments it names; None if a required one is unknown."""
    sig = inspect.signature(fn)
    names = {"task": "rec", "rec": "rec", "record": "rec", "task_record": "rec",
             "image_png": "png", "png": "png", "image": "png", "image_bytes": "png",
             "model": "model", "model_name": "model", "key": "model", "name": "model",
             "question": "q", "prompt": "prompt", "timeout": "timeout", "timeout_s": "timeout"}
    kw = {}
    for p in sig.parameters.values():
        src = names.get(p.name)
        if src is not None:
            kw[p.name] = values[src]
        elif p.default is inspect.Parameter.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            return None
    return fn(**kw)


def _get_adapter(model: str):
    mod = importlib.import_module("calipers.eval.adapters")
    full = MODEL_ALIASES.get(model, model)
    for fname in ("get_adapter", "make_adapter", "load_adapter", "adapter_for", "create_adapter"):
        fn = getattr(mod, fname, None)
        if callable(fn):
            for key in (model, full):
                try:
                    a = fn(key)
                    if a is not None:
                        return a
                except Exception:
                    continue
    for reg in ("ADAPTERS", "REGISTRY", "MODELS"):
        d = getattr(mod, reg, None)
        if isinstance(d, dict):
            for key in (model, full):
                if key in d:
                    a = d[key]
                    return a() if inspect.isclass(a) or (callable(a) and not hasattr(a, "call")) else a
    raise RuntimeError("calipers.eval.adapters exposes no get_adapter()/ADAPTERS for " + model)


def _call_model(model: str, rec: dict, png: bytes, timeout_s: float):
    q = _question(rec)
    pm = _try_import("calipers.eval.prompt")
    try:
        prompt = pm.build_prompt(q, with_image=True)
    except Exception:
        prompt = ("This is a lead II ECG rhythm strip. Paper speed and gain are printed on the strip. "
                  f"{rec.get('question', '')} Explain briefly, then end with one final line exactly: ANSWER: <value>")
    vals = {"rec": rec, "png": png, "model": model, "q": q, "prompt": prompt, "timeout": timeout_s}
    run = _try_import("calipers.eval.run")
    for name in ("demo_call", "call_one", "ask_one", "run_one", "live_call"):
        fn = getattr(run, name, None) if run else None
        if callable(fn):
            out = _match_call(fn, vals)
            if out is not None:
                return out
    adapter = _get_adapter(model)
    return adapter.call(png, prompt)


def _norm_reply(r) -> dict:
    if isinstance(r, dict):
        d = dict(r)
    else:
        d = {k: getattr(r, k) for k in ("text", "finish_reason", "latency_s", "error", "parsed", "correct")
             if hasattr(r, k)}
    d.setdefault("text", d.get("response", ""))
    return d


def _live_step(model, rec, png, cache_dirs, timeout_s, notes, timings) -> dict:
    tid = rec["task_id"]
    live = {"model": MODEL_ALIASES.get(model, model) if model else "", "source": "none", "text": ""}
    if model:
        box = {}

        def work():
            try:
                box["reply"] = _norm_reply(_call_model(model, rec, png, timeout_s))
            except BaseException as e:  # noqa: BLE001 - never crash the demo
                box["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        t0 = time.perf_counter()
        th = threading.Thread(target=work, daemon=True)
        th.start()
        th.join(timeout_s)
        dt = time.perf_counter() - t0
        timings.append({"stage": "Model call", "seconds": dt})
        rep = box.get("reply")
        err = box.get("error") or ("" if rep else f"timed out after {timeout_s:.0f} s")
        if rep and not rep.get("error") and rep.get("text"):
            live.update(rep)
            live["source"] = "live"
            live.setdefault("latency_s", dt)
            if live.get("latency_s") is None:
                live["latency_s"] = dt
            live["saved_at"] = _dt.datetime.now().isoformat(timespec="seconds")
            _write_json(cache_dirs[0] / f"{_safe_name(tid)}_{_safe_name(model)}.json",
                        {k: live.get(k) for k in ("model", "text", "finish_reason", "latency_s", "saved_at")}
                        | {"task_id": tid, "key": model})
        else:
            live["error"] = "Live call failed: " + (err or (rep or {}).get("error", "empty reply"))
    if live["source"] != "live":
        pats = [f"{_safe_name(tid)}_{_safe_name(model)}.json"] if model else [f"{_safe_name(tid)}_*.json"]
        for d in cache_dirs:
            hits = sorted(p for pat in pats for p in d.glob(pat) if not p.name.endswith("_checks.json"))
            if hits:
                try:
                    c = json.loads(hits[0].read_text(encoding="utf-8"))
                    live.update({k: c.get(k) for k in ("model", "text", "finish_reason", "latency_s")})
                    live["source"], live["cached_at"] = "cached", c.get("saved_at", "")
                    break
                except Exception:
                    continue
    if live.get("text"):
        live["answer_line"] = _answer_line(live["text"])
        if live.get("parsed") is None:
            live["parsed"] = _parse_answer(live["text"], rec)
        if live.get("correct") is None:
            live["correct"] = is_correct_rec(rec, live["parsed"])
    return live


# ----------------------------------------------------------------------------- step 5-6: results
def _find_results(results_dir):
    if results_dir:
        p = Path(results_dir)
        return p if p.is_dir() else None
    base = ROOT / "results"
    has = lambda p: (p / "certificate.csv").exists() or (p / "responses.csv").exists()  # noqa: E731
    for name in ("final", "pilot"):
        if has(base / name):
            return base / name
    cands = sorted((p for p in base.glob("*") if p.is_dir() and has(p)),
                   key=lambda p: p.stat().st_mtime, reverse=True) if base.is_dir() else []
    return cands[0] if cands else None


def _read_csv(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _tasks_for(rdir: Path) -> dict:
    cands = []
    cfg = rdir / "run_config.json"
    if cfg.exists():
        try:
            c = json.loads(cfg.read_text(encoding="utf-8"))
            for k in ("tasks", "tasks_path", "tasks_jsonl", "tasks_dir"):
                if c.get(k):
                    cands.append(Path(c[k]) if Path(c[k]).is_absolute() else ROOT / c[k])
        except Exception:
            pass
    cands += [ROOT / "tasks" / rdir.name, rdir.parent / "tasks", rdir / "tasks"]
    for c in cands:
        f = c if c.suffix == ".jsonl" else c / "tasks.jsonl"
        if f.is_file():
            out = {}
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    out[str(r["task_id"])] = r
            return out
    return {}


def _pick(row: dict, *keys):
    for k in keys:
        if k in row and str(row[k]).strip() not in ("", "nan", "None"):
            return row[k]
    return None


def load_results(results_dir=None, demo_task: dict | None = None, cert_task_id: str | None = None):
    """(certificate, audit) view dicts from a results dir, or (None, None)."""
    rdir = _find_results(results_dir)
    if rdir is None:
        return None, None
    tasks = _tasks_for(rdir)
    resp = _read_csv(rdir / "responses.csv") if (rdir / "responses.csv").exists() else []
    if (rdir / "certificate.csv").exists():
        cert_rows = _read_csv(rdir / "certificate.csv")
    else:
        cert_rows = []
        groups = {}
        for r in resp:
            groups.setdefault((r["task_id"], r["model"]), []).append(r)
        for (tid, m), rs in groups.items():
            cnt = [r for r in rs if r.get("status", "ok").lower() in ("ok", "truncated", "unparsed")]
            k = sum(1 for r in cnt if r.get("status", "ok").lower() == "ok" and _truthy(r.get("correct")))
            cert_rows.append({"task_id": tid, "model": m, "k": k, "n": len(cnt)})
    if not cert_rows:
        return None, None
    rel = str(rdir.relative_to(ROOT)) if rdir.is_relative_to(ROOT) else str(rdir)

    by_task = {}
    for r in cert_rows:
        by_task.setdefault(str(r["task_id"]), []).append(r)
    runs_by = {}
    for r in resp:
        runs_by.setdefault((str(r["task_id"]), str(r["model"])), []).append(r)

    def score(tid):
        labs = {str(_pick(r, "label") or _label(int(float(r["k"])), int(float(r["n"])))) for r in by_task[tid]}
        fam = (tasks.get(tid) or {}).get("family") or _pick(by_task[tid][0], "family")
        has_runs = any((tid, str(r["model"])) in runs_by for r in by_task[tid])
        return (3 * len(labs) + 2 * ("UNSTABLE" in labs) + ("HARD" in labs)
                + 2 * (demo_task is not None and fam == demo_task.get("family")) + 4 * has_runs)
    if cert_task_id and cert_task_id in by_task:
        tid = cert_task_id
    elif demo_task and demo_task.get("task_id") in by_task:
        tid = demo_task["task_id"]
    else:
        tid = sorted(by_task, key=lambda t: (-score(t), t))[0]

    trec = tasks.get(tid) or {}
    first = by_task[tid][0]
    atype = trec.get("answer_type") or _pick(first, "answer_type") or "number"
    numeric = atype in ("number", "integer")
    ref = trec.get("answer", _pick(first, "ref_answer"))
    ref = _num(ref) if numeric else (str(ref).strip().lower() if ref is not None else None)
    tol = _num(trec.get("tolerance_abs", _pick(first, "tolerance_abs"))) or 0.0
    models = []
    for r in sorted(by_task[tid], key=lambda r: str(r["model"])):
        k, n = int(float(r["k"])), int(float(r["n"]))
        lo, hi = _num(_pick(r, "lo", "ci_low", "ci_lo", "wilson_lo")), _num(_pick(r, "hi", "ci_high", "ci_hi", "wilson_hi"))
        if lo is None or hi is None:
            lo, hi = _wilson(k, n)
        pf = _num(_pick(r, "p_flip3", "flip_prob", "p_flip"))
        runs = []
        for x in sorted(runs_by.get((tid, str(r["model"])), []), key=lambda x: int(float(x.get("run_idx") or 0))):
            st = (x.get("status") or "ok").lower()
            if st == "error":
                continue
            p = x.get("parsed", "")
            val = _num(p) if numeric else (str(p).strip().lower() or None)
            runs.append({"run_idx": int(float(x.get("run_idx") or 0)), "value": val, "status": st,
                         "correct": st == "ok" and _truthy(x.get("correct"))})
        models.append({"model": str(r["model"]), "k": k, "n": n, "lo": lo, "hi": hi,
                       "label": str(_pick(r, "label") or _label(k, n)),
                       "p_flip3": pf if pf is not None else _flip3(k, n), "runs": runs})
    cert = {"is_sample": False, "source": f"{rel}/certificate.csv + responses.csv",
            "task_id": tid, "question": trec.get("question"), "family": trec.get("family"),
            "answer_type": atype, "ref": ref, "tol": tol, "unit": trec.get("unit", ""),
            "labels": [str(x).lower() for x in trec.get("labels") or []],
            "n_runs": max((m["n"] for m in models), default=10), "models": models}

    audit = None
    if (rdir / "audit.json").exists():
        try:
            a = json.loads((rdir / "audit.json").read_text(encoding="utf-8"))
            bm = a.get("by_model") or a.get("per_model") or {}
            items = bm.items() if isinstance(bm, dict) else [(x.get("model"), x) for x in bm]
            per = [{"model": m, "flip_share": _num(v.get("flip_share")), "n_scored": v.get("n_scored"),
                    "expected_flips": _num(v.get("expected_flips"))} for m, v in items if isinstance(v, dict)]
            ov = a.get("overall") or {}
            audit = {"is_sample": False, "source": f"{rel}/audit.json", "per_model": sorted(per, key=lambda x: str(x["model"])),
                     "overall_flip_share": _num(ov.get("flip_share")), "n_items": ov.get("n_scored"),
                     "first3_flip_share": _num((ov.get("first3") or {}).get("flip_share")),
                     "headline": a.get("headline", "")}
        except Exception:
            audit = None
    if audit is None:   # compute from the certificate: expected share = mean P(flip)
        acc = {}
        for r in cert_rows:
            k, n = int(float(r["k"])), int(float(r["n"]))
            pf = _num(_pick(r, "p_flip3", "flip_prob")) if _pick(r, "p_flip3", "flip_prob") else _flip3(k, n)
            if pf is not None:
                acc.setdefault(str(r["model"]), []).append(pf)
        per = [{"model": m, "flip_share": sum(v) / len(v), "n_scored": len(v), "expected_flips": sum(v)}
               for m, v in sorted(acc.items())]
        tot = sum(len(v) for v in acc.values())
        audit = {"is_sample": False, "source": f"{rel}/certificate.csv (audit computed here)", "per_model": per,
                 "overall_flip_share": (sum(sum(v) for v in acc.values()) / tot) if tot else None,
                 "n_items": tot, "first3_flip_share": None, "headline": ""}
    return cert, audit


def sample_results():
    """Clearly labelled placeholder certificate + audit (no real model output)."""
    import numpy as np
    rng = np.random.default_rng(7)
    ref, tol = 75.0, 7.0
    spec = [("Model A (sample)", 10, 2.0, None), ("Model B (sample)", 6, 4.0, 112.0),
            ("Model C (sample)", 1, 3.0, 150.0), ("Model D (sample)", 8, 3.0, 60.0)]
    models = []
    for name, k, sd, wrong in spec:
        runs = []
        for i in range(10):
            if i < k:
                v = float(np.clip(round(ref + rng.normal(0, sd)), ref - tol + 1, ref + tol - 1))
                runs.append({"run_idx": i, "value": v, "correct": True, "status": "ok"})
            elif i == 9 and name.startswith("Model B"):
                runs.append({"run_idx": i, "value": None, "correct": False, "status": "unparsed"})
            else:
                runs.append({"run_idx": i, "value": float(round(wrong + rng.normal(0, 2))), "correct": False, "status": "ok"})
        order = rng.permutation(10)
        runs = [dict(runs[j], run_idx=int(i)) for i, j in enumerate(order)]
        lo, hi = _wilson(k, 10)
        models.append({"model": name, "k": k, "n": 10, "lo": lo, "hi": hi, "label": _label(k, 10),
                       "p_flip3": _flip3(k, 10), "runs": runs})
    cert = {"is_sample": True, "source": "SAMPLE DATA: no results dir found. Run `calipers eval` and "
            "`calipers certify` to fill results/<set>/certificate.csv, audit.json, responses.csv.",
            "task_id": "sample-F1", "question": "What is the ventricular rate, in beats per minute?",
            "family": "F1", "answer_type": "number", "ref": ref, "tol": tol, "unit": "bpm", "labels": [],
            "n_runs": 10, "models": models}
    per = [{"model": m, "flip_share": f, "n_scored": 120, "expected_flips": f * 120}
           for m, f in (("Model A (sample)", 0.04), ("Model B (sample)", 0.19),
                        ("Model C (sample)", 0.11), ("Model D (sample)", 0.15))]
    audit = {"is_sample": True, "source": "SAMPLE DATA: placeholder numbers, not measured.", "per_model": per,
             "overall_flip_share": sum(p["flip_share"] for p in per) / len(per), "n_items": 480,
             "first3_flip_share": None, "headline": ""}
    return cert, audit


# ----------------------------------------------------------------------------- sample strip
def sample_payload(seed: int = 0) -> dict:
    """A drawn-here strip (Gaussian beats on ECG paper) for when the generator is missing."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    ppm, W, H, top = 9.0, 1530, 522, 72
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    for i, x in enumerate(range(0, W, 9)):
        d.line([(x, top), (x, H)], fill=(224, 96, 90) if i % 5 == 0 else (244, 182, 176))
    for i, y in enumerate(range(top, H, 9)):
        d.line([(0, y), (W, y)], fill=(224, 96, 90) if i % 5 == 0 else (244, 182, 176))
    t = np.arange(0, 6.0, 0.001)
    mv = np.zeros_like(t)
    rr = 0.8
    for b in np.arange(0.3, 6.0, rr):
        for mu, sg, a in ((0.05, 0.02, 0.15), (0.19, 0.008, -0.1), (0.21, 0.01, 1.2),
                          (0.23, 0.009, -0.25), (0.48, 0.05, 0.3)):
            mv += a * np.exp(-0.5 * ((t - b - mu) / sg) ** 2)
    y0, x0 = 330.0, 135.0
    pts = list(zip(x0 + t * 25 * ppm, y0 - mv * 10 * ppm))
    d.line(pts, fill=(0, 0, 0), width=2)
    d.line([(9, y0), (27, y0), (27, y0 - 90), (72, y0 - 90), (72, y0), (126, y0)], fill=(0, 0, 0), width=2)
    try:
        font = ImageFont.truetype(str(ROOT / "calipers/gen/fonts/DejaVuSans.ttf"), 26)
    except Exception:
        font = ImageFont.load_default()
    header = "Lead II   25 mm/s   10 mm/mV"
    d.text((18, 18), header, fill=(30, 30, 30), font=font)
    d.text((1180, 18), "SAMPLE STRIP", fill=(200, 40, 40), font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    render = {"width_px": W, "height_px": H, "px_per_mm": ppm, "speed_mm_s": 25.0, "gain_mm_mv": 10.0,
              "x0_px": x0, "y0_px": y0, "trace_t0_s": 0.0, "trace_t1_s": 6.0, "header_text": header,
              "cal_pulse_bbox_px": [27, 240, 72, 330], "header_bbox_px": [18, 18, 400, 46], "style": 0}
    task = {"task_id": f"SAMPLE-{seed}", "seed": seed, "family": "F1", "difficulty": 1,
            "question": "What is the ventricular rate, in beats per minute?", "answer": 75.0,
            "answer_type": "number", "unit": "bpm", "tolerance_abs": 7.0, "labels": [],
            "render": render, "generator_version": "sample"}
    return {"task": task, "image_png": buf.getvalue(), "checks": [], "is_sample": True}


# ----------------------------------------------------------------------------- view model
def _detail_rows(name: str, det: dict, task: dict):
    flat = {}

    def walk(prefix, x):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(f"{prefix}{k}.", v)
        elif isinstance(x, (int, float, str, bool)):
            flat[prefix.rstrip(".")] = x
    for k, v in (det or {}).items():
        if isinstance(v, dict):
            walk(f"{k}.", v)
        elif isinstance(v, (int, float, str, bool)):
            flat[k] = v
    unit = str(flat.get("unit") or task.get("unit") or "")
    used = {"unit"}

    def take(label, keys, u=unit):
        for k in keys:
            if k in flat and flat[k] is not None:
                used.add(k)
                return (label, _fmt(flat[k], u))
        return None
    rows, ocr = [], None
    used.update({"measure", "method", "peaks_method", "tolerance", "kinds", "bias", "nk_value", "expected",
                 "nk_value_answer_units"})
    if name == "v1_neurokit":
        g = take("Generator", ("generator", "gen", "generator_value", "gen_value", "truth", "truth_value", "answer", "expected"))
        n = take("NeuroKit2", ("neurokit", "nk", "neurokit2", "nk_value_answer_units", "nk_value", "neurokit_value", "measured"))
        rows = [g or ("Generator", _fmt(task.get("answer"), task.get("unit", ""))), n or ("NeuroKit2", "not reported")]
        dd = take("Difference", ("diff", "abs_diff", "delta", "max_abs_diff_ms", "max_diff_ms"))
        if dd:
            rows.append(dd)
    elif name == "v2_pixels":
        m = take("Re-measured", ("measured", "b_remeasure.px_value_answer_units", "b_remeasure.px_value",
                                    "pixel", "pixels", "pixel_value", "remeasured", "value"))
        r = take("Trace RMS error", ("rms_mv", "rmse_mv", "trace_rms_mv", "rms_error_mv", "rms", "rmse"), "mV") \
            or take("Trace RMS error", ("a_reconstruction.rms_mm", "rms_mm"), "mm")
        if r and _num(r[1].split()[0]) == 0:
            raw = next(flat[k] for k in ("rms_mv", "rmse_mv", "trace_rms_mv", "rms_error_mv", "rms", "rmse",
                                         "a_reconstruction.rms_mm", "rms_mm") if k in flat)
            r = (r[0], f"{float(raw):.4f} {r[1].split()[-1]}")
        c = take("Correlation", ("corr", "correlation", "a_reconstruction.corr", "r"), "")
        if c and _num(flat.get("corr", flat.get("a_reconstruction.corr"))) is not None:
            c = (c[0], f"{float(flat.get('corr', flat.get('a_reconstruction.corr'))):.4f}")
        cp = take("Cal. pulse height", ("c_cal_pulse.height_mm",), "mm")
        rows += [cp] if cp else []
        used.update(k for k in flat if k.startswith(("caliper.", "a_reconstruction.", "c_cal_pulse.", "b_remeasure.")))
        rows = [x for x in (m or ("Re-measured", "not reported"), r or ("Trace RMS error", "not reported"), c) if x] + rows
    elif name == "v3_ocr":
        passes = (det or {}).get("passes")
        if isinstance(passes, list) and passes and isinstance(passes[-1], dict) and passes[-1].get("text"):
            flat["text"] = passes[-1]["text"]
        for k in ("text", "ocr_text", "read", "ocr", "raw_text"):
            if flat.get(k):
                ocr, _ = str(flat[k]).strip(), used.add(k)
                break
        sp = take("Speed read", ("speed_mm_s", "speed", "speed_read"), "mm/s")
        gn = take("Gain read", ("gain_mm_mv", "gain", "gain_read"), "mm/mV")
        rows = [x for x in (sp, gn) if x]
        if ocr is None:
            ocr = "(text not reported)"
    def nice(k):
        k = re.sub(r"^fiducial_err_ms\.(\w+)$", lambda m: m.group(1).replace("_", " ").upper() + " err ms", k)
        return k.split(".")[-1].replace("_", " ") if k.count(".") else k.replace("_", " ")
    extra = [(nice(k), _fmt(v)) for k, v in flat.items()
             if k not in used and not k.endswith("ok") and (not isinstance(v, str) or len(v) < 40)]
    return rows, ocr, extra[:6]


def _view(p: dict) -> dict:
    task, rmeta = p["task"], p["task"].get("render") or {}
    fam = task.get("family", "")
    tol = float(task.get("tolerance_abs") or 0.0)
    unit = task.get("unit", "")
    by = {c["name"]: c for c in p.get("checks") or []}
    badges = []
    for name in ("v1_neurokit", "v2_pixels", "v3_ocr"):
        c = by.get(name)
        state = "none" if c is None else ("pass" if c["ok"] else "fail")
        rows, ocr, extra = _detail_rows(name, (c or {}).get("details") or {}, task)
        badges.append({"name": name, "title": CHECK_TITLES[name], "state": state,
                       "state_label": {"pass": "PASS", "fail": "FAIL", "none": "NOT RUN"}[state],
                       "rows": rows if c else [], "ocr_text": ocr if c else None, "extra": extra if c else [],
                       "reason": (c or {}).get("reason", "")})
    fails = [f"{b['name']}:{b['reason'] or 'fail'}" for b in badges if b["state"] == "fail"]
    missing = [b["name"] for b in badges if b["state"] == "none"]
    if fails:
        verdict = {"ok": False, "text": "Rejected (" + ", ".join(fails) + "): this task would not ship."}
    elif missing:
        verdict = {"ok": False, "text": "Not fully verified: " + ", ".join(missing) + " did not run."}
    else:
        verdict = {"ok": True, "text": "Generator = NeuroKit2 = pixels, and OCR reads the printed calibration. This task ships."}
    live = dict(p.get("live") or {})
    if live.get("text") and not live.get("answer_line"):
        live["answer_line"] = _answer_line(live["text"])
    src = live.get("source", "none")
    live["source_label"] = {"live": "live call, answered just now", "cached": "cached response (live call not made or failed)",
                            "none": "no live call"}.get(src, src)
    live["empty_text"] = ("Run with --model g35l (or scout) to ask a model live; a cached reply in "
                          f"demo_cache/{task.get('task_id')}_<model>.json is shown when present.")
    cor = live.get("correct")
    live["state"] = "pass" if cor else ("fail" if cor is False else "none")
    live["state_label"] = "CORRECT" if cor else ("INCORRECT" if cor is False else "NOT SCORED")
    live["parsed_str"] = _fmt(live.get("parsed")) if live.get("parsed") is not None else "none"
    lat = _num(live.get("latency_s"))
    live["latency_str"] = f"{lat:.1f} s" if lat is not None else "—"
    cert, audit = p["certificate"], p["audit"]
    return {
        "task": {"task_id": task.get("task_id", "?"), "family": fam, "family_name": FAMILY_NAMES.get(fam, ""),
                 "seed": task.get("seed", "?"), "difficulty": task.get("difficulty", "?"),
                 "generator_version": task.get("generator_version", "?"), "question": task.get("question", ""),
                 "answer_str": _fmt(task.get("answer"), "").strip() if task.get("answer_type") != "label" else str(task.get("answer")),
                 "unit": unit, "tol_str": _fmt(tol, unit) if tol > 0 else ""},
        "cal": {"speed": f"{float(rmeta.get('speed_mm_s', 25)):g}", "gain": f"{float(rmeta.get('gain_mm_mv', 10)):g}",
                "ppm": f"{float(rmeta.get('px_per_mm', 9)):g}"},
        "image_uri": "data:image/png;base64," + base64.b64encode(p["image_png"]).decode("ascii"),
        "built_at": p.get("built_at", ""), "build_seconds": f"{p.get('build_seconds', 0):.2f}",
        "source": p.get("source", ""),
        "timings": [{"stage": t["stage"], "seconds": f"{t['seconds']:.2f}", "note": t.get("note", "")}
                    for t in p.get("timings") or []],
        "notes": p.get("notes") or [], "badges": badges, "verdict": verdict, "live": live,
        "cert_sample": cert.get("is_sample"), "cert_source": cert.get("source", ""), "cert_runs": cert.get("n_runs", 10),
        "audit_sample": audit.get("is_sample"), "audit_source": audit.get("source", ""),
    }


def _js_payload(p: dict) -> dict:
    task, r = p["task"], p["task"].get("render") or {}
    x1 = None
    try:
        x1 = float(r["x0_px"]) + (float(r["trace_t1_s"]) - float(r["trace_t0_s"])) * float(r["speed_mm_s"]) * float(r["px_per_mm"])
    except Exception:
        pass
    cal = {k: r.get(k) for k in ("width_px", "height_px", "px_per_mm", "speed_mm_s", "gain_mm_mv", "x0_px")}
    cal.update({"x1_px": x1, "grid_x0_px": r.get("grid_x0_px", 0), "grid_y0_px": r.get("grid_y0_px", 0)})
    sub = str(task.get("sub") or "").upper()
    mfam = task.get("family")
    if mfam == "F8":
        mfam = next((f for f in ("F1", "F2", "F3", "F4") if f in sub), "F4" if "QTC" in sub else "")
    return {"cal": cal,
            "task": {"task_id": task.get("task_id"), "answer": _num(task.get("answer")) if task.get("answer_type") != "label" else task.get("answer"),
                     "unit": task.get("unit", ""), "tolerance_abs": _num(task.get("tolerance_abs")) or 0.0,
                     "measure_family": mfam},
            "certificate": p["certificate"], "audit": p["audit"]}


def render_html(payload: dict, out_html: str | os.PathLike) -> str:
    from jinja2 import Environment, FileSystemLoader, select_autoescape
    env = Environment(loader=FileSystemLoader(str(HERE)), autoescape=select_autoescape(["html"]))
    payload = _plain_payload(payload)
    js = json.dumps(_plain(_js_payload(payload)), ensure_ascii=False, allow_nan=False)
    js = js.replace("</", "<\\/").replace("<!--", "<\\!--")
    html = env.get_template("template.html").render(
        v=_view(payload), payload_json=js, base_css=_font_css() + (HERE / "base.css").read_text(encoding="utf-8"),
        caliper_js=(HERE / "caliper.js").read_text(encoding="utf-8"))
    out = Path(out_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return str(out)


def _plain_payload(p: dict) -> dict:
    """Normalise a caller-given payload: image bytes, checks as dicts, defaults for the rest."""
    q = dict(p)
    if "image_png" not in q or q["image_png"] is None:
        if q.get("image_b64"):
            q["image_png"] = base64.b64decode(q["image_b64"])
        elif q.get("image_path"):
            q["image_png"] = Path(q["image_path"]).read_bytes()
        else:
            raise ValueError("payload needs image_png, image_b64 or image_path")
    img = q.pop("image_png")
    q["checks"] = [_check_dict(c) for c in q.get("checks") or []]
    if not q.get("certificate") or not q.get("audit"):
        c, a = sample_results()
        q["certificate"], q["audit"] = q.get("certificate") or c, q.get("audit") or a
    q.setdefault("live", {"source": "none"})
    q.setdefault("timings", [])
    q.setdefault("built_at", _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    q.setdefault("build_seconds", sum(float(t.get("seconds", 0)) for t in q["timings"]))
    out = _plain({k: v for k, v in q.items() if k not in ("image_b64",)})
    out["image_png"] = img
    return out


# ----------------------------------------------------------------------------- entry point
def build_demo(seed: int, family: str = "F1", out_dir: str = "demo_out", live_model: str = "",
               payload: dict | None = None, *, results_dir: str | None = None, cache_dir: str | None = None,
               timeout_s: float = 30.0, cert_task_id: str | None = None) -> str:
    """Build out_dir/index.html (self-contained) and return its path."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if payload is None:
        payload = assemble_payload(seed, family, out, live_model, results_dir, cache_dir, timeout_s, cert_task_id)
    elif results_dir and not payload.get("certificate"):
        payload = dict(payload)
        payload["certificate"], payload["audit"] = load_results(results_dir, payload.get("task"), cert_task_id)
    return render_html(payload, out / "index.html")


def assemble_payload(seed, family, out: Path, live_model="", results_dir=None, cache_dir=None,
                     timeout_s=30.0, cert_task_id=None) -> dict:
    t0 = time.perf_counter()
    notes, timings = [], []
    cdirs = _cache_dirs(cache_dir)
    rec, png, checks, source = _build_task(seed, family, out, cdirs, notes, timings)
    live = _live_step(live_model, rec, png, cdirs, timeout_s, notes, timings)
    t1 = time.perf_counter()
    try:
        cert, audit = load_results(results_dir, rec, cert_task_id)
    except Exception as e:
        notes.append(f"Could not read results ({type(e).__name__}: {str(e)[:100]}); showing sample data.")
        cert = audit = None
    timings.append({"stage": "Load results", "seconds": time.perf_counter() - t1})
    if cert is None or audit is None:
        s_cert, s_audit = sample_results()
        cert, audit = cert or s_cert, audit or s_audit
    payload = {"task": rec, "image_png": png, "checks": checks, "live": live, "certificate": cert,
               "audit": audit, "timings": timings, "notes": notes, "source": source,
               "built_at": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
               "build_seconds": time.perf_counter() - t0}
    _write_json(out / "demo_payload.json", {k: v for k, v in payload.items() if k != "image_png"})
    return payload


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Build the Calipers demo page.")
    ap.add_argument("--seed", type=int, default=4417)
    ap.add_argument("--family", default="F1")
    ap.add_argument("--out", default=str(ROOT / "demo_out"))
    ap.add_argument("--model", default="")
    ap.add_argument("--results", default=None)
    ap.add_argument("--cert-task", default=None)
    ap.add_argument("--sample", action="store_true", help="use the built-in sample strip (no generator)")
    a = ap.parse_args(argv)
    payload = None
    if a.sample:
        payload = sample_payload(a.seed)
        payload["notes"] = ["SAMPLE strip drawn by demo/build.py, not generator output."]
        if a.results:
            payload["certificate"], payload["audit"] = load_results(a.results, payload["task"], a.cert_task)
    print(build_demo(a.seed, a.family, a.out, a.model, payload, results_dir=a.results, cert_task_id=a.cert_task))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
