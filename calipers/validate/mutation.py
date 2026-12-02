"""Mutation testing: plant known errors and check that something catches them.

Two layers, both reproducible with one command (`calipers mutate`):

1. Answer mutants (data). For every task in a set, the stored answer is replaced by a
   plausible WRONG answer (off by 2x tolerance either way, half or double, sign flip, the
   naive 25 mm/s / 10 mm/mV reading, uncorrected QT, a miscounted PVC, the flipped yes/no).
   The task is then re-verified. A mutant is KILLED if V1 (NeuroKit2) or V2 (pixels) rejects
   it. This measures how well the three-way verification protects the answer key.

2. Code mutants (program). Each mutant is one exact edit that plants a realistic bug in the
   generator, the question families, the parser, the validators or the statistics. The edit
   is applied to a scratch copy of the repository and the full test suite runs on it. A mutant
   is KILLED if any test fails. This measures how well the tests protect the code.

Survivors are reported, not hidden: each one is either a gap to close or an equivalent mutant
(an edit that does not change behaviour), and MUTATION.md says which.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


# --------------------------------------------------------------------------- code mutants
@dataclass(frozen=True)
class CodeMutant:
    mid: str
    path: str        # relative to repo root
    old: str         # must occur exactly once
    new: str
    what: str


CODE_MUTANTS = [
    CodeMutant("M01", "calipers/gen/signal.py", "qtc = qt / math.sqrt(rr_s)", "qtc = qt / rr_s",
               "Truth: Bazett without the square root"),
    CodeMutant("M02", "calipers/gen/signal.py", "qt = mean_ms(lambda b: b.t_end - b.qrs_on)",
               "qt = mean_ms(lambda b: b.t_end - b.j)", "Truth: QT measured from the J point"),
    CodeMutant("M03", "calipers/gen/signal.py", "rate = 60.0 / rr_s if rrs else nan",
               "rate = 50.0 / rr_s if rrs else nan", "Truth: wrong rate constant"),
    CodeMutant("M04", "calipers/gen/families.py",
               "return round(max(TOL_RATE_ABS_BPM, TOL_RATE_REL * rate_bpm), 3)",
               "return round(TOL_RATE_ABS_BPM, 3)", "Families: rate tolerance loses its 8 % term"),
    CodeMutant("M05", "calipers/gen/families.py",
               'label = "yes" if truth.pr_ms > F5_THRESHOLD_MS else "no"',
               'label = "yes" if truth.pr_ms < F5_THRESHOLD_MS else "no"', "Families: AV-block rule inverted"),
    CodeMutant("M06", "calipers/gen/families.py",
               "<= question.tolerance_abs + 1e-9", "<= 2 * question.tolerance_abs + 1e-9",
               "Grading: tolerance doubled"),
    CodeMutant("M07", "calipers/gen/families.py",
               'round(truth.st_mv * a_scale, 3), "mV"', 'round(truth.st_mv / a_scale, 3), "mV"',
               "Families: naive ST reading computed the wrong way round"),
    CodeMutant("M08", "calipers/gen/families.py",
               "if abs(truth.qtc_ms - truth.qt_ms) < QTC_MIN_GAP_MS:", "if False:",
               "Fairness: QTc questions where raw QT would pass are no longer excluded"),
    CodeMutant("M09", "calipers/gen/render.py",
               'return f"Lead II   {speed_mm_s:g} mm/s   {gain_mm_mv:g} mm/mV"',
               'return "Lead II   25 mm/s   10 mm/mV"', "Render: header always prints the standard setting"),
    CodeMutant("M10", "calipers/types.py",
               "return self.x0_px + (t_s - self.trace_t0_s) * self.speed_mm_s * self.px_per_mm",
               "return self.x0_px + (t_s - self.trace_t0_s) * 25.0 * self.px_per_mm",
               "Geometry: time axis ignores paper speed"),
    CodeMutant("M11", "calipers/types.py",
               "return self.y0_px - mv * self.gain_mm_mv * self.px_per_mm",
               "return self.y0_px - mv * 10.0 * self.px_per_mm", "Geometry: voltage axis ignores gain"),
    CodeMutant("M12", "calipers/eval/parse.py", "        found = rest\n", "        found = found or rest\n",
               "Parser: takes the FIRST ANSWER line instead of the last"),
    CodeMutant("M13", "calipers/eval/parse.py", "and says_down and x > 0:", "and False and x > 0:",
               "Parser: 'depression' no longer makes the value negative"),
    CodeMutant("M14", "calipers/certify/stats.py", "    if hi < 0.5:\n        return HARD",
               "    if hi < 0.6:\n        return HARD", "Certificate: HARD threshold moved to 0.6"),
    CodeMutant("M15", "calipers/certify/stats.py", "return float(hypergeom.cdf(thr, n, k, draws))",
               "return float(hypergeom.cdf(thr - 1, n, k, draws))", "Flip audit: off-by-one in the hypergeometric tail"),
    CodeMutant("M16", "calipers/validate/nk_check.py", "hi = min(tol + max(0.0, b), MARGIN_CAP * tol)",
               "hi = 10 * tol", "V1: NeuroKit2 agreement window made 10x too lenient"),
    CodeMutant("M17", "calipers/validate/pixel_check.py", 'bres["ok"] = abs(val - ans) <= tol',
               'bres["ok"] = True', "V2: pixel re-measurement always agrees"),
    CodeMutant("M18", "calipers/validate/ocr_check.py",
               "ok = abs(speed - float(meta.speed_mm_s)) < 1e-6", "ok = True or abs(speed - float(meta.speed_mm_s)) < 1e-6",
               "V3: OCR mismatch ignored"),
    CodeMutant("M19", "calipers/certify/failures.py",
               'if fam == "F8" and _near(x, _f(task.get("naive_answer")), t):', "if False:",
               "Failure analysis: calibration-trap category never assigned"),
]


def _copy_repo(dst: Path) -> None:
    for name in ("calipers", "tests"):
        shutil.copytree(ROOT / name, dst / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("pyproject.toml", "requirements.txt"):
        if (ROOT / name).exists():
            shutil.copy(ROOT / name, dst / name)


def _pytest(cwd: Path, timeout: int) -> tuple[int, str, float]:
    t0 = time.time()
    env = dict(os.environ, PYTHONPATH=str(cwd), PYTHONDONTWRITEBYTECODE="1")
    try:
        p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests",
                            # this file checks that mutant patterns still match, so it would "kill"
                            # every mutant for the wrong reason
                            "--ignore=tests/test_mutation.py"],
                           cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
        tail = [l for l in p.stdout.splitlines() if l.strip()][-1:] or [""]
        return p.returncode, tail[0], time.time() - t0
    except subprocess.TimeoutExpired:
        return -1, "timeout", time.time() - t0


def run_code_mutants(out_dir, only: list[str] | None = None, timeout: int = 600, log=print) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mutants = [m for m in CODE_MUTANTS if not only or m.mid in only]
    with tempfile.TemporaryDirectory(prefix="calipers_mut_") as td:
        base = Path(td) / "base"
        _copy_repo(base)
        rc, tail, dt = _pytest(base, timeout)
        log(f"[mutate] unmutated suite: {tail} ({dt:.0f}s)")
        if rc != 0:
            raise RuntimeError(f"the unmutated test suite must pass first: {tail}")
        rows = []
        for m in mutants:
            work = Path(td) / m.mid
            shutil.copytree(base, work)
            f = work / m.path
            src = f.read_text(encoding="utf-8")
            if src.count(m.old) != 1:
                rows.append({**m.__dict__, "status": "not_applied",
                             "detail": f"pattern found {src.count(m.old)} times"})
                log(f"[mutate] {m.mid} NOT APPLIED ({src.count(m.old)} matches)")
                continue
            f.write_text(src.replace(m.old, m.new), encoding="utf-8")
            rc, tail, dt = _pytest(work, timeout)
            status = "killed" if rc != 0 else "survived"
            rows.append({**m.__dict__, "status": status, "detail": tail, "seconds": round(dt, 1)})
            log(f"[mutate] {m.mid} {status:8s} {m.what} ({tail}, {dt:.0f}s)")
            shutil.rmtree(work, ignore_errors=True)
    applied = [r for r in rows if r["status"] != "not_applied"]
    killed = sum(r["status"] == "killed" for r in applied)
    res = {"layer": "code", "n_mutants": len(applied), "killed": killed,
           "score": killed / len(applied) if applied else float("nan"), "mutants": rows}
    (out / "code_mutants.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


# --------------------------------------------------------------------------- answer mutants
def _answer_mutants(rec: dict) -> list[tuple[str, object]]:
    a, tol, atype = rec["answer"], float(rec.get("tolerance_abs") or 0), rec["answer_type"]
    fam, truth = rec["family"], rec.get("truth", {})
    if atype == "label":
        return [("flipped_label", "no" if str(a).lower() == "yes" else "yes")]
    if atype == "integer":
        out = [("plus_one", int(a) + 1)]
        if int(a) > 0:
            out.append(("minus_one", int(a) - 1))
        return out
    a = float(a)
    t = max(tol, 1e-9)
    out = [("plus_2tol", round(a + 2 * t, 3)), ("minus_2tol", round(a - 2 * t, 3))]
    if abs(a) > 2 * t:
        out += [("double", round(2 * a, 3)), ("half", round(a / 2, 3))]
    if abs(a) > t:
        out.append(("sign_flip", round(-a, 3)))
    if rec.get("naive_answer") is not None:
        out.append(("naive_calibration", rec["naive_answer"]))
    if fam == "F4" and truth.get("qt_ms") is not None:
        out.append(("raw_qt", round(float(truth["qt_ms"]), 1)))
    return out


def run_answer_mutants(tasks_dir, out_dir, limit: int = 0, log=print) -> dict:
    from calipers.gen.task import build_one
    from calipers.types import Question
    from calipers.validate.run import validate_task

    tasks_dir, out = Path(tasks_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    recs = [json.loads(l) for l in (tasks_dir / "tasks.jsonl").read_text().splitlines() if l.strip()]
    recs = recs[:limit] if limit else recs
    rows = []
    for i, r in enumerate(recs):
        tweak = None
        if r.get("dial_axis"):
            from calipers.dial.axes import apply
            tweak = (lambda ax, v: (lambda sp: apply(ax, sp, v)))(r["dial_axis"], r["dial_value"])
        _rec, img, sig, meta, checks, reason = build_one(r["family"], r["seed"], r["difficulty"],
                                                         validate=False, tweak=tweak)
        from calipers.gen.signal import compute_truth
        truth = compute_truth(sig)
        for kind, wrong in _answer_mutants(r):
            q = Question(r["family"], r["question"], wrong, r["answer_type"], r["unit"],
                         float(r.get("tolerance_abs") or 0), tuple(r.get("labels") or ()))
            res = {c.name: c for c in validate_task(sig, truth, q, img, meta, measure=r.get("sub") or None)}
            v1, v2 = res["v1_neurokit"].ok, res["v2_pixels"].ok
            rows.append({"task_id": r["task_id"], "family": r["family"], "sub": r.get("sub", ""),
                         "mutant": kind, "answer": r["answer"], "wrong": wrong,
                         "v1_rejects": not v1, "v2_rejects": not v2, "killed": (not v1) or (not v2)})
        if (i + 1) % 20 == 0:
            log(f"[mutate] answers: {i + 1}/{len(recs)} tasks")
    n = len(rows)
    killed = sum(x["killed"] for x in rows)
    by_kind, by_family = {}, {}
    for x in rows:
        for key, d in ((x["mutant"], by_kind), (x["family"], by_family)):
            e = d.setdefault(key, {"n": 0, "killed": 0, "v1": 0, "v2": 0})
            e["n"] += 1
            e["killed"] += x["killed"]
            e["v1"] += x["v1_rejects"]
            e["v2"] += x["v2_rejects"]
    res = {"layer": "answers", "tasks": len(recs), "n_mutants": n, "killed": killed,
           "score": killed / n if n else float("nan"),
           "v1_alone": sum(x["v1_rejects"] for x in rows) / n if n else float("nan"),
           "v2_alone": sum(x["v2_rejects"] for x in rows) / n if n else float("nan"),
           "by_kind": by_kind, "by_family": by_family,
           "survivors": [x for x in rows if not x["killed"]]}
    (out / "answer_mutants.json").write_text(json.dumps(res, indent=2, default=str) + "\n")
    return res
