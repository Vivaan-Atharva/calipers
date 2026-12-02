"""Run all three validators on one task, and summarise a build into a funnel.

``validate_task`` never raises: a crashing check becomes ``CheckResult(ok=False,
reason="error:<ExceptionType>")`` so one bad seed cannot stop a build.

This module also owns the small helpers every check shares: which quantity a question asks
for (``resolve_measure``), the answer in check units (``answer_value``) and the tolerance.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

MEASURES = ("rate", "pr", "qrs", "qtc", "pr_rule", "st", "pvc", "r_amp")
FAMILY_MEASURE = {"F1": "rate", "F2": "pr", "F3": "qrs", "F4": "qtc", "F5": "pr_rule", "F6": "st", "F7": "pvc"}
# Used only when question.tolerance_abs is missing/zero for a numeric answer.
DEFAULT_TOL = {"rate": None, "pr": 20.0, "qrs": 20.0, "qtc": 35.0}
DEFAULT_TOL_MV = {"st": 0.05, "r_amp": 0.1}   # 0.5 mm / 1 mm at 10 mm/mV
CHECK_NAMES = ("v1_neurokit", "v2_pixels", "v3_ocr")

_ALIASES = [  # (regex on a lower-cased sub/measure string, measure); first match wins
    (r"pr_?rule|first.?degree|av.?block|pr>200|f5", "pr_rule"),
    (r"r_?amp|r.?wave|amplitude|f8a", "r_amp"),
    (r"qtc|qt\b|f4", "qtc"),
    (r"qrs|f3", "qrs"),
    (r"\bpr\b|pr_|_pr|pr$|^pr|f2", "pr"),
    (r"\bst\b|st_|_st|st$|^st|f6", "st"),
    (r"pvc|premature|ectopic|f7", "pvc"),
    (r"rate|bpm|hr\b|^hr|f1", "rate"),
]


def _from_string(s: str | None) -> str | None:
    if not s:
        return None
    s = str(s).strip().lower()
    if s in MEASURES:
        return s
    for pat, m in _ALIASES:
        if re.search(pat, s):
            return m
    return None


def resolve_measure(question, measure: str | None = None) -> str | None:
    """Which quantity the question asks for: explicit ``measure`` > question.measure/sub >
    family mapping > (F8) inference from unit and text. Returns one of MEASURES or None."""
    for cand in (measure, getattr(question, "measure", None), getattr(question, "sub", None)):
        m = _from_string(cand)
        if m:
            return m
    fam = str(getattr(question, "family", "")).upper()
    if fam in FAMILY_MEASURE:
        return FAMILY_MEASURE[fam]
    unit = str(getattr(question, "unit", "")).strip().lower()
    text = str(getattr(question, "text", "")).lower()
    if getattr(question, "answer_type", "") == "label":
        return "pr_rule"
    if unit in ("bpm", "/min", "beats/min"):
        return "rate"
    if unit in ("beats", "count") or getattr(question, "answer_type", "") == "integer":
        return "pvc"
    if unit in ("mv", "mm"):
        if re.search(r"\bst\b|st[- ]segment|j ?\+ ?60|j-point", text):
            return "st"
        if re.search(r"\br\b|r[- ]wave|r[- ]peak|amplitude|height", text):
            return "r_amp"
        return "st" if unit == "mm" else "r_amp"
    if unit in ("ms", "s"):
        if "qtc" in text or "bazett" in text or re.search(r"\bqt\b", text):
            return "qtc"
        if "qrs" in text:
            return "qrs"
        if re.search(r"\bpr\b|p-r|pr interval", text):
            return "pr"
    return None


def answer_value(question, measure: str, gain_mm_mv: float | None = None):
    """The shipped answer in the unit the checks measure in.

    rate -> bpm; pr/qrs/qtc -> ms; st/r_amp -> mV; pvc -> int; pr_rule -> "yes"/"no".
    A "mm" answer for st/r_amp is converted with the strip gain (10 mm/mV if unknown).
    Returns (value, tolerance) with tolerance in the same unit (0 = exact).
    """
    unit = str(getattr(question, "unit", "")).strip().lower()
    ans = question.answer
    tol = float(getattr(question, "tolerance_abs", 0.0) or 0.0)
    if measure == "pr_rule":
        return str(ans).strip().lower(), 0.0
    if measure == "pvc":
        return int(round(float(ans))), 0.0
    v = float(ans)
    if measure in ("pr", "qrs", "qtc") and unit == "s":
        v, tol = v * 1e3, tol * 1e3
    if measure in ("st", "r_amp"):
        if unit == "mm":
            g = float(gain_mm_mv or 10.0)
            v, tol = v / g, tol / g
        if tol <= 0:
            tol = DEFAULT_TOL_MV[measure]
    if tol <= 0:
        tol = max(7.0, 0.08 * v) if measure == "rate" else float(DEFAULT_TOL.get(measure) or 0.0)
    return v, tol


def to_answer_units(question, measure: str, value_mv_or_ms, gain_mm_mv: float | None = None):
    """Inverse of answer_value for reporting a measured value in the question's unit."""
    unit = str(getattr(question, "unit", "")).strip().lower()
    if value_mv_or_ms is None or isinstance(value_mv_or_ms, str):
        return value_mv_or_ms
    if measure in ("st", "r_amp") and unit == "mm":
        return float(value_mv_or_ms) * float(gain_mm_mv or 10.0)
    if measure in ("pr", "qrs", "qtc") and unit == "s":
        return float(value_mv_or_ms) / 1e3
    return value_mv_or_ms


def jsonable(x: Any):
    """Round floats and turn numpy scalars / tuples into plain JSON-safe values."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if hasattr(x, "item") and callable(getattr(x, "item")) and not isinstance(x, (str, bytes)):
        try:
            x = x.item()
        except (ValueError, TypeError):
            return str(x)
    if isinstance(x, float):
        return None if not math.isfinite(x) else round(x, 4)
    return x


# ---------------------------------------------------------------------------------------------
def validate_task(sig, truth, question, img, meta, measure: str | None = None) -> list:
    """Run V1, V2, V3 (always all three, so the funnel can report each) and return their results."""
    from calipers.types import CheckResult
    from calipers.validate.nk_check import nk_check
    from calipers.validate.ocr_check import ocr_check
    from calipers.validate.pixel_check import pixel_check

    m = resolve_measure(question, measure)
    gain = getattr(meta, "gain_mm_mv", None)
    jobs = (
        ("v1_neurokit", lambda: nk_check(sig, truth, question, measure=m, gain_mm_mv=gain)),
        ("v2_pixels", lambda: pixel_check(img, meta, sig, truth, question, measure=m)),
        ("v3_ocr", lambda: ocr_check(img, meta)),
    )
    out = []
    for name, fn in jobs:
        try:
            out.append(fn())
        except Exception as e:  # never let one check crash a build
            out.append(CheckResult(name, False, f"error:{type(e).__name__}", {"error": str(e)[:300]}))
    return out


def _check_items(rec: dict):
    for c in rec.get("checks") or []:
        if isinstance(c, dict):
            yield c.get("name", "?"), bool(c.get("ok")), c.get("reason", "") or ""
        else:
            yield getattr(c, "name", "?"), bool(getattr(c, "ok", False)), getattr(c, "reason", "") or ""


def funnel(records: list[dict]) -> dict:
    """Summarise validation over a list of task records (dicts with a ``checks`` list).

    A record without checks but with ``reject_reason``/``skip_reason`` counts as rejected before
    validation (e.g. a fairness rule). Output:
      generated            records that reached validation
      pre_validation       {reason: n} for records dropped before validation
      passed               {check: n} each check on its own
      sequential           generated -> after V1 -> after V1+V2 -> after V1+V2+V3
      passed_all           tasks that pass every check
      reasons              {"<check>:<reason>": n} for every failing check (a task may add several)
      first_failure        {"<check>:<reason>": n} only the first failing check per task
      by_family            {family: {generated, passed_all, pass_rate}}
    """
    pre = Counter()
    passed = Counter()
    reasons = Counter()
    first = Counter()
    seq = [0, 0, 0, 0]
    fam = {}
    n_gen = n_all = 0
    for rec in records:
        items = list(_check_items(rec))
        if not items:
            r = rec.get("reject_reason") or rec.get("skip_reason") or "no_checks"
            pre[str(r).split(":")[0]] += 1
            continue
        n_gen += 1
        by = {name: ok for name, ok, _ in items}
        for name, ok, reason in items:
            if ok:
                passed[name] += 1
            else:
                reasons[f"{name}:{reason or 'fail'}"] += 1
        bad = [(n, r) for n, ok, r in items if not ok]
        if bad:
            first[f"{bad[0][0]}:{bad[0][1] or 'fail'}"] += 1
        seq[0] += 1
        alive = True
        for i, cname in enumerate(CHECK_NAMES, start=1):
            alive = alive and by.get(cname, True)
            if alive:
                seq[i] += 1
        ok_all = all(by.values())
        n_all += ok_all
        f = fam.setdefault(str(rec.get("family", "?")), {"generated": 0, "passed_all": 0})
        f["generated"] += 1
        f["passed_all"] += int(ok_all)
    for f in fam.values():
        f["pass_rate"] = round(f["passed_all"] / f["generated"], 4) if f["generated"] else None
    return {
        "generated": n_gen,
        "pre_validation": dict(sorted(pre.items())),
        "passed": {n: passed.get(n, 0) for n in CHECK_NAMES} | {n: c for n, c in passed.items() if n not in CHECK_NAMES},
        "sequential": dict(zip(("generated", "after_v1", "after_v1_v2", "after_v1_v2_v3"), seq)),
        "passed_all": n_all,
        "pass_rate": round(n_all / n_gen, 4) if n_gen else None,
        "reasons": dict(reasons.most_common()),
        "first_failure": dict(first.most_common()),
        "by_family": dict(sorted(fam.items())),
    }
