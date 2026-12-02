"""Why models fail: give every wrong run one category, checked in a fixed order.

Each category is a specific, checkable hypothesis about what the model did, tested by
recomputing the answer that mistake would produce and comparing it to the model's answer
within the question's own tolerance. A run gets the FIRST category that matches; anything
unexplained is a near miss (within 2x tolerance) or a gross error. Categories are evidence,
not proof: a match means the answer is consistent with that mistake.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from calipers.certify import stats

CATEGORIES = {
    "stock_answer": "Gave the same value on most strips of this question type, whatever the strip showed (a textbook default, not a measurement)",
    "calibration_trap": "Used the standard 25 mm/s or 10 mm/mV instead of the setting printed on the strip",
    "raw_qt": "Gave the uncorrected QT instead of QTc",
    "bazett_misapplied": "Applied Bazett wrongly (QT/RR or QT x sqrt(RR))",
    "sign_flip": "Right size, wrong sign (elevation vs depression)",
    "missed_st_shift": "Said the ST segment is on the baseline when it is shifted",
    "box_rule_rate": "Rate from the 300 / big-boxes rule, rounded to a whole box",
    "six_second_count": "Rate from counting beats in the strip (x10 at 6 s, x20 at 3 s)",
    "factor_of_2": "Off by a factor of 2 (half or double)",
    "box_size_slip": "Off by a factor of 5 (small vs big box)",
    "counted_all_beats": "Counted every beat as a PVC",
    "missed_pvc": "Counted too few PVCs",
    "extra_pvc": "Counted too many PVCs",
    "pr_misread": "Measured PR on the wrong side of 200 ms (rule applied correctly to a wrong measurement)",
    "rule_misapplied": "Measured PR correctly but drew the wrong yes/no conclusion",
    "label_unexplained": "Wrong yes/no with no PR measurement stated",
    "near_miss": "Within 2x the tolerance",
    "gross_error": "More than 2x the tolerance off, no pattern found",
    "unparsed": "No usable ANSWER line",
}

_PR_RE = re.compile(r"\bPR\b[^0-9\n]{0,40}?(\d{2,3}(?:\.\d+)?)\s*(ms|milli|s\b)", re.IGNORECASE)


def _f(x):
    try:
        v = float(x)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def _near(x, y, tol) -> bool:
    return x is not None and y is not None and abs(x - y) <= tol + 1e-9


def _stated_pr(text: str) -> float | None:
    hits = _PR_RE.findall(text or "")
    if not hits:
        return None
    v, unit = hits[-1]
    v = float(v)
    return v * 1000 if unit.lower() == "s" and v < 1 else v


STOCK_MIN_SHARE = 0.5    # the value is at least half of the model's answers for this question type
STOCK_MIN_TASKS = 3      # ... given on at least 3 different strips
STOCK_SPREAD_TOLS = 2.0  # ... whose true answers span more than 2 tolerances (so one value cannot fit them all)


def stock_values(d: pd.DataFrame, tasks: dict) -> dict:
    """(model, family, sub) -> the model's stock value, if it has one.

    A stock value is an answer the model gives regardless of the strip: it accounts for at least
    half of the model's numeric answers for that question type, on at least 3 strips whose true
    answers differ by more than 2 tolerances.
    """
    out = {}
    rows = []
    for r in d.to_dict("records"):
        t = tasks.get(r["task_id"])
        x = _f(r.get("parsed"))
        if not t or t.get("answer_type") != "number" or x is None or str(r.get("status")) != "ok":
            continue
        rows.append((r["model"], t.get("family", ""), t.get("sub", ""), r["task_id"], round(x, 3),
                     _f(t.get("answer")), float(t.get("tolerance_abs") or 0)))
    if not rows:
        return out
    df = pd.DataFrame(rows, columns=["model", "family", "sub", "task_id", "x", "a", "tol"])
    for key, g in df.groupby(["model", "family", "sub"]):
        mode = g["x"].mode()
        if mode.empty:
            continue
        v = float(mode.iloc[0])
        hit = g[np.isclose(g["x"], v)]
        if (len(hit) / len(g) >= STOCK_MIN_SHARE and hit["task_id"].nunique() >= STOCK_MIN_TASKS
                and hit["a"].max() - hit["a"].min() > STOCK_SPREAD_TOLS * g["tol"].median()):
            out[key] = v
    return out


def answer_tracking(responses: pd.DataFrame, tasks: dict) -> pd.DataFrame:
    """Per model and numeric question type: does the answer move with the true value?

    rho = Spearman correlation between the model's answer and the true answer over all graded
    runs; modal_share = how often the model gives its single most common answer.
    """
    d = stats.prepare_responses(responses)
    rows = []
    for r in d.to_dict("records"):
        t = tasks.get(r["task_id"])
        x = _f(r.get("parsed"))
        if not t or t.get("answer_type") != "number" or x is None or str(r.get("status")) != "ok":
            continue
        rows.append((r["model"], t.get("family", ""), x, _f(t.get("answer"))))
    df = pd.DataFrame(rows, columns=["model", "family", "x", "a"])
    out = []
    for (m, f), g in df.groupby(["model", "family"]):
        rho = g["x"].corr(g["a"], method="spearman") if g["x"].nunique() > 1 and g["a"].nunique() > 1 else float("nan")
        out.append({"model": m, "family": f, "runs": len(g), "distinct_answers": int(g["x"].nunique()),
                    "modal_answer": float(g["x"].mode().iloc[0]), "modal_share": float((g["x"] == g["x"].mode().iloc[0]).mean()),
                    "rho": rho})
    return pd.DataFrame(out)


def classify(row: dict, task: dict, stock: dict | None = None) -> str | None:
    """Category for one run, or None if the run is correct or not graded."""
    status = str(row.get("status", "")).lower()
    if status == "unparsed":
        return "unparsed"
    if status != "ok" or stats.parse_bool(row.get("correct")):
        return None
    fam, sub = task.get("family", ""), task.get("sub", "")
    truth = task.get("truth", {}) or {}
    ans, tol = task.get("answer"), float(task.get("tolerance_abs") or 0.0)

    if task.get("answer_type") == "label":
        pr = _stated_pr(str(row.get("response", "")))
        if pr is None:
            return "label_unexplained"
        true_yes = str(ans).lower() == "yes"
        return "pr_misread" if (pr > 200) != true_yes else "rule_misapplied"

    x, a = _f(row.get("parsed")), _f(ans)
    if x is None or a is None:
        return "unparsed"
    t = tol if tol > 0 else 0.5      # exact-match questions: half a unit

    if fam == "F8" and _near(x, _f(task.get("naive_answer")), t):
        return "calibration_trap"
    if fam == "F4":
        qt, rr = _f(truth.get("qt_ms")), _f(truth.get("rr_s"))
        if _near(x, qt, t):
            return "raw_qt"
        if rr and qt and (_near(x, qt / rr, t) or _near(x, qt * math.sqrt(rr), t)):
            return "bazett_misapplied"
    sv = (stock or {}).get((row.get("model"), fam, sub))
    if sv is not None and abs(x - sv) < 1e-6:
        return "stock_answer"
    if fam == "F7":
        nb = _f(truth.get("n_beats"))
        if nb is not None and x == nb and a != nb:
            return "counted_all_beats"
        return "missed_pvc" if x < a else "extra_pvc"
    near = abs(x - a) <= 2 * t
    # Patterns below only count when they are clearly separable from plain measurement error.
    if abs(a) > t and _near(x, -a, t) and not near:
        return "sign_flip"
    if fam in ("F6",) or sub == "gain_st":
        if abs(x) <= t and abs(a) > t:
            return "missed_st_shift"
    if task.get("unit") == "bpm":
        nb = _f(truth.get("n_beats"))
        speed = _f(task.get("speed_mm_s")) or 25.0
        dur = 150.0 / speed
        if nb and _near(x, nb * 60.0 / dur, 1.0):         # more specific than the box rule: check first
            return "six_second_count"
        boxes = [300.0 / k for k in range(1, 13)]
        if any(abs(x - b) <= 1.0 for b in boxes) and not any(abs(a - b) <= 1.0 for b in boxes):
            return "box_rule_rate"
    if not near:
        for k, cat in ((2.0, "factor_of_2"), (5.0, "box_size_slip")):
            if a != 0 and (_near(x, a * k, t) or _near(x, a / k, t)):
                return cat
    return "near_miss" if near else "gross_error"


def classify_runs(responses: pd.DataFrame, tasks: dict) -> pd.DataFrame:
    d = stats.prepare_responses(responses)
    stock = stock_values(d, tasks)
    rows = []
    for r in d.to_dict("records"):
        task = tasks.get(r["task_id"])
        if not task:
            continue
        cat = classify(r, task, stock)
        if cat is None:
            continue
        rows.append({"model": r["model"], "task_id": r["task_id"], "run_idx": r["run_idx"],
                     "family": task.get("family"), "sub": task.get("sub", ""), "category": cat,
                     "parsed": r.get("parsed"), "answer": task.get("answer"),
                     "response_tail": str(r.get("response", ""))[-240:]})
    return pd.DataFrame(rows, columns=["model", "task_id", "run_idx", "family", "sub", "category",
                                       "parsed", "answer", "response_tail"])


def summarize(failures: pd.DataFrame, responses: pd.DataFrame) -> dict:
    d = stats.prepare_responses(responses)
    graded = d[d["counted"]].groupby("model").size().to_dict()
    out = {"categories": CATEGORIES, "by_model": {}, "by_family": {}}
    for m, g in failures.groupby("model"):
        counts = g["category"].value_counts().to_dict()
        out["by_model"][m] = {"wrong": int(len(g)), "graded": int(graded.get(m, 0)),
                              "counts": {k: int(v) for k, v in counts.items()}}
    for (m, f), g in failures.groupby(["model", "family"]):
        out["by_family"].setdefault(m, {})[f] = {k: int(v) for k, v in g["category"].value_counts().items()}
    return out


def run_failures(results_dir, tasks_path) -> dict:
    results_dir = Path(results_dir)
    resp = stats.load_responses(results_dir / "responses.csv")
    tasks = stats.load_tasks(tasks_path)
    fails = classify_runs(resp, tasks)
    fails.to_csv(results_dir / "failures.csv", index=False)
    summary = summarize(fails, resp)
    tr = answer_tracking(resp, tasks)
    summary["tracking"] = json.loads(tr.to_json(orient="records")) if len(tr) else []
    (results_dir / "failures.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
