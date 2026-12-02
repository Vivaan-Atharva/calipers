"""3-run flip audit: how often would a 3-run evaluation have labelled an item differently?

For each (task, model) with k correct out of n counted runs, X ~ Hypergeom(n, k, 3) is the
number of correct runs in a random 3-run subset (drawn without replacement).

* P_flip = P(X <= 1) if k/n > 0.5 (n runs say pass, 3 runs say fail),
           P(X >= 2) if k/n < 0.5 (n runs say fail, 3 runs say pass),
           NaN if k/n == 0.5 (counted as a tie) or n < 3 (counted as insufficient).
* expected flips = sum of P_flip; flip share = expected flips / items with a defined P_flip.
* P_stumped3 = P(X <= 1): chance a 3-run eval calls the item "stumped" (majority wrong).
  Summed over items by certificate label, it gives the expected number of 3-run "stumped"
  calls that the certificate says are UNSTABLE or EASY.
* first-3 check (when responses are given): the verdict from each item's first three
  counted runs (lowest run_idx), i.e. what a 3-run benchmark would actually have reported.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import stats
from .stats import EASY, HARD, NO_DATA, UNSTABLE, FLIP_DRAWS, Z95

DEFINITIONS = {
    "item": "one (task, model) pair answered n times",
    "status_rules": "error runs excluded from n; truncated and unparsed runs count as wrong",
    "label": "HARD if Wilson-95 upper < 0.5; EASY if Wilson-95 lower > 0.5; else UNSTABLE",
    "p_flip": "k/n>0.5: P(X<=1); k/n<0.5: P(X>=2); X~Hypergeom(n, k, 3 draws); tie -> NaN",
    "flip_share": "sum(p_flip) / number of items with a defined p_flip (ties and n<3 excluded)",
    "p_stumped3": "P(X<=1): a 3-run eval calls the item stumped (majority wrong)",
}


def first_runs(responses: pd.DataFrame, draws: int = FLIP_DRAWS) -> pd.DataFrame:
    """k and n over each item's first ``draws`` counted runs (lowest run_idx)."""
    d = stats.prepare_responses(responses)
    d = d[d["counted"]].sort_values(["task_id", "model", "run_idx"])
    head = d.groupby(["task_id", "model"], sort=True).head(draws)
    out = head.groupby(["task_id", "model"], sort=True).agg(
        n_first=("correct_eff", "size"), k_first=("correct_eff", "sum")).reset_index()
    out["k_first"] = out["k_first"].astype(int)
    return out


def _f(x: Any) -> Any:
    """JSON-safe scalar."""
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return None if math.isnan(x) else x
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return _f(obj)


def summarize(items: pd.DataFrame) -> dict:
    """Audit numbers for a set of items (rows of a certificate, optionally with first-3 cols)."""
    n_items = int(len(items))
    n = items["n"].astype(int)
    k = items["k"].astype(int)
    no_data = n == 0
    insufficient = (n > 0) & (n < FLIP_DRAWS)
    tie = (n >= FLIP_DRAWS) & (2 * k == n)
    scored = items["p_flip3"].notna()
    exp_flips = float(items.loc[scored, "p_flip3"].sum())
    n_scored = int(scored.sum())
    labelled = n_items - int(no_data.sum())
    counts = {lab: int((items["label"] == lab).sum()) for lab in (HARD, UNSTABLE, EASY, NO_DATA)}
    st = items["p_stumped3"]
    stumped_by_label = {lab: float(st[(items["label"] == lab) & st.notna()].sum())
                        for lab in (HARD, UNSTABLE, EASY)}
    exp_stumped = float(st[st.notna()].sum())
    not_hard = stumped_by_label[UNSTABLE] + stumped_by_label[EASY]
    out = {
        "n_items": n_items,
        "n_tasks": int(items["task_id"].nunique()),
        "n_scored": n_scored,
        "n_ties": int(tie.sum()),
        "n_insufficient": int(insufficient.sum()),
        "n_no_data": int(no_data.sum()),
        "expected_flips": exp_flips,
        "flip_share": exp_flips / n_scored if n_scored else float("nan"),
        "n_at_risk": int((items.loc[scored, "p_flip3"] > 0).sum()),
        "label_counts": counts,
        "unstable_share": counts[UNSTABLE] / labelled if labelled else float("nan"),
        "hard_share": counts[HARD] / labelled if labelled else float("nan"),
        "easy_share": counts[EASY] / labelled if labelled else float("nan"),
        "n_majority_fail": int(((n > 0) & (2 * k < n)).sum()),
        "expected_3run_stumped": exp_stumped,
        "expected_3run_stumped_by_label": stumped_by_label,
        "expected_3run_stumped_not_hard": not_hard,
        "share_3run_stumped_not_hard": not_hard / exp_stumped if exp_stumped > 0 else float("nan"),
    }
    if "k_first" in items.columns:
        f = items.dropna(subset=["k_first"])
        f = f[f["n_first"] >= FLIP_DRAWS]
        kf = f["k_first"].astype(int)
        maj_n = np.sign(2 * f["k"].astype(int) - f["n"].astype(int))  # +1 pass, -1 fail, 0 tie
        first_pass = 2 * kf > FLIP_DRAWS
        decided = maj_n != 0
        flips = decided & (first_pass != (maj_n > 0))
        stumped = ~first_pass
        out["first3"] = {
            "n_items": int(len(f)),
            "n_decided": int(decided.sum()),
            "flips": int(flips.sum()),
            "flip_share": float(flips.sum() / decided.sum()) if decided.sum() else float("nan"),
            "stumped": int(stumped.sum()),
            "stumped_by_label": {lab: int((stumped & (f["label"] == lab)).sum())
                                 for lab in (HARD, UNSTABLE, EASY)},
        }
        s = out["first3"]["stumped_by_label"]
        out["first3"]["stumped_not_hard"] = s[UNSTABLE] + s[EASY]
    return out


def reference_curve(n: int, z: float = Z95) -> list[dict]:
    """Label, Wilson CI and 3-run flip probability for every k at a given n."""
    rows = []
    for k in range(n + 1):
        lo, hi = stats.wilson(k, n, z)
        rows.append({"k": k, "n": n, "lo": lo, "hi": hi, "label": stats.label(k, n, z),
                     "p_flip3": stats.flip_probability(k, n),
                     "p_stumped3": stats.p_majority_fail(k, n)})
    return rows


def _headline(o: dict) -> str:
    if not o["n_scored"]:
        return "No items with at least 3 counted runs; flip audit not computed."
    return (f"{100 * o['flip_share']:.0f}% of items a 3-run eval would label differently "
            f"(expected {o['expected_flips']:.1f} of {o['n_scored']} (task, model) items get a "
            f"different pass/fail majority from 3 runs than from all runs).")


def build_audit(cert: pd.DataFrame, responses: pd.DataFrame | None = None,
                z: float = Z95) -> dict:
    """The audit.json payload. ``cert`` is the output of stats.certificate()."""
    items = cert.copy()
    if responses is not None and len(responses):
        fr = first_runs(responses)
        items = items.merge(fr, on=["task_id", "model"], how="left")
    overall = summarize(items)
    by_model = {m: summarize(g) for m, g in items.groupby("model", sort=True)}
    by_family = {f: summarize(g) for f, g in items.groupby("family", sort=True)}
    ns = items.loc[items["n"] > 0, "n"]
    n_mode = int(ns.mode().min()) if len(ns) else 10
    payload = {
        "version": 1,
        "draws": FLIP_DRAWS,
        "z": z,
        "definitions": DEFINITIONS,
        "n_runs_mode": n_mode,
        "wilson_upper_0_of_3": stats.wilson(0, 3, z)[1],
        "headline": _headline(overall),
        "overall": overall,
        "by_model": by_model,
        "by_family": by_family,
        "reference_curve": reference_curve(n_mode, z),
    }
    return _clean(payload)


def write_audit(audit: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(audit), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def run_audit(results_dir: str | Path, tasks_path: str | Path | None = None,
              write: bool = True) -> dict:
    """Certificate + audit for results_dir/responses.csv; writes certificate.csv and audit.json."""
    results_dir = Path(results_dir)
    responses = stats.load_responses(results_dir / "responses.csv")
    tasks = stats.load_tasks(tasks_path) if tasks_path and Path(tasks_path).exists() else None
    cert = stats.certificate(responses, tasks)
    audit = build_audit(cert, responses)
    if write:
        stats.write_certificate(cert, results_dir / "certificate.csv")
        write_audit(audit, results_dir / "audit.json")
    return audit


if __name__ == "__main__":  # python -m calipers.certify.audit RESULTS_DIR [TASKS_JSONL]
    import sys
    a = run_audit(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    print(a["headline"])


def flip_audit(certificate_df: pd.DataFrame, responses: pd.DataFrame | None = None) -> dict:
    """Audit dict for a certificate (alias of build_audit, used by cli.py)."""
    return build_audit(certificate_df, responses)
