"""Reliability-certificate statistics for Calipers.

Definitions (also in calipers/certify/CERTIFY.md):

* Run status rules. ``ok`` runs count in n and are scored by the ``correct`` column.
  ``truncated`` and ``unparsed`` runs count in n and are always WRONG, whatever the
  ``correct`` column says (a cut-off or unreadable reply is not an answer).
  ``error`` runs (transport/API failure, the model never answered) are EXCLUDED from n
  and counted in ``n_errors``. Any other status raises ``ValueError``.
* ``wilson(k, n)``: Wilson score interval, z = 1.959964 (95 %). n = 0 gives (0, 1).
* ``label(k, n)``: HARD if Wilson upper < 0.5, EASY if Wilson lower > 0.5, else
  UNSTABLE; NO_DATA when n = 0 (every run errored).
* ``flip_probability(k, n)``: chance that a 3-run subset (drawn without replacement
  from the n runs) has a different majority verdict than the n-run majority.
* Agreement: numeric answers are "the same" when they lie within half the question's
  tolerance of the modal answer, so two agreeing answers differ by at most one
  tolerance (tolerance 0 means exact match). Labels compare case-insensitively.
"""
from __future__ import annotations

import json
import math
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

Z95 = 1.959964

HARD = "HARD"
UNSTABLE = "UNSTABLE"
EASY = "EASY"
NO_DATA = "NO_DATA"
LABELS = (HARD, UNSTABLE, EASY)

COUNTED_STATUSES = ("ok", "truncated", "unparsed")
EXCLUDED_STATUSES = ("error",)
KNOWN_STATUSES = COUNTED_STATUSES + EXCLUDED_STATUSES
NUMERIC_TYPES = ("number", "integer")
FLIP_DRAWS = 3
_EPS = 1e-9

CERT_COLUMNS = [
    "task_id", "model", "family", "answer_type", "tolerance_abs", "ref_answer",
    "n", "k", "acc", "lo", "hi", "label", "majority", "p_flip3", "p_stumped3",
    "modal_answer", "agreement", "n_wrong", "modal_wrong_answer", "wrong_consistency",
    "n_errors", "n_truncated", "n_unparsed",
]


# --------------------------------------------------------------------------- intervals

def wilson(k: float, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n.

    ``k`` may be fractional (used for task-averaged accuracies). ``n <= 0`` returns the
    vacuous interval (0.0, 1.0). k = 0 gives lo = 0 exactly and k = n gives hi = 1.
    """
    if n is None or n <= 0 or (isinstance(n, float) and math.isnan(n)):
        return (0.0, 1.0)
    if k < 0 or k > n:
        raise ValueError(f"wilson: need 0 <= k <= n, got k={k}, n={n}")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    lo = 0.0 if k == 0 else max(0.0, centre - half)
    hi = 1.0 if k == n else min(1.0, centre + half)
    return (lo, hi)


def label(k: float, n: int, z: float = Z95) -> str:
    """HARD if Wilson upper < 0.5; EASY if Wilson lower > 0.5; else UNSTABLE (n=0: NO_DATA)."""
    if n is None or n <= 0:
        return NO_DATA
    lo, hi = wilson(k, n, z)
    if hi < 0.5:
        return HARD
    if lo > 0.5:
        return EASY
    return UNSTABLE


# --------------------------------------------------------------------------- 3-run flips

def _check_draws(draws: int) -> None:
    if draws < 1 or draws % 2 == 0:
        raise ValueError("draws must be a positive odd number (majority must be defined)")


def p_majority_fail(k: int, n: int, draws: int = FLIP_DRAWS) -> float:
    """P(a random ``draws``-run subset of the n runs has a failing majority).

    With X ~ Hypergeom(population n, successes k, draws), this is P(X <= (draws-1)/2);
    for 3 draws P(X <= 1), i.e. the 3-run rule calls the item "stumped". NaN if n < draws.
    """
    _check_draws(draws)
    k, n = int(k), int(n)
    if n < draws:
        return float("nan")
    return float(hypergeom.cdf((draws - 1) // 2, n, k, draws))


def flip_probability(k: int, n: int, draws: int = FLIP_DRAWS) -> float:
    """P(the ``draws``-run majority verdict differs from the n-run majority verdict).

    n-run says pass (k/n > 0.5): P(X <= 1).  n-run says fail (k/n < 0.5): P(X >= 2).
    Tie (k/n == 0.5) or n < draws: NaN.
    """
    _check_draws(draws)
    k, n = int(k), int(n)
    if n < draws or 2 * k == n:
        return float("nan")
    thr = (draws - 1) // 2
    if 2 * k > n:
        return float(hypergeom.cdf(thr, n, k, draws))
    return float(hypergeom.sf(thr, n, k, draws))


def majority(k: int, n: int) -> str:
    if n <= 0:
        return "none"
    if 2 * k > n:
        return "pass"
    if 2 * k < n:
        return "fail"
    return "tie"


# --------------------------------------------------------------------------- answers

def parse_bool(x: Any) -> bool:
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if x is None:
        return False
    if isinstance(x, (int, float, np.integer, np.floating)):
        return not (isinstance(x, float) and math.isnan(x)) and x != 0
    return str(x).strip().lower() in ("true", "1", "yes", "y", "t")


def to_number(x: Any) -> float | None:
    if x is None:
        return None
    if isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool):
        v = float(x)
        return None if math.isnan(v) else v
    s = str(x).strip()
    if not s or s.lower() in ("nan", "none", "null"):
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return None if math.isnan(v) else v


def norm_label(x: Any) -> str | None:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    s = str(x).strip().lower()
    return s or None


def modal_answer(values: Iterable[Any], tol: float = 0.0, numeric: bool = True) -> tuple[Any, int]:
    """Most common answer and how many values match it.

    Numeric: the modal answer is the observed value m that maximises the number of
    values within tol/2 of m (ties: smaller total distance, then smaller m).
    Labels: most frequent normalised label (ties: alphabetical). None values are ignored.
    """
    vals = [v for v in values if v is not None]
    if not vals:
        return None, 0
    if numeric:
        arr = np.asarray(vals, dtype=float)
        half = max(float(tol or 0.0), 0.0) / 2.0 + _EPS
        best_key, best_m, best_c = None, None, 0
        for m in np.unique(arr):
            dist = np.abs(arr - m)
            inside = dist <= half
            key = (-int(inside.sum()), float(dist[inside].sum()), float(m))
            if best_key is None or key < best_key:
                best_key, best_m, best_c = key, float(m), int(inside.sum())
        return best_m, best_c
    counts = Counter(vals)
    top = max(counts.values())
    return min(v for v, c in counts.items() if c == top), top


# --------------------------------------------------------------------------- loading

def load_responses(path: str | Path) -> pd.DataFrame:
    """Read responses.csv as strings (no NA coercion: empty stays "")."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def load_tasks(path: str | Path) -> dict[str, dict]:
    """Read tasks.jsonl into {task_id: record}."""
    out: dict[str, dict] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rec = json.loads(line)
                out[str(rec["task_id"])] = rec
    return out


def _task_meta(tasks: Any) -> dict[str, dict]:
    if tasks is None:
        return {}
    if isinstance(tasks, pd.DataFrame):
        return {str(r["task_id"]): dict(r) for r in tasks.to_dict("records")}
    if isinstance(tasks, Mapping):
        return {str(k): dict(v) for k, v in tasks.items()}
    return {str(r["task_id"]): dict(r) for r in tasks}


def prepare_responses(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise a responses frame and apply the status rules.

    Adds ``counted`` (status in ok/truncated/unparsed) and ``correct_eff`` (ok and correct).
    Duplicate (model, task_id, run_idx) rows keep the last one, with a warning.
    """
    need = {"model", "task_id", "run_idx", "status", "correct"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"responses are missing columns: {sorted(missing)}")
    d = df.copy()
    for col in ("parsed", "question_type", "ref_answer", "response", "finish_reason", "error"):
        if col not in d.columns:
            d[col] = ""
    d["model"] = d["model"].astype(str).str.strip()
    d["task_id"] = d["task_id"].astype(str).str.strip()
    d["run_idx"] = pd.to_numeric(d["run_idx"], errors="raise").astype(int)
    d["status"] = d["status"].astype(str).str.strip().str.lower()
    bad = sorted(set(d["status"]) - set(KNOWN_STATUSES))
    if bad:
        raise ValueError(f"unknown status values {bad}; expected one of {KNOWN_STATUSES}")
    d["correct"] = [parse_bool(x) for x in d["correct"]]
    d["parsed"] = ["" if x is None or (isinstance(x, float) and math.isnan(x)) else str(x)
                   for x in d["parsed"]]
    dup = d.duplicated(["model", "task_id", "run_idx"], keep="last")
    if dup.any():
        warnings.warn(f"{int(dup.sum())} duplicate (model, task_id, run_idx) rows; keeping the last")
        d = d[~dup]
    d["counted"] = d["status"].isin(COUNTED_STATUSES)
    d["correct_eff"] = (d["status"] == "ok") & d["correct"]
    return d.sort_values(["model", "task_id", "run_idx"]).reset_index(drop=True)


# --------------------------------------------------------------------------- certificate

def _is_numeric(answer_type: str | None, parsed: list[str]) -> bool:
    if answer_type:
        return answer_type in NUMERIC_TYPES
    nonempty = [p for p in parsed if p.strip()]
    return bool(nonempty) and all(to_number(p) is not None for p in nonempty)


def _fmt_modal(v: Any, answer_type: str | None) -> Any:
    if v is None:
        return None
    if answer_type == "integer" and float(v).is_integer():
        return int(v)
    return v


def certificate(responses_df: pd.DataFrame, tasks: Any = None, z: float = Z95,
                draws: int = FLIP_DRAWS) -> pd.DataFrame:
    """One row per (task_id, model) with n, k, Wilson CI, label, flip probability,
    modal answer, agreement and wrong-answer consistency.

    ``tasks`` (optional) maps task_id -> record with ``answer_type``, ``tolerance_abs``
    and ``family`` (as in tasks.jsonl). Without it the answer type is inferred from the
    parsed values, tolerance falls back to a ``tolerance_abs`` column in the responses
    or 0 (exact match), and family comes from ``question_type``.
    """
    d = prepare_responses(responses_df)
    meta = _task_meta(tasks)
    has_tol_col = "tolerance_abs" in d.columns
    rows = []
    for (task_id, model), g in d.groupby(["task_id", "model"], sort=True):
        m = meta.get(task_id, {})
        fam = m.get("family") or next((q for q in g["question_type"] if q), "")
        tol = to_number(m.get("tolerance_abs"))
        if tol is None and has_tol_col:
            tol = next((to_number(t) for t in g["tolerance_abs"] if to_number(t) is not None), None)
        tol = float(tol or 0.0)
        valid = g[g["counted"]]
        n = int(len(valid))
        k = int(valid["correct_eff"].sum())
        answer_type = m.get("answer_type") or None
        numeric = _is_numeric(answer_type, list(valid["parsed"]))
        conv = to_number if numeric else norm_label
        values = [conv(p) for p in valid["parsed"]]
        wrong_values = [v for v, c in zip(values, valid["correct_eff"]) if not c]
        mode, mode_count = modal_answer(values, tol, numeric)
        wmode, wcount = modal_answer(wrong_values, tol, numeric)
        n_wrong_parsed = sum(v is not None for v in wrong_values)
        lo, hi = wilson(k, n, z)
        ref = m.get("answer")
        if ref is None:
            ref = next((r for r in g["ref_answer"] if r), None)
        rows.append({
            "task_id": task_id,
            "model": model,
            "family": fam,
            "answer_type": answer_type or ("number" if numeric else "label"),
            "tolerance_abs": tol,
            "ref_answer": ref,
            "n": n,
            "k": k,
            "acc": k / n if n else float("nan"),
            "lo": lo,
            "hi": hi,
            "label": label(k, n, z),
            "majority": majority(k, n),
            "p_flip3": flip_probability(k, n, draws),
            "p_stumped3": p_majority_fail(k, n, draws),
            "modal_answer": _fmt_modal(mode, answer_type),
            "agreement": (mode_count / n) if (n and mode is not None) else float("nan"),
            "n_wrong": n - k,
            "modal_wrong_answer": _fmt_modal(wmode, answer_type) if n_wrong_parsed >= 2 else None,
            "wrong_consistency": (wcount / n_wrong_parsed) if n_wrong_parsed >= 2 else float("nan"),
            "n_errors": int((g["status"] == "error").sum()),
            "n_truncated": int((g["status"] == "truncated").sum()),
            "n_unparsed": int((g["status"] == "unparsed").sum()),
        })
    return pd.DataFrame(rows, columns=CERT_COLUMNS)


def model_family_summary(cert: pd.DataFrame, z: float = Z95, include_all: bool = True) -> pd.DataFrame:
    """Accuracy with Wilson CI and HARD/UNSTABLE/EASY counts per model x family.

    acc = mean over tasks of k_i/n_i (each task weighs the same). The interval is Wilson
    with p = acc and n = number of tasks: conservative, because the n repeated runs of a
    task are not independent evidence about the model's accuracy over tasks.
    ``acc_runs`` (pooled k/n over runs) is reported alongside. With ``include_all`` each
    model also gets a family "ALL" row.
    """
    rows = []

    def one(model: str, fam: str, sub: pd.DataFrame) -> dict:
        has = sub[sub["n"] > 0]
        nt = int(len(has))
        acc = float(has["acc"].mean()) if nt else float("nan")
        lo, hi = wilson(acc * nt, nt, z) if nt else (float("nan"), float("nan"))
        n_runs, k_runs = int(sub["n"].sum()), int(sub["k"].sum())
        counts = sub["label"].value_counts()
        return {
            "model": model, "family": fam, "n_tasks": nt, "n_runs": n_runs, "k_runs": k_runs,
            "acc": acc, "lo": lo, "hi": hi,
            "acc_runs": k_runs / n_runs if n_runs else float("nan"),
            "n_HARD": int(counts.get(HARD, 0)), "n_UNSTABLE": int(counts.get(UNSTABLE, 0)),
            "n_EASY": int(counts.get(EASY, 0)), "n_NO_DATA": int(counts.get(NO_DATA, 0)),
            "mean_agreement": float(has["agreement"].mean()) if nt else float("nan"),
            "share_full_agreement": float((has["agreement"] >= 1 - _EPS).mean()) if nt else float("nan"),
            "mean_wrong_consistency": float(sub["wrong_consistency"].mean())
            if sub["wrong_consistency"].notna().any() else float("nan"),
            "n_errors": int(sub["n_errors"].sum()),
        }

    for (model, fam), sub in cert.groupby(["model", "family"], sort=True):
        rows.append(one(model, fam, sub))
    if include_all:
        for model, sub in cert.groupby("model", sort=True):
            rows.append(one(model, "ALL", sub))
    return pd.DataFrame(rows)


def write_certificate(cert: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cert.to_csv(path, index=False, float_format="%.6g")
    return path


def certify_results(results_dir: str | Path, tasks_path: str | Path | None = None,
                    out_path: str | Path | None = None) -> pd.DataFrame:
    """Read results_dir/responses.csv (+ tasks.jsonl), write results_dir/certificate.csv."""
    results_dir = Path(results_dir)
    responses = load_responses(results_dir / "responses.csv")
    tasks = load_tasks(tasks_path) if tasks_path and Path(tasks_path).exists() else None
    cert = certificate(responses, tasks)
    write_certificate(cert, out_path or results_dir / "certificate.csv")
    return cert
