"""Fit each model's accuracy against the dial and solve for a target accuracy.

Model: P(correct) = 1 / (1 + exp(-(a + b * pos))), pos in [0, 1] (0 = easiest level).
Fitted by maximum likelihood on every graded run (status ok or unparsed; errors and
truncations are left out, as in the certificate), with a tiny constant ridge on (a, b) so a model that is
perfect or hopeless everywhere still gives a finite fit. Uncertainty comes from a cluster
bootstrap over strips (seeds): a strip appears at every level, so its runs are resampled
together, which keeps the paired design honest.

target: pos* = (logit(t) - a) / b, reported with its bootstrap 95 % interval and mapped back
to a knob value. Status says when the target cannot be reached inside the swept range.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from calipers.certify import stats
from calipers.dial.axes import AXES, value_at

RIDGE = 0.05   # constant (not per-run) penalty: keeps separable fits finite, negligible otherwise
GRID = np.linspace(0.0, 1.0, 21)


def _logistic(z):
    return 1.0 / (1.0 + np.exp(-z))


def fit_logistic(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, float)
    y = np.asarray(y, float)

    def nll(w):
        z = w[0] + w[1] * x
        # log(1 + e^z) computed stably
        return float(np.sum(np.logaddexp(0.0, z) - y * z) + RIDGE * (w[0] ** 2 + w[1] ** 2))

    def grad(w):
        p = _logistic(w[0] + w[1] * x)
        r = p - y
        return np.array([r.sum() + 2 * RIDGE * w[0], (r * x).sum() + 2 * RIDGE * w[1]])

    res = minimize(nll, np.zeros(2), jac=grad, method="BFGS")
    return float(res.x[0]), float(res.x[1])


def _graded(responses: pd.DataFrame, tasks: dict) -> pd.DataFrame:
    d = stats.prepare_responses(responses)
    d = d[d["status"].isin(["ok", "unparsed"])].copy()
    d["axis"] = [tasks.get(t, {}).get("dial_axis") for t in d["task_id"]]
    d = d[d["axis"].notna()].copy()
    d["pos"] = [float(tasks[t]["dial_pos"]) for t in d["task_id"]]
    d["value"] = [float(tasks[t]["dial_value"]) for t in d["task_id"]]
    d["seed"] = [int(tasks[t]["seed"]) for t in d["task_id"]]
    d["y"] = d["correct_eff"].astype(float)
    return d


def _solve(a: float, b: float, target: float) -> float:
    return (math.log(target / (1 - target)) - a) / b if b != 0 else float("nan")


def fit_dial(responses: pd.DataFrame, tasks: dict, n_boot: int = 400, seed: int = 0,
             targets=(0.5, 0.3)) -> dict:
    d = _graded(responses, tasks)
    rng = np.random.default_rng(seed)
    out: dict = {"model": "logistic in dial position; cluster bootstrap over strips",
                 "n_boot": n_boot, "axes": {}}
    for axis_name, da in d.groupby("axis", sort=True):
        ax = AXES[axis_name]
        entry = {"family": ax.family, "knob": ax.knob, "unit": ax.unit, "levels": list(ax.levels),
                 "description": ax.description, "models": {}}
        for model, dm in da.groupby("model", sort=True):
            x, y = dm["pos"].to_numpy(), dm["y"].to_numpy()
            a, b = fit_logistic(x, y)
            seeds = dm["seed"].unique()
            by_seed = {s: g for s, g in dm.groupby("seed")}
            boots = []
            for _ in range(n_boot):
                pick = rng.choice(seeds, size=len(seeds), replace=True)
                g = pd.concat([by_seed[s] for s in pick])
                boots.append(fit_logistic(g["pos"].to_numpy(), g["y"].to_numpy()))
            boots = np.array(boots)
            curves = _logistic(boots[:, :1] + boots[:, 1:] * GRID[None, :])
            levels = []
            for li, v in enumerate(ax.levels):
                dl = dm[np.isclose(dm["value"], v)]
                k, n = int(dl["y"].sum()), int(len(dl))
                lo, hi = stats.wilson(k, n)
                levels.append({"value": v, "pos": li / (len(ax.levels) - 1), "k": k, "n": n,
                               "acc": k / n if n else float("nan"), "lo": lo, "hi": hi,
                               "n_strips": int(dl["seed"].nunique())})
            b_lo, b_hi = np.percentile(boots[:, 1], [2.5, 97.5])
            m = {"a": a, "b": b, "b_ci": [float(b_lo), float(b_hi)],
                 "trend": "harder" if b_hi < 0 else ("easier" if b_lo > 0 else "no clear trend"),
                 "n_runs": int(len(dm)), "n_strips": int(len(seeds)), "levels": levels,
                 "curve": [{"pos": float(p), "value": value_at(ax, p), "p": float(_logistic(a + b * p)),
                            "lo": float(lo_), "hi": float(hi_)}
                           for p, lo_, hi_ in zip(GRID, *np.percentile(curves, [2.5, 97.5], axis=0))],
                 "targets": {}}
            for t in targets:
                info = target_info(ax, a, b, boots, t)
                if m["trend"] != "harder" and info["status"] == "ok":
                    info.update(status="no clear trend: the dial does not control this model",
                                pos_ci=None, value_ci=None)
                m["targets"][f"{t:g}"] = info
            entry["models"][model] = m
        out["axes"][axis_name] = entry
    return out


def target_info(ax, a: float, b: float, boots: np.ndarray, t: float) -> dict:
    p0, p1 = _logistic(a), _logistic(a + b)       # accuracy at the easiest / hardest level
    if p0 <= t:
        status, pos = "at or below target already at the easiest level", 0.0
    elif p1 > t:
        status, pos = "never this hard inside the swept range", 1.0
    else:
        status, pos = "ok", float(np.clip(_solve(a, b, t), 0.0, 1.0))
    sols = np.array([_solve(ba, bb, t) for ba, bb in boots if bb < 0])
    ci = [float(np.clip(v, 0, 1)) for v in np.percentile(sols, [2.5, 97.5])] if len(sols) > 10 else None
    return {"target_acc": t, "status": status, "pos": pos, "value": value_at(ax, pos),
            "pos_ci": ci, "value_ci": sorted(value_at(ax, v) for v in ci) if ci else None}


def run_fit(results_dir, tasks_dir, n_boot: int = 400) -> dict:
    results_dir, tasks_dir = Path(results_dir), Path(tasks_dir)
    resp = stats.load_responses(results_dir / "responses.csv")
    tasks = stats.load_tasks(tasks_dir / "tasks.jsonl")
    fit = fit_dial(resp, tasks, n_boot=n_boot)
    (results_dir / "dial.json").write_text(json.dumps(fit, indent=2, default=float) + "\n")
    return fit
