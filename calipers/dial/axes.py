"""Difficulty axes: one knob each, moved from easy to hard while everything else stays fixed.

A sweep builds the SAME strips (same seeds) at every level of an axis, so the only thing that
changes between levels is the knob. That paired design is what lets us say "this knob, and
nothing else, is what makes the model fail". Answers are still computed by the generator and
every task must still pass V1-V3; where the knob makes a task unverifiable, it is dropped and
counted (the "verifiable ceiling").
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Axis:
    name: str
    family: str
    knob: str                 # what is changed, in words
    unit: str
    levels: tuple[float, ...]  # easy -> hard
    description: str
    base_difficulty: int = 0  # clean strips, so the knob is the only nuisance
    probe_levels: tuple[float, ...] = ()  # beyond the shipped range: built and checked, never shipped


AXES: dict[str, Axis] = {
    "noise": Axis(
        "noise", "F2", "trace noise (SD)", "mV", (0.0, 0.01, 0.02, 0.03, 0.045),
        "White noise added to the drawn trace; question: PR interval.",
        probe_levels=(0.06, 0.08)),
    "p_amp": Axis(
        "p_amp", "F2", "P-wave height", "mV", (0.25, 0.18, 0.13, 0.09, 0.065),
        "Smaller P waves make P onset harder to see; question: PR interval.",
        probe_levels=(0.05, 0.04)),
    "avb_margin": Axis(
        "avb_margin", "F5", "distance of PR from 200 ms", "ms", (90.0, 75.0, 62.0, 52.0, 44.0),
        "PR is placed this far above or below the 200 ms rule threshold; question: "
        "first-degree AV block yes/no. Never closer than the 40 ms fairness margin."),
}


def position(axis: Axis, level_idx: int) -> float:
    """Dial position in [0, 1]: 0 = easiest level, 1 = hardest."""
    n = len(axis.levels)
    return 0.0 if n == 1 else level_idx / (n - 1)


def value_at(axis: Axis, pos: float) -> float:
    """Knob value at a (possibly fractional) dial position, linear between levels."""
    pos = float(np.clip(pos, 0.0, 1.0))
    xs = np.linspace(0.0, 1.0, len(axis.levels))
    return float(np.interp(pos, xs, axis.levels))


def pos_of(axis: Axis, value: float) -> float:
    """Inverse of value_at (levels are monotone)."""
    xs = np.linspace(0.0, 1.0, len(axis.levels))
    lv = np.array(axis.levels, float)
    if lv[0] > lv[-1]:
        return float(np.interp(-value, -lv, xs))
    return float(np.interp(value, lv, xs))


def apply(axis_name: str, spec, value: float):
    """Return a copy of a TaskSpec with this axis's knob set to `value`."""
    p = spec.params
    if axis_name == "noise":
        p = replace(p, noise_mv=round(float(value), 4))
    elif axis_name == "p_amp":
        p = replace(p, p_amp_mv=round(float(value), 4))
    elif axis_name == "avb_margin":
        side = 1.0 if p.pr_ms > 200.0 else -1.0       # keep the sampled yes/no balance
        pr = round(200.0 + side * float(value), 1)
        p = replace(p, pr_ms=pr, p_dur_ms=min(p.p_dur_ms, pr - 40.0))
    else:
        raise ValueError(f"unknown axis {axis_name!r}; known: {', '.join(AXES)}")
    return replace(spec, params=p)


def dial_fields(axis: Axis, value: float, level_idx: int | None = None) -> dict:
    d = {"dial_axis": axis.name, "dial_value": round(float(value), 4),
         "dial_pos": round(pos_of(axis, value), 4)}
    if level_idx is not None:
        d["dial_level"] = level_idx
    return d
