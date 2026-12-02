"""Build dial task sets.

    build_sweep  : paired sweep, n strips x every level of each axis
    build_target : n strips at one knob value (e.g. the value predicted to give 30 % accuracy)

Both write the normal task-set layout (tasks.jsonl, images/, funnel.json, build_config.json,
manifest.sha256), so eval, certify, report, check and rebuild work on them unchanged.
"""
from __future__ import annotations

import json
from pathlib import Path

from calipers.dial.axes import AXES, apply, dial_fields
from calipers.gen.task import build_one, write_manifest
from calipers.types import GENERATOR_VERSION

AXIS_SEED_STRIDE = 100_000
SWEEP_SEED_BASE = 50_000_000
MAX_ATTEMPTS = 40


def _write(out: Path, records: list[dict], funnel: dict, config: dict) -> None:
    with open(out / "tasks.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")
    for name, obj in (("funnel.json", funnel), ("build_config.json", config)):
        with open(out / name, "w", encoding="utf-8", newline="\n") as f:
            json.dump(obj, f, indent=2, sort_keys=True)
            f.write("\n")
    write_manifest(out)


def _build_at(axis_name: str, seed: int, value: float, level_idx, validate: bool, prefix: str):
    ax = AXES[axis_name]
    return build_one(ax.family, seed, ax.base_difficulty, validate,
                     tweak=lambda sp: apply(axis_name, sp, value),
                     extra=dial_fields(ax, value, level_idx), id_prefix=prefix)


def build_sweep(out_dir, axes=("noise", "p_amp", "avb_margin"), n_per_level: int = 10,
                seed0: int = 1, validate: bool = True, log=print) -> dict:
    from calipers.gen import render
    out = Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    funnel: dict = {"kind": "dial_sweep", "generated": 0, "passed_all": 0, "reasons": {}, "dial": {}}
    for ai, name in enumerate(axes):
        ax = AXES[name]
        lvl_stats = [{"value": v, "attempted": 0, "passed": 0, "reasons": {}} for v in ax.levels]
        probe_stats = [{"value": v, "attempted": 0, "passed": 0, "reasons": {}} for v in ax.probe_levels]
        seed = SWEEP_SEED_BASE + seed0 + ai * AXIS_SEED_STRIDE
        accepted = attempts = 0
        while accepted < n_per_level and attempts < n_per_level * MAX_ATTEMPTS:
            attempts += 1
            built = []
            for li, v in enumerate(ax.levels):       # stop at the first level that fails
                rec, img, _s, _m, _c, reason = _build_at(name, seed, v, li, validate, f"dial-{name}-L{li}-")
                st = lvl_stats[li]
                st["attempted"] += 1
                funnel["generated"] += 1
                if reason is not None:
                    key = reason.split(":")[0] if reason.startswith(("gen_", "render_")) else reason
                    st["reasons"][key] = st["reasons"].get(key, 0) + 1
                    funnel["reasons"][key] = funnel["reasons"].get(key, 0) + 1
                    break
                st["passed"] += 1
                funnel["passed_all"] += 1
                built.append((rec, img))
            if len(built) == len(ax.levels):          # paired: keep the seed only if every level ships
                for rec, img in built:
                    render.save_png(img, out / rec["image"])
                    records.append(rec)
                accepted += 1
                for pi, v in enumerate(ax.probe_levels):   # where does verification stop?
                    reason = _build_at(name, seed, v, None, validate, "probe-")[-1]
                    pst = probe_stats[pi]
                    pst["attempted"] += 1
                    if reason is None:
                        pst["passed"] += 1
                    else:
                        pst["reasons"][reason] = pst["reasons"].get(reason, 0) + 1
            seed += 1
        funnel["dial"][name] = {"accepted_seeds": accepted, "attempted_seeds": attempts, "levels": lvl_stats,
                                "probes": probe_stats}
        log(f"[dial] {name}: {accepted} paired strips x {len(ax.levels)} levels "
            f"({attempts} seeds tried)")
    config = {"kind": "dial_sweep", "axes": list(axes), "n_per_level": n_per_level, "seed0": seed0,
              "validate": validate, "generator_version": GENERATOR_VERSION}
    _write(out, records, funnel, config)
    return funnel


def build_target(out_dir, axis: str, value: float, n: int = 20, seed0: int = 1,
                 validate: bool = True, target: dict | None = None, log=print) -> dict:
    """n verified strips with the knob at `value` (any value inside the axis range)."""
    from calipers.gen import render
    ax = AXES[axis]
    lo, hi = min(ax.levels), max(ax.levels)
    if not lo - 1e-9 <= value <= hi + 1e-9:
        raise ValueError(f"{axis} value {value} outside the swept range [{lo}, {hi}]")
    out = Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    records, funnel = [], {"kind": "dial_target", "generated": 0, "passed_all": 0, "reasons": {}}
    seed = SWEEP_SEED_BASE + 7 * AXIS_SEED_STRIDE + seed0
    attempts = 0
    while len(records) < n and attempts < n * MAX_ATTEMPTS:
        attempts += 1
        rec, img, _s, _m, _c, reason = _build_at(axis, seed, value, None, validate, f"dialT-{axis}-")
        seed += 1
        funnel["generated"] += 1
        if reason is not None:
            funnel["reasons"][reason] = funnel["reasons"].get(reason, 0) + 1
            continue
        if target:
            rec["dial_target"] = target
        render.save_png(img, out / rec["image"])
        records.append(rec)
        funnel["passed_all"] += 1
    config = {"kind": "dial_target", "axis": axis, "value": value, "n": n, "seed0": seed0,
              "validate": validate, "target": target, "generator_version": GENERATOR_VERSION}
    _write(out, records, funnel, config)
    log(f"[dial] target {axis}={value:g}: {len(records)} tasks ({attempts} seeds tried)")
    return funnel
