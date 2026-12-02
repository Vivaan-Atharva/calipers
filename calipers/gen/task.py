"""Build a task set: sample -> generate -> question -> render -> validate -> write.

Output layout (tasks/<set>/):
    tasks.jsonl        one record per accepted task (see CONTRACT.md)
    images/<id>.png    the strip shown to models
    funnel.json        how many candidates survived each stage, and why the rest were dropped
    manifest.sha256    sha256 of every file above, sorted; `rebuild` compares against it
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

from calipers.types import GENERATOR_VERSION

FAMILY_SEED_STRIDE = 1_000_000
MAX_ATTEMPTS_PER_TASK = 50


def _task_id(family: str, difficulty: int, seed: int) -> str:
    return f"{family}-d{difficulty}-{seed:07d}"


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if hasattr(x, "item") and callable(getattr(x, "item")):  # numpy scalar
        return x.item()
    if isinstance(x, float):
        return round(x, 6)
    return x


def build_one(family: str, seed: int, difficulty: int, validate: bool = True,
              tweak=None, extra: dict | None = None, id_prefix: str = ""):
    """Return (record, img, sig, meta, checks, reject_reason). reject_reason is None on success.

    tweak(spec) -> spec lets the difficulty dial override one knob after sampling; the answer is
    still computed from the generator and the task must still pass V1-V3. extra is merged into
    the record (e.g. dial_axis, dial_level).
    """
    from calipers.gen import families, render, signal
    from calipers.validate.run import validate_task

    spec = families.sample_spec(family, seed, difficulty)
    if tweak is not None:
        spec = tweak(spec)
        if spec is None:
            return None, None, None, None, [], "tweak_reject"
    try:
        sig = signal.generate(spec.params)
    except ValueError as e:
        return None, None, None, None, [], f"gen_reject:{str(e)[:40]}"
    truth = signal.compute_truth(sig)
    q = families.make_question(spec, truth)
    if q is None:
        return None, None, sig, None, [], "fairness_reject"
    try:
        img, meta = render.render(sig, spec.speed_mm_s, spec.gain_mm_mv, spec.style)
    except ValueError as e:
        return None, None, sig, None, [], f"render_reject:{str(e)[:40]}"

    checks = []
    if validate:
        measure = getattr(spec, "sub", "") or None
        try:
            checks = validate_task(sig, truth, q, img, meta, measure=measure)
        except TypeError:  # validator without the optional measure kwarg
            checks = validate_task(sig, truth, q, img, meta)

    naive = None
    if hasattr(families, "naive_answer"):
        naive = families.naive_answer(spec, truth)

    tid = id_prefix + _task_id(family, difficulty, seed)
    rec = {
        "task_id": tid,
        "seed": seed,
        "family": family,
        "difficulty": difficulty,
        "sub": getattr(spec, "sub", ""),
        "image": f"images/{tid}.png",
        "question": q.text,
        "answer": q.answer,
        "answer_type": q.answer_type,
        "unit": q.unit,
        "tolerance_abs": q.tolerance_abs,
        "labels": list(q.labels),
        "naive_answer": naive,
        "speed_mm_s": spec.speed_mm_s,
        "gain_mm_mv": spec.gain_mm_mv,
        "style": spec.style,
        "params": spec.params.to_dict(),
        "truth": truth.to_dict(),
        "render": meta.to_dict(),
        "checks": [{"name": c.name, "ok": c.ok, "reason": c.reason} for c in checks],
        "generator_version": GENERATOR_VERSION,
    }
    if extra:
        rec.update(extra)
    reason = None
    for c in checks:
        if not c.ok:
            reason = f"{c.name}:{c.reason or 'fail'}"
            break
    return _jsonable(rec), img, sig, meta, checks, reason


def build_set(out_dir: str | os.PathLike, n_per_family: int, families_: list[str] | None = None,
              difficulties: list[int] | tuple[int, ...] = (1,), seed0: int = 1, validate: bool = True,
              log=print) -> dict:
    """Build n_per_family accepted tasks for every (family, difficulty). Fully deterministic."""
    from calipers.gen import families, render

    out = Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    fams = list(families_ or families.FAMILIES)
    funnel = {"generated": 0, "passed_v1": 0, "passed_v2": 0, "passed_v3": 0, "passed_all": 0,
              "pre_validation_rejects": 0, "reasons": {}, "by_family": {}}
    records = []
    t_start = time.time()
    jobs = [(fi, fam, di, d) for fi, fam in enumerate(fams) for di, d in enumerate(difficulties)]
    for fi, fam, di, difficulty in jobs:
        ff = funnel["by_family"].setdefault(fam, {
            "generated": 0, "passed_v1": 0, "passed_v2": 0, "passed_v3": 0, "passed_all": 0,
            "pre_validation_rejects": 0, "reasons": {}})
        seed = seed0 + fi * FAMILY_SEED_STRIDE + di * (FAMILY_SEED_STRIDE // 10)
        accepted = 0
        attempts = 0
        while accepted < n_per_family:
            attempts += 1
            if attempts > n_per_family * MAX_ATTEMPTS_PER_TASK:
                log(f"[build] {fam} d{difficulty}: gave up after {attempts - 1} attempts ({accepted} accepted)")
                break
            rec, img, _sig, _meta, checks, reason = build_one(fam, seed, difficulty, validate)
            seed += 1
            if rec is None:
                for d in (funnel, ff):
                    d["pre_validation_rejects"] += 1
                    d["reasons"][reason.split(":")[0]] = d["reasons"].get(reason.split(":")[0], 0) + 1
                continue
            for d in (funnel, ff):
                d["generated"] += 1
                by = {c.name: c.ok for c in checks}
                if by.get("v1_neurokit", True):
                    d["passed_v1"] += 1
                if by.get("v2_pixels", True):
                    d["passed_v2"] += 1
                if by.get("v3_ocr", True):
                    d["passed_v3"] += 1
                if reason is None:
                    d["passed_all"] += 1
                else:
                    d["reasons"][reason] = d["reasons"].get(reason, 0) + 1
            if reason is not None:
                continue
            render.save_png(img, out / rec["image"])
            records.append(rec)
            accepted += 1
        log(f"[build] {fam} d{difficulty}: {accepted} accepted from {attempts} attempts")

    with open(out / "tasks.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")
    with open(out / "funnel.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(funnel, f, indent=2, sort_keys=True)
        f.write("\n")
    config = {"n_per_family": n_per_family, "families": fams, "difficulties": list(difficulties),
              "seed0": seed0, "validate": validate, "generator_version": GENERATOR_VERSION}
    with open(out / "build_config.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(config, f, indent=2, sort_keys=True)
        f.write("\n")
    write_manifest(out)
    log(f"[build] {len(records)} tasks in {time.time() - t_start:.1f}s -> {out}")
    return funnel


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _pixel_sha256(path: Path) -> str:
    """Hash of decoded pixels (size + mode + raw bytes), independent of the PNG encoder.

    PNG bytes depend on the zlib build (zlib vs zlib-ng, CPU-specific match finding), so two
    machines can write different bytes for identical images. Pixels are what models see.
    """
    from PIL import Image
    with Image.open(path) as im:
        im.load()
        h = hashlib.sha256(f"{im.size[0]}x{im.size[1]}:{im.mode}:".encode())
        h.update(im.tobytes())
    return "px:" + h.hexdigest()


def write_manifest(out: Path) -> None:
    """One line per file: '<hash>  <relative path>'. PNGs are hashed by pixels, others by bytes."""
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "manifest.sha256")
    lines = [f"{_pixel_sha256(p) if p.suffix.lower() == '.png' else _sha256(p)}  "
             f"{p.relative_to(out).as_posix()}" for p in files]
    (out / "manifest.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")


def compare_manifests(a: Path, b: Path) -> list[str]:
    """Return human-readable differences between two manifest files (empty = identical)."""
    def load(p):
        d = {}
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                h, name = line.split("  ", 1)
                d[name] = h
        return d
    da, db = load(a), load(b)
    diffs = []
    for name in sorted(set(da) | set(db)):
        if da.get(name) != db.get(name):
            diffs.append(f"{name}: {da.get(name, 'missing')[:12]} != {db.get(name, 'missing')[:12]}")
    return diffs
