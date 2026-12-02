"""Write a realistic synthetic Calipers results set (for tests and report previews).

    python tests/fixtures/make_synthetic_results.py OUT_DIR [--seed 7] [--no-naive]

creates
    OUT_DIR/tasks/tasks.jsonl, OUT_DIR/tasks/images/<task_id>.png (tiny placeholders)
    OUT_DIR/results/responses.csv, funnel.json, responses_text_only.csv, human_baseline.csv

Nothing here is real model output. Per (task, model) the chance of a correct run is
sigmoid(model skill + family offset + task difficulty + noise), so the set contains a
realistic mix of reliably hard, reliably easy and unstable items. Wrong answers are
partly systematic (one repeated wrong value) and partly scattered; on F8 calibration
traps some models give the naive 25 mm/s answer. A few runs are errors, truncated or
unparsed, and some truncated rows carry correct=True to exercise the status rules.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

MODELS = {  # name: (logit skill, error rate, trap-prone)
    "gemini-3.8-flash": (1.1, 0.01, False),
    "gemini-3.5-flash-lite": (0.2, 0.02, True),
    "llama-4-scout-17b-16e-instruct": (-0.7, 0.02, True),
    "qwen3-vl:8b": (-0.3, 0.01, True),
    "nemotron-3.5-super-vl": (0.0, 0.07, False),
}
FAMILY_OFFSET = {"F1": 0.9, "F2": -0.3, "F3": 0.1, "F4": -1.0, "F5": 0.7, "F6": -0.6,
                 "F7": 0.4, "F8": -1.4}
QUESTIONS = {
    "F1": "What is the ventricular rate, in beats per minute?",
    "F2": "What is the PR interval, in milliseconds?",
    "F3": "What is the QRS duration, in milliseconds?",
    "F4": "Using Bazett's formula QTc = QT / sqrt(RR in seconds), what is the QTc, in milliseconds?",
    "F5": "A PR interval above 200 ms means first-degree AV block. Is first-degree AV block present? Answer yes or no.",
    "F6": "What is the ST deviation at J + 60 ms, in mm (positive = elevation)?",
    "F7": "How many premature ventricular beats are in this strip?",
}
TEXT_PRIOR = {"F1": 75.0, "F2": 160.0, "F3": 90.0, "F4": 420.0, "F5": "no", "F6": 0.0, "F7": 0}
COLUMNS = ["model", "task_id", "run_idx", "status", "parsed", "question_type", "response",
           "ref_answer", "correct", "finish_reason", "error"]


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _fmt(v) -> str:
    if isinstance(v, str):
        return v
    if float(v).is_integer():
        return str(int(v))
    return f"{v:.1f}"


def _make_task(rng, fam: str, i: int, base: str | None = None) -> dict:
    """One task record in the tasks.jsonl format (truth is plausible, not physiological)."""
    seed = int(rng.integers(1, 10**6))
    task_id = "t" + "".join(rng.choice(list("0123456789abcdef"), 8))
    qf = base or fam
    speed = 50.0 if fam == "F8" else 25.0
    gain = float(rng.choice([5.0, 10.0, 20.0])) if fam != "F8" else 10.0
    rate = float(np.round(rng.uniform(52, 128), 1))
    rr = 60.0 / rate
    pr = float(np.round(rng.uniform(120, 300)))
    qrs = float(np.round(rng.uniform(72, 150)))
    qt = float(np.round(rng.uniform(330, 440)))
    qtc = float(np.round(qt / math.sqrt(rr)))
    st = float(rng.choice([-3, -2, -1.5, -1, 0, 1, 1.5, 2, 3]))
    pvc = int(rng.integers(0, 4))
    labels: list[str] = []
    if qf == "F1":
        ans, unit, atype, tol = rate, "bpm", "number", max(7.0, 0.08 * rate)
    elif qf == "F2":
        ans, unit, atype, tol = pr, "ms", "number", 20.0
    elif qf == "F3":
        ans, unit, atype, tol = qrs, "ms", "number", 20.0
    elif qf == "F4":
        ans, unit, atype, tol = qtc, "ms", "number", 35.0
    elif qf == "F5":
        pr = float(rng.choice([float(np.round(rng.uniform(120, 160))), float(np.round(rng.uniform(240, 300)))]))
        ans, unit, atype, tol, labels = ("yes" if pr > 200 else "no"), "", "label", 0.0, ["yes", "no"]
    elif qf == "F6":
        ans, unit, atype, tol = st * gain / 10.0, "mm", "number", 0.5
    else:
        ans, unit, atype, tol = pvc, "beats", "integer", 0.0
    rec = {
        "task_id": task_id, "seed": seed, "family": fam, "difficulty": int(rng.integers(1, 4)),
        "image": f"images/{task_id}.png", "question": QUESTIONS[qf], "answer": ans,
        "answer_type": atype, "unit": unit, "tolerance_abs": round(float(tol), 3), "labels": labels,
        "speed_mm_s": speed, "gain_mm_mv": gain, "style": int(rng.integers(0, 3)),
        "params": {"seed": seed, "hr_bpm": rate, "pr_ms": pr, "qrs_ms": qrs, "qt_ms": qt,
                   "st_mv": st / 10.0, "pvc_beats": list(range(pvc)), "duration_s": 150.0 / speed},
        "truth": {"rate_bpm": rate, "rr_s": rr, "pr_ms": pr, "qrs_ms": qrs, "qt_ms": qt,
                  "qtc_ms": qtc, "st_mv": st / 10.0, "pvc_count": pvc, "n_beats": int(6 * rate / 60)},
        "checks": [{"name": "v1_neurokit", "ok": True}, {"name": "v2_pixels", "ok": True},
                   {"name": "v3_ocr", "ok": True}],
        "generator_version": "0.1.0",
    }
    if fam == "F8":
        s = speed / 25.0
        rec["base_family"] = base
        rec["naive_answer"] = {"F1": round(rate / s, 1), "F2": pr * s, "F4": round(qtc * math.sqrt(s))}[base]
    return rec


def _strip_png(path: Path, rng, rate: float) -> None:
    """A tiny 340x116 ECG-paper placeholder: pink grid and a spiky trace."""
    w, h = 340, 116
    img = Image.new("RGB", (w, h), (255, 246, 245))
    dr = ImageDraw.Draw(img)
    for x in range(0, w, 4):
        dr.line([(x, 16), (x, h)], fill=(244, 182, 176) if x % 20 else (224, 96, 90))
    for y in range(16, h, 4):
        dr.line([(0, y), (w, y)], fill=(244, 182, 176) if (y - 16) % 20 else (224, 96, 90))
    base = 80
    pts = [(0, base)]
    step = max(28, int(60 / rate * 50))
    x = 20
    while x < w - 10:
        pts += [(x, base), (x + 3, base - 6), (x + 6, base), (x + 12, base), (x + 14, base + 4),
                (x + 16, base - 44), (x + 18, base + 8), (x + 20, base), (x + 32, base - 9), (x + 40, base)]
        x += step + int(rng.integers(0, 3))
    pts.append((w, base))
    dr.line(pts, fill=(20, 20, 20), width=2)
    dr.text((6, 3), "Lead II", fill=(40, 40, 40))
    img.save(path, format="PNG", optimize=False)


def _in_tol(rng, ans: float, tol: float, atype: str) -> float:
    if atype == "integer" or tol == 0:
        return ans
    v = ans + rng.uniform(-0.7, 0.7) * tol
    return float(np.round(v * 2) / 2) if tol < 2 else float(np.round(v))


def _wrong(rng, ans, tol: float, atype: str):
    if atype == "label":
        return "no" if ans == "yes" else "yes"
    if atype == "integer":
        return int(max(0, ans + int(rng.choice([-2, -1, 1, 2]))) if ans > 1 else ans + int(rng.integers(1, 3)))
    span = max(tol, 1.0)
    v = ans + float(rng.choice([-1, 1])) * rng.uniform(1.4, 3.5) * span
    v = float(np.round(v * 2) / 2) if tol < 2 else float(np.round(v))
    if abs(v - ans) <= tol:
        v = ans + 2 * span
    return v


def _is_correct(parsed, ans, tol: float, atype: str) -> bool:
    if atype == "label":
        return str(parsed).strip().lower() == str(ans)
    return abs(float(parsed) - float(ans)) <= tol + 1e-9


def make_synthetic(out_root: str | Path, seed: int = 7, per_family: int = 6, n_runs: int = 10,
                   naive: bool = True, text_only: bool = True, human: bool = True) -> dict[str, Path]:
    rng = np.random.default_rng(seed)
    out_root = Path(out_root)
    tasks_dir, results_dir = out_root / "tasks", out_root / "results"
    (tasks_dir / "images").mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for fam in FAMILY_OFFSET:
        for i in range(per_family):
            base = ("F1", "F2", "F4")[i % 3] if fam == "F8" else None
            tasks.append(_make_task(rng, fam, i, base))
    for t in tasks:
        if not naive:
            t.pop("naive_answer", None)
        _strip_png(tasks_dir / t["image"], rng, t["truth"]["rate_bpm"])
    with open(tasks_dir / "tasks.jsonl", "w", encoding="utf-8") as fh:
        for t in tasks:
            fh.write(json.dumps(t, sort_keys=True) + "\n")

    difficulty = {t["task_id"]: float(rng.normal(0, 2.4)) for t in tasks}
    rows = []
    for model, (skill, err_rate, trap_prone) in MODELS.items():
        for t in tasks:
            ans, tol, atype, fam = t["answer"], float(t["tolerance_abs"]), t["answer_type"], t["family"]
            p = _sigmoid(skill + FAMILY_OFFSET[fam] + difficulty[t["task_id"]] + 0.8 * rng.normal())
            consistency = rng.uniform(0.2, 0.95)
            systematic = t.get("naive_answer") if (fam == "F8" and trap_prone and "naive_answer" in t) \
                else _wrong(rng, ans, tol, atype)
            for r in range(n_runs):
                u = rng.random()
                status = "ok"
                if u < err_rate:
                    status = "error"
                elif u < err_rate + 0.012:
                    status = "truncated"
                elif u < err_rate + 0.03:
                    status = "unparsed"
                ok_run = rng.random() < p
                if ok_run:
                    val = _in_tol(rng, ans, tol, atype)
                elif rng.random() < consistency:
                    val = systematic if systematic is not None else _wrong(rng, ans, tol, atype)
                else:
                    val = _wrong(rng, ans, tol, atype)
                parsed = _fmt(val)
                correct = _is_correct(val, ans, tol, atype)
                response = f"Measured on the grid; final estimate follows.\nANSWER: {parsed}"
                finish, error = "stop", ""
                if status == "error":
                    parsed, correct, response, finish, error = "", False, "", "error", "HTTP 429: rate limited"
                elif status == "truncated":
                    response, finish = response[:30], "length"
                    if rng.random() < 0.5:
                        parsed, correct = "", False
                elif status == "unparsed":
                    parsed, correct = "", False
                    response = "Roughly normal looking strip, hard to say exactly."
                rows.append([model, t["task_id"], r, status, parsed, fam, response, _fmt(ans),
                             str(bool(correct)), finish, error])
    with open(results_dir / "responses.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        w.writerows(rows)

    n_ship = len(tasks)
    by_family = {}
    for fam in FAMILY_OFFSET:
        gen = per_family + int(rng.integers(0, 3))
        by_family[fam] = {"generated": gen, "passed_v1": gen - int(rng.integers(0, 2)),
                          "passed_v2": gen - int(rng.integers(0, 2)), "passed_v3": gen,
                          "passed_all": per_family}
    generated = sum(v["generated"] for v in by_family.values())
    funnel = {
        "generated": generated,
        "passed_v1": sum(v["passed_v1"] for v in by_family.values()),
        "passed_v2": sum(v["passed_v2"] for v in by_family.values()),
        "passed_v3": sum(v["passed_v3"] for v in by_family.values()) - 1,
        "passed_all": n_ship,
        "reasons": {},
        "by_family": by_family,
    }
    rejected = generated - n_ship
    reasons = ["v1_disagree:t_end", "v2_corr_low", "v1_disagree:p_on", "v2_rr_px", "v3_ocr_mismatch"]
    split = [math.ceil(rejected * f) for f in (0.35, 0.25, 0.15, 0.15, 0.1)]
    left = rejected
    for name, c in zip(reasons, split):
        c = min(c, left)
        if c > 0:
            funnel["reasons"][name] = c
        left -= c
    (results_dir / "funnel.json").write_text(json.dumps(funnel, indent=2) + "\n", encoding="utf-8")

    paths = {"results_dir": results_dir, "tasks_dir": tasks_dir}
    if text_only:
        trows = []
        for model in list(MODELS)[:3]:
            for t in tasks:
                ans, tol, atype, fam = t["answer"], float(t["tolerance_abs"]), t["answer_type"], t["family"]
                qf = t.get("base_family") or fam
                for r in range(3):
                    prior = TEXT_PRIOR[qf]
                    if isinstance(prior, str):
                        val = prior if rng.random() < 0.7 else ("yes" if prior == "no" else "no")
                    elif atype == "integer":
                        val = int(rng.choice([0, 0, 1]))
                    else:
                        val = float(np.round(prior * rng.uniform(0.9, 1.1)))
                        if qf == "F6":
                            val = float(rng.choice([0.0, 0.0, 1.0, -1.0]))
                    trows.append([model, t["task_id"], r, "ok", _fmt(val), fam,
                                  f"Without the image I would guess.\nANSWER: {_fmt(val)}", _fmt(ans),
                                  str(_is_correct(val, ans, tol, atype)), "stop", ""])
        p = results_dir / "responses_text_only.csv"
        with open(p, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(COLUMNS)
            w.writerows(trows)
        paths["text_only_csv"] = p
    if human:
        hrows = []
        for t in tasks:
            if rng.random() < 0.5:  # humans rated about half of the tasks
                continue
            ans, tol, atype, fam = t["answer"], float(t["tolerance_abs"]), t["answer_type"], t["family"]
            for rater in ("rater_a", "rater_b"):
                good = rng.random() < {"F4": 0.72, "F6": 0.8, "F8": 0.82}.get(fam, 0.9)
                val = _in_tol(rng, ans, tol, atype) if good else _wrong(rng, ans, tol, atype)
                hrows.append([t["task_id"], rater, _fmt(val), str(_is_correct(val, ans, tol, atype))])
        p = results_dir / "human_baseline.csv"
        with open(p, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["task_id", "rater", "parsed", "correct"])
            w.writerows(hrows)
        paths["human_csv"] = p
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out_dir")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-naive", action="store_true", help="omit naive_answer from F8 tasks")
    a = ap.parse_args()
    for k, v in make_synthetic(a.out_dir, seed=a.seed, naive=not a.no_naive).items():
        print(f"{k}: {v}")
