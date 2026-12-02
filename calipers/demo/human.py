"""Human rating page (pilot / human baseline) and its grader.

    build_human_page(tasks_dir, out_html, n=20, seed=0)  -> self-contained HTML, no answers inside
    grade_human(csv_in, tasks_dir, csv_out)              -> adds parsed, correct columns

The page shows n tasks one at a time (strip + question + the demo's caliper tool), records
rater, answer and seconds per task, and exports task_id,rater,answer,seconds as CSV (Blob).
Fairness: only the image, question, unit, allowed labels and pixel geometry are embedded.
Speed and gain are NOT embedded (that would give away F8 calibration traps); the rater sets
them from the printed strip, exactly the information a model gets.
"""
from __future__ import annotations

import base64
import csv
import hashlib
import json
import re
from pathlib import Path


def _font_css() -> str:
    from calipers.report.build import font_css
    return str(font_css()) + "\n"


HERE = Path(__file__).resolve().parent
_SAFE_RENDER = ("width_px", "height_px", "px_per_mm", "x0_px", "grid_x0_px", "grid_y0_px")


def _load_tasks(tasks_dir) -> tuple[Path, list[dict]]:
    p = Path(tasks_dir)
    jl = p if p.suffix == ".jsonl" else p / "tasks.jsonl"
    recs = [json.loads(l) for l in jl.read_text(encoding="utf-8").splitlines() if l.strip()]
    return jl.parent, recs


def build_human_page(tasks_dir, out_html, n: int = 20, seed: int = 0) -> str:
    import numpy as np
    from jinja2 import Environment, FileSystemLoader, select_autoescape

    base, recs = _load_tasks(tasks_dir)
    order = np.random.default_rng(seed).permutation(len(recs))[: min(n, len(recs))]
    tasks = []
    for i in order:
        r = recs[int(i)]
        render = r.get("render") or {}
        cal = {k: render[k] for k in _SAFE_RENDER if k in render}
        cal.setdefault("px_per_mm", 9.0)
        img_path = base / r["image"]
        if "width_px" not in cal:
            from PIL import Image
            with Image.open(img_path) as im:
                cal["width_px"], cal["height_px"] = im.size
        tasks.append({   # whitelist only: never answer, truth, params, tolerance, checks
            "task_id": str(r["task_id"]), "question": r.get("question", ""), "unit": r.get("unit", ""),
            "labels": [str(x) for x in r.get("labels") or []] if r.get("answer_type") == "label" else [],
            "cal": cal,
            "image": "data:image/png;base64," + base64.b64encode(img_path.read_bytes()).decode("ascii"),
        })
    js = json.dumps(tasks, ensure_ascii=False).replace("</", "<\\/")
    key = hashlib.sha256("|".join(t["task_id"] for t in tasks).encode()).hexdigest()[:12]
    env = Environment(loader=FileSystemLoader(str(HERE)), autoescape=select_autoescape(["html"]))
    html = env.get_template("human.html").render(
        n=len(tasks), tasks_json=js, page_key=key,
        base_css=_font_css() + (HERE / "base.css").read_text(encoding="utf-8"),
        caliper_js=(HERE / "caliper.js").read_text(encoding="utf-8"))
    out = Path(out_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return str(out)


def _parse_human(answer: str, rec: dict):
    s = (answer or "").strip()
    if not s:
        return None
    if rec.get("answer_type") == "label":
        v = s.lower().strip(" .")
        v = {"y": "yes", "n": "no"}.get(v, v)
        labels = [str(x).lower() for x in rec.get("labels") or []]
        return v if not labels or v in labels else None
    m = re.search(r"[-+−]?\d+(?:[.,]\d+)?", s)
    if not m:
        return None
    f = float(m.group(0).replace("−", "-").replace(",", "."))
    return int(round(f)) if rec.get("answer_type") == "integer" else f


def grade_human(csv_in, tasks_dir, csv_out) -> str:
    """Write csv_out = csv_in + parsed, correct (families.is_correct, else tolerance/label match)."""
    from calipers.demo.build import is_correct_rec
    _, recs = _load_tasks(tasks_dir)
    by_id = {str(r["task_id"]): r for r in recs}
    with open(csv_in, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = list(reader.fieldnames or ["task_id", "rater", "answer", "seconds"])
    for c in ("parsed", "correct"):
        if c not in fields:
            fields.append(c)
    for row in rows:
        rec = by_id.get(str(row.get("task_id", "")).strip())
        if rec is None:
            row["parsed"], row["correct"] = "", ""
            continue
        p = _parse_human(row.get("answer", ""), rec)
        row["parsed"] = "" if p is None else p
        row["correct"] = bool(is_correct_rec(rec, p)) if p is not None else False
    Path(csv_out).parent.mkdir(parents=True, exist_ok=True)
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return str(csv_out)
