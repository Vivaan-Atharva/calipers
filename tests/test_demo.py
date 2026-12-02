"""Offline tests for calipers/demo: self-contained demo page and answer-free human page."""
from __future__ import annotations

import csv
import io
import json
import re

from PIL import Image, ImageDraw

from calipers.demo.build import build_demo
from calipers.demo.human import build_human_page, grade_human

W, H, PPM = 1530, 522, 9.0
QUESTION = "What is the ventricular rate, in beats per minute?"
RENDER = {"width_px": W, "height_px": H, "px_per_mm": PPM, "speed_mm_s": 25.0, "gain_mm_mv": 10.0,
          "x0_px": 135.0, "y0_px": 330.0, "trace_t0_s": 0.0, "trace_t1_s": 6.0,
          "cal_pulse_bbox_px": [27, 240, 72, 330], "header_text": "Lead II   25 mm/s   10 mm/mV",
          "header_bbox_px": [18, 18, 400, 46], "style": 0}


def fake_strip_png() -> bytes:
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    for i, x in enumerate(range(0, W, 9)):
        d.line([(x, 72), (x, H)], fill=(224, 96, 90) if i % 5 == 0 else (244, 182, 176))
    for i, y in enumerate(range(72, H, 9)):
        d.line([(0, y), (W, y)], fill=(224, 96, 90) if i % 5 == 0 else (244, 182, 176))
    pts = [(135 + 9 * k, 330 - (90 if k % 20 == 10 else 0)) for k in range(150)]
    d.line(pts, fill=(0, 0, 0), width=2)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def payload(**over):
    p = {
        "task": {"task_id": "F1-d1-0004417", "seed": 4417, "family": "F1", "difficulty": 1,
                 "question": QUESTION, "answer": 73.4, "answer_type": "number", "unit": "bpm",
                 "tolerance_abs": 7.0, "labels": [], "render": RENDER, "generator_version": "0.1.0"},
        "image_png": fake_strip_png(),
        "checks": [
            {"name": "v1_neurokit", "ok": True, "reason": "", "details": {"generator": 73.4, "neurokit": 73.1}},
            {"name": "v2_pixels", "ok": True, "reason": "", "details": {"measured": 73.6, "rms_mv": 0.011}},
            {"name": "v3_ocr", "ok": False, "reason": "gain_mismatch", "details": {"text": "Lead II 25 mm/s 10 mm/mV"}},
        ],
        "live": {"model": "gemini-3.5-flash-lite", "source": "cached",
                 "text": "See https://example.com\nANSWER: 72", "latency_s": 2.5},
        "timings": [{"stage": "Generate signal", "seconds": 0.02}],
    }
    p.update(over)
    return p


def test_demo_page_is_self_contained(tmp_path):
    out = build_demo(4417, out_dir=str(tmp_path / "demo"), payload=payload())
    html = open(out, encoding="utf-8").read()
    assert out.endswith("index.html")
    assert not re.search(r"https?://", html), "page must not contain http(s) URLs"
    assert not re.search(r"""(src|href)\s*=\s*["'](?!data:|#)""", html), "only data: or #fragment references"
    assert "@import" not in html and "url(http" not in html
    assert "data:image/png;base64," in html
    assert QUESTION in html
    for name in ("V1", "V2", "V3", "NeuroKit2", "gain_mismatch", "FAIL", "PASS"):
        assert name in html
    assert 'id="caliper-js"' in html and "function Caliper(" in html
    assert "Calibration read from strip:" in html and "25 mm/s" in html and "10 mm/mV" in html
    assert "ANSWER: 72" in html and "SAMPLE DATA" in html   # no results given -> labelled sample
    data = json.loads(re.search(r'<script type="application/json" id="payload">(.*?)</script>', html, re.S).group(1))
    assert data["cal"]["px_per_mm"] == PPM and data["cal"]["speed_mm_s"] == 25.0
    assert data["certificate"]["is_sample"] is True and data["audit"]["per_model"]


def test_demo_reads_results_dir(tmp_path):
    rdir = tmp_path / "results" / "set"
    rdir.mkdir(parents=True)
    with open(rdir / "responses.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "task_id", "run_idx", "status", "parsed", "question_type", "response",
                    "ref_answer", "correct", "finish_reason", "error"])
        for m, k in (("m1", 9), ("m2", 1)):
            for i in range(10):
                w.writerow([m, "T1", i, "ok", 74 if i < k else 150, "F1", "", 73.4, i < k, "stop", ""])
    out = build_demo(1, out_dir=str(tmp_path / "d"), payload=payload(), results_dir=str(rdir))
    html = open(out, encoding="utf-8").read()
    data = json.loads(re.search(r'id="payload">(.*?)</script>', html, re.S).group(1))
    cert = data["certificate"]
    assert cert["is_sample"] is False and cert["task_id"] == "T1"
    labels = {m["model"]: m["label"] for m in cert["models"]}
    assert labels == {"m1": "EASY", "m2": "HARD"}
    assert len(cert["models"][0]["runs"]) == 10
    assert {r["model"] for r in data["audit"]["per_model"]} == {"m1", "m2"}


def _tasks_dir(tmp_path):
    d = tmp_path / "tasks"
    (d / "images").mkdir(parents=True)
    png = fake_strip_png()
    recs = []
    for i, (ans, atype, labels) in enumerate([(73.4, "number", []), (187.25, "number", []), ("yes", "label", ["yes", "no"])]):
        tid = f"T{i}"
        (d / "images" / f"{tid}.png").write_bytes(png)
        recs.append({"task_id": tid, "family": "F5" if atype == "label" else "F1", "image": f"images/{tid}.png",
                     "question": f"Question {i}?", "answer": ans, "answer_type": atype,
                     "unit": "" if atype == "label" else "bpm", "tolerance_abs": 7.0 if atype != "label" else 0.0,
                     "labels": labels, "truth": {"rate_bpm": 73.4, "pr_ms": 187.25}, "render": RENDER})
    (d / "tasks.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    return d


def test_human_page_has_no_answers(tmp_path):
    d = _tasks_dir(tmp_path)
    out = build_human_page(d, tmp_path / "human.html", n=3, seed=0)
    html = open(out, encoding="utf-8").read()
    assert not re.search(r"https?://", html)
    assert "73.4" not in html and "187.25" not in html
    tasks = json.loads(re.search(r'id="tasks">(.*?)</script>', html, re.S).group(1))
    assert len(tasks) == 3
    for t in tasks:
        assert set(t) == {"task_id", "question", "unit", "labels", "cal", "image"}
        assert "speed_mm_s" not in t["cal"] and "gain_mm_mv" not in t["cal"]
    assert "function Caliper(" in html and "task_id,rater,answer,seconds" in html


def test_grade_human(tmp_path):
    d = _tasks_dir(tmp_path)
    cin, cout = tmp_path / "h.csv", tmp_path / "g.csv"
    cin.write_text("task_id,rater,answer,seconds\nT0,ab,75 bpm,12.1\nT1,ab,150,9.0\nT2,ab,Yes,4.2\nT0,cd,,3.0\n")
    grade_human(cin, d, cout)
    rows = list(csv.DictReader(open(cout)))
    assert [r["correct"] for r in rows] == ["True", "False", "True", "False"]
    assert rows[0]["parsed"] == "75.0" and rows[2]["parsed"] == "yes" and rows[3]["parsed"] == ""
