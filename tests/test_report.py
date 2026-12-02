"""End-to-end report test on the synthetic fixture."""
import importlib.util
import re
from pathlib import Path

import pytest

from calipers.certify import audit, stats
from calipers.report.build import build_report, pct

_spec = importlib.util.spec_from_file_location(
    "make_synthetic_results", Path(__file__).parent / "fixtures" / "make_synthetic_results.py")
fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fixture)

EXTERNAL = re.compile(r'https?://|(?:src|href)\s*=\s*["\']//|url\(\s*["\']?//', re.I)


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    return fixture.make_synthetic(tmp_path_factory.mktemp("synth"), seed=7)


def test_full_report(synth, tmp_path):
    out = build_report(synth["results_dir"], synth["tasks_dir"], tmp_path / "report" / "index.html",
                       synth["text_only_csv"], synth["human_csv"])
    html = out.read_text(encoding="utf-8")
    a = audit.run_audit(synth["results_dir"], synth["tasks_dir"] / "tasks.jsonl")
    assert (synth["results_dir"] / "certificate.csv").exists() and (synth["results_dir"] / "audit.json").exists()
    for s in ("Verification funnel", "Reliability certificate", "3-run flip audit", "Calibration trap",
              "Does the image matter?", "Human baseline", "Examples", "HARD", "UNSTABLE", "EASY",
              "of items a 3-run eval would label differently", pct(a["overall"]["flip_share"]),
              "naive answer"):
        assert s in html, s
    for m in fixture.MODELS:
        assert m in html
    assert not EXTERNAL.search(html)
    assert "<script src" not in html and "<link" not in html
    srcs = re.findall(r'<img src="([^"]+)"', html)
    assert srcs and all((out.parent / s).exists() for s in srcs)


def test_embedded_images(synth, tmp_path):
    out = build_report(synth["results_dir"], synth["tasks_dir"], tmp_path / "r.html", embed_images=True)
    html = out.read_text(encoding="utf-8")
    srcs = re.findall(r'<img src="([^"]+)"', html)
    assert srcs and all(s.startswith("data:image/png;base64,") for s in srcs)
    assert not EXTERNAL.search(html)


def test_optional_inputs_absent(tmp_path):
    p = fixture.make_synthetic(tmp_path / "s", seed=3, per_family=3, naive=False, text_only=False, human=False)
    (p["results_dir"] / "funnel.json").unlink()
    html = build_report(p["results_dir"], p["tasks_dir"], tmp_path / "o.html").read_text(encoding="utf-8")
    assert "carries no naive_answer" in html
    assert "No text-only baseline was supplied" in html
    assert "No human baseline was supplied" in html
    assert "funnel.json not found" in html
    assert not EXTERNAL.search(html)


def test_certificate_csv_columns(synth):
    cert = stats.certify_results(synth["results_dir"], synth["tasks_dir"] / "tasks.jsonl")
    assert list(cert.columns) == stats.CERT_COLUMNS
    assert set(cert["label"]) <= {"HARD", "UNSTABLE", "EASY", "NO_DATA"}
    assert len(cert) == cert["task_id"].nunique() * cert["model"].nunique()


def test_single_run_pilot_omits_certificate(tmp_path):
    import json
    import pandas as pd
    from calipers.report.build import build_report
    (tmp_path / "r").mkdir(); (tmp_path / "t").mkdir()
    rows = [{"model": m, "task_id": f"F2-{i}", "run_idx": 0, "status": "ok", "parsed": 160,
             "question_type": "F2", "response": "ANSWER: 160", "ref_answer": 160, "correct": i % 2 == 0,
             "finish_reason": "stop", "error": ""} for m in ("a", "b") for i in range(4)]
    pd.DataFrame(rows).to_csv(tmp_path / "r" / "responses.csv", index=False)
    with open(tmp_path / "t" / "tasks.jsonl", "w") as fh:
        for i in range(4):
            fh.write(json.dumps({"task_id": f"F2-{i}", "family": "F2", "answer": 160, "answer_type": "number",
                                 "unit": "ms", "tolerance_abs": 20, "question": "q", "image": "x.png"}) + "\n")
    (tmp_path / "t" / "funnel.json").write_text(json.dumps({"generated": 5, "passed_all": 4}))
    html = build_report(tmp_path / "r", tmp_path / "t", tmp_path / "out.html").read_text()
    assert "Pilot run" in html and 'id="certificate"' not in html and 'id="flip-audit"' not in html
    assert "Passed all three checks" in html        # funnel found in the tasks folder
