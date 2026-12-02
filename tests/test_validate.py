"""Offline tests for calipers/validate using the STUB generator/renderer in tests/fixtures.

Positive cases: a correct task passes V1, V2 and V3. Negative cases: a corrupted answer fails
V1 and V2; a header with the wrong speed fails V3; a clipped or partly missing trace fails V2.
"""
from __future__ import annotations

import importlib.util
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calipers.types import Question  # noqa: E402
from calipers.validate.nk_check import nk_check, tile3  # noqa: E402
from calipers.validate.ocr_check import ocr_check, parse_header  # noqa: E402
from calipers.validate.pixel_check import pixel_check  # noqa: E402
from calipers.validate.run import funnel, resolve_measure, validate_task  # noqa: E402

_spec = importlib.util.spec_from_file_location("stub_core", Path(__file__).parent / "fixtures" / "stub_core.py")
stub = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stub)


def make(speed=25, gain=10, style=0, **kw):
    kw.setdefault("noise_mv", 0.01)
    kw.setdefault("wander_mv", 0.02)
    sig = stub.stub_generate(stub.stub_params(speed_mm_s=speed, **kw))
    truth = stub.stub_truth(sig)
    img, meta = stub.stub_render(sig, speed, gain, style)
    return sig, truth, img, meta


def q(family, answer, unit, tol, answer_type="number", labels=(), text="?"):
    return Question(family, text, answer, answer_type, unit, tol, labels)


def by_name(checks):
    return {c.name: c for c in checks}


# ------------------------------------------------------------------------------ helpers
def test_resolve_measure():
    assert resolve_measure(q("F1", 75, "bpm", 7)) == "rate"
    assert resolve_measure(q("F4", 420, "ms", 35)) == "qtc"
    assert resolve_measure(q("F6", 1.5, "mm", 0.5)) == "st"
    assert resolve_measure(q("F8", 160, "ms", 20, text="What is the PR interval?")) == "pr"
    assert resolve_measure(q("F8", 1.2, "mV", 0.1, text="R wave amplitude?")) == "r_amp"
    assert resolve_measure(q("F8", 80, "bpm", 7)) == "rate"
    assert resolve_measure(q("F8", 80, "bpm", 7), measure="F2") == "pr"
    assert resolve_measure(q("F8", 90, "ms", 20), measure="qrs") == "qrs"


def test_parse_header_tolerant():
    assert parse_header("Lead II   25 mm/s   10 mm/mV") == (25.0, 10.0)
    assert parse_header("Lead Il 5O mm /s 2O mm/ mV") == (50.0, 20.0)
    assert parse_header("Lead II 25 mmis 5 mm/mvV") == (25.0, 5.0)
    assert parse_header("Lead II") == (None, None)


def test_tile3_is_continuous():
    sig, *_ = make(wander_mv=0.05, noise_mv=0.0)
    n = len(sig.mv)
    xt = tile3(sig.mv, 1000)
    assert np.allclose(xt[n:2 * n], sig.mv)
    assert np.max(np.abs(np.diff(xt))) < 0.2  # no step at the junctions


# ------------------------------------------------------------------------------ positive
POSITIVE = [
    # (strip kwargs, family, measure, answer-from-truth, unit, tol)
    (dict(seed=11, hr_bpm=72), "F2", None, lambda t, g: t.pr_ms, "ms", 20.0),
    (dict(seed=12, hr_bpm=64, qrs_ms=110), "F3", None, lambda t, g: t.qrs_ms, "ms", 20.0),
    (dict(seed=13, hr_bpm=70, qt_ms=400), "F4", None, lambda t, g: t.qtc_ms, "ms", 35.0),
    (dict(seed=14, hr_bpm=88), "F1", None, lambda t, g: t.rate_bpm, "bpm", 7.0),
    (dict(seed=15, hr_bpm=70, st_mv=0.15), "F6", None, lambda t, g: t.st_mv * g, "mm", 0.5),
    (dict(seed=16, hr_bpm=66, pvc_beats=(2, 5)), "F7", None, lambda t, g: t.pvc_count, "beats", 0.0),
]


@pytest.mark.parametrize("kw,fam,measure,ans,unit,tol", POSITIVE)
def test_correct_task_passes_all_checks(kw, fam, measure, ans, unit, tol):
    sig, truth, img, meta = make(**kw)
    a = ans(truth, meta.gain_mm_mv)
    atype = "integer" if fam == "F7" else "number"
    checks = by_name(validate_task(sig, truth, q(fam, a, unit, tol, atype), img, meta, measure=measure))
    for name in ("v1_neurokit", "v2_pixels", "v3_ocr"):
        assert checks[name].ok, (name, checks[name].reason, checks[name].details)
    assert checks["v1_neurokit"].details["method"] in ("dwt", "cwt", "peak")


def test_pr_rule_label():
    sig, truth, img, meta = make(seed=21, hr_bpm=60, pr_ms=260, p_dur_ms=100)
    yes = q("F5", "yes", "", 0.0, "label", ("yes", "no"))
    no = q("F5", "no", "", 0.0, "label", ("yes", "no"))
    assert all(c.ok for c in validate_task(sig, truth, yes, img, meta))
    c = by_name(validate_task(sig, truth, no, img, meta))
    assert not c["v1_neurokit"].ok and not c["v2_pixels"].ok


@pytest.mark.parametrize("gain,measure,ans,unit,tol", [
    (20, "rate", lambda t: t.rate_bpm, "bpm", 7.0),
    (5, "pr", lambda t: t.pr_ms, "ms", 20.0),
    (20, "r_amp", lambda t: 1.2, "mV", 0.1),
])
def test_calibration_trap_50mm_s_short_strip(gain, measure, ans, unit, tol):
    """F8: 3 s strip at 50 mm/s (only ~3 beats) with a non-standard gain."""
    sig, truth, img, meta = make(speed=50, gain=gain, style=2, seed=31, hr_bpm=75, r_amp_mv=1.2)
    checks = by_name(validate_task(sig, truth, q("F8", ans(truth), unit, tol), img, meta, measure=measure))
    for name in ("v1_neurokit", "v2_pixels", "v3_ocr"):
        assert checks[name].ok, (name, checks[name].reason, checks[name].details)


# ------------------------------------------------------------------------------ negative
def test_corrupted_answer_fails_v1_and_v2():
    sig, truth, img, meta = make(seed=41, hr_bpm=70)
    bad = q("F2", truth.pr_ms + 60.0, "ms", 20.0)
    c = by_name(validate_task(sig, truth, bad, img, meta))
    assert not c["v1_neurokit"].ok and c["v1_neurokit"].reason == "disagree:pr"
    assert not c["v2_pixels"].ok and c["v2_pixels"].reason == "disagree:pr"
    assert c["v3_ocr"].ok


def test_corrupted_pvc_count_fails_v1_and_v2():
    sig, truth, img, meta = make(seed=42, hr_bpm=66, pvc_beats=(3,))
    bad = q("F7", truth.pvc_count + 1, "beats", 0.0, "integer")
    assert not nk_check(sig, truth, bad).ok
    assert not pixel_check(img, meta, sig, truth, bad).ok


def test_corrupted_qtc_and_st_fail():
    sig, truth, img, meta = make(seed=43, hr_bpm=100, qt_ms=330, pr_ms=150, st_mv=0.2)
    c = by_name(validate_task(sig, truth, q("F4", truth.qt_ms, "ms", 35.0), img, meta))  # uncorrected QT
    assert truth.qtc_ms - truth.qt_ms > 70   # F4 fairness rule: 2 x tolerance
    assert not c["v1_neurokit"].ok and not c["v2_pixels"].ok
    c = by_name(validate_task(sig, truth, q("F6", -2.0, "mm", 0.5), img, meta))  # wrong sign
    assert not c["v1_neurokit"].ok and not c["v2_pixels"].ok


def test_wrong_speed_in_header_fails_v3():
    sig = stub.stub_generate(stub.stub_params(seed=51))
    img, meta = stub.stub_render(sig, 25, 10, 0, header_text="Lead II   50 mm/s   10 mm/mV")
    r = ocr_check(img, meta)
    assert not r.ok and r.reason == "ocr_mismatch"
    assert r.details["speed"] == 50.0


def test_blank_header_is_unreadable():
    sig = stub.stub_generate(stub.stub_params(seed=52))
    img, meta = stub.stub_render(sig, 25, 10, 0, header_text="Lead II")
    r = ocr_check(img, meta)
    assert not r.ok and r.reason == "ocr_unreadable"


def test_clipped_trace_fails_v2():
    sig = stub.stub_generate(stub.stub_params(seed=61, r_amp_mv=1.6, noise_mv=0.005))
    truth = stub.stub_truth(sig)
    # baseline only 10 mm below the grid top at 20 mm/mV: R peaks (32 mm) run off the paper
    img, meta = stub.stub_render(sig, 25, 20, 0, y0_px=72 + 90)
    r = pixel_check(img, meta, sig, truth, q("F1", truth.rate_bpm, "bpm", 7.0))
    assert not r.ok and r.reason == "trace_missing_or_clipped"


def test_missing_trace_segment_fails_v2():
    sig, truth, img, meta = make(seed=62)
    a = np.asarray(img).copy()
    x0 = int(meta.t_to_x(2.0))
    a[80:, x0:x0 + 40] = 255        # erase 40 columns (~180 ms) of trace and grid
    from PIL import Image
    r = pixel_check(Image.fromarray(a), meta, sig, truth, q("F2", truth.pr_ms, "ms", 20.0))
    assert not r.ok and r.reason == "trace_missing_or_clipped"
    assert r.details["a_reconstruction"]["missing_cols"] >= 30


def test_wrong_gain_in_meta_fails_v2():
    sig, truth, img, meta = make(seed=63)
    bad_meta = replace(meta, gain_mm_mv=20.0)
    r = pixel_check(img, bad_meta, sig, truth, q("F2", truth.pr_ms, "ms", 20.0))
    assert not r.ok


def test_nk_failure_is_reported_not_raised():
    sig, truth, *_ = make(seed=71, noise_mv=0.0, wander_mv=0.0)
    flat = replace(sig, mv=np.zeros_like(sig.mv))
    r = nk_check(flat, truth, q("F2", truth.pr_ms, "ms", 20.0))
    assert not r.ok and r.reason == "nk_failed"


def test_validate_task_never_raises():
    sig, truth, img, meta = make(seed=72)
    out = validate_task(sig, truth, q("F2", truth.pr_ms, "ms", 20.0), None, meta)  # no image
    assert [c.name for c in out] == ["v1_neurokit", "v2_pixels", "v3_ocr"]
    assert out[0].ok and not out[1].ok and out[1].reason.startswith("error:")


# ------------------------------------------------------------------------------ funnel + speed
def test_funnel_counts():
    def rec(fam, v1, v2, v3, r1="disagree:pr"):
        return {"family": fam, "checks": [{"name": "v1_neurokit", "ok": v1, "reason": "" if v1 else r1},
                                          {"name": "v2_pixels", "ok": v2, "reason": "" if v2 else "disagree:pr"},
                                          {"name": "v3_ocr", "ok": v3, "reason": "" if v3 else "ocr_mismatch"}]}
    recs = [rec("F1", True, True, True), rec("F2", False, True, True), rec("F2", True, False, False),
            rec("F2", False, False, True, "nk_failed"), {"family": "F4", "reject_reason": "fairness_reject"}]
    f = funnel(recs)
    assert f["generated"] == 4 and f["passed_all"] == 1
    assert f["passed"] == {"v1_neurokit": 2, "v2_pixels": 2, "v3_ocr": 3}
    assert f["sequential"] == {"generated": 4, "after_v1": 2, "after_v1_v2": 1, "after_v1_v2_v3": 1}
    assert f["reasons"]["v1_neurokit:disagree:pr"] == 1 and f["reasons"]["v1_neurokit:nk_failed"] == 1
    assert f["first_failure"]["v2_pixels:disagree:pr"] == 1
    assert f["pre_validation"] == {"fairness_reject": 1}
    assert f["by_family"]["F2"] == {"generated": 3, "passed_all": 0, "pass_rate": 0.0}


def test_runtime_under_two_seconds_per_strip():
    sig, truth, img, meta = make(seed=81, hr_bpm=110, qt_ms=330)
    validate_task(sig, truth, q("F4", truth.qtc_ms, "ms", 35.0), img, meta)  # warm-up (imports)
    t = time.perf_counter()
    for fam, ans, unit, tol in (("F4", truth.qtc_ms, "ms", 35.0), ("F2", truth.pr_ms, "ms", 20.0)):
        validate_task(sig, truth, q(fam, ans, unit, tol), img, meta)
    assert (time.perf_counter() - t) / 2 < 2.0
