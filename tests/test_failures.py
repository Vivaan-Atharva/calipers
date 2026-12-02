"""Failure categories: each mistake, recomputed, lands in its own category."""
import pytest

from calipers.certify.failures import classify


def task(**kw):
    base = {"family": "F2", "sub": "", "answer": 160.0, "answer_type": "number", "unit": "ms",
            "tolerance_abs": 20.0, "speed_mm_s": 25, "truth": {"n_beats": 7, "qt_ms": 400.0, "rr_s": 0.6}}
    base.update(kw)
    return base


def run(parsed, correct=False, status="ok", response="ANSWER: x"):
    return {"parsed": parsed, "correct": correct, "status": status, "response": response}


def test_correct_and_ungraded_runs_have_no_category():
    assert classify(run(160, correct=True), task()) is None
    assert classify(run("", status="error"), task()) is None
    assert classify(run("", status="truncated"), task()) is None
    assert classify(run("", status="unparsed"), task()) == "unparsed"


def test_calibration_trap():
    t = task(family="F8", sub="speed_rate", answer=72.0, unit="bpm", tolerance_abs=7.0, naive_answer=36.0)
    assert classify(run(36.5), t) == "calibration_trap"


def test_qtc_mistakes():
    t = task(family="F4", answer=516.4, tolerance_abs=35.0)          # 400 / sqrt(0.6)
    assert classify(run(402), t) == "raw_qt"
    assert classify(run(666), t) == "bazett_misapplied"              # 400 / 0.6
    assert classify(run(310), t) == "bazett_misapplied"              # 400 * sqrt(0.6)


def test_st_sign_and_missed_shift():
    t = task(family="F6", answer=-2.0, unit="mm", tolerance_abs=0.5)
    assert classify(run(2.0), t) == "sign_flip"
    assert classify(run(0.0), t) == "missed_st_shift"
    assert classify(run(-1.2), t) == "near_miss"


def test_rate_methods():
    t = task(family="F1", answer=88.0, unit="bpm", tolerance_abs=7.04, truth={"n_beats": 6})
    assert classify(run(75.0), t) == "box_rule_rate"                 # 300 / 4 big boxes
    assert classify(run(60.0), t) == "six_second_count"              # 6 beats x 10


def test_pvc_counts():
    t = task(family="F7", answer=2, answer_type="integer", unit="beats", tolerance_abs=0.0,
             truth={"n_beats": 8})
    assert classify(run(8), t) == "counted_all_beats"
    assert classify(run(1), t) == "missed_pvc"
    assert classify(run(3), t) == "extra_pvc"


def test_rule_question_uses_stated_measurement():
    t = task(family="F5", answer="yes", answer_type="label", unit="", tolerance_abs=0.0)
    assert classify(run("no", response="The PR interval is about 180 ms. ANSWER: no"), t) == "pr_misread"
    assert classify(run("no", response="PR interval = 260 ms, so ... ANSWER: no"), t) == "rule_misapplied"
    assert classify(run("no", response="ANSWER: no"), t) == "label_unexplained"


@pytest.mark.parametrize("parsed,cat", [(330, "factor_of_2"), (800, "box_size_slip"), (230, "gross_error")])
def test_scale_slips_only_when_clearly_separable(parsed, cat):
    assert classify(run(parsed), task()) == cat


def test_small_tolerances_are_not_inflated():
    # Pilot bug (28 Nov): a 0.5 floor on the tolerance labelled 0.3 mV a calibration trap
    # when the answer was 0.23 mV and the naive reading 0.46 mV.
    t = task(family="F8", sub="gain_st", answer=0.23, unit="mV", tolerance_abs=0.05, naive_answer=0.46)
    assert classify(run(0.3), t) == "near_miss"
    assert classify(run(0.46), t) == "calibration_trap"


def test_stock_answer_detected_before_factor_of_2():
    """Pilot finding (29 Nov): a model answered 80 ms for QRS widths from 71 to 162 ms."""
    import pandas as pd
    from calipers.certify.failures import classify_runs, answer_tracking
    tasks, rows = {}, []
    for i, a in enumerate([72.0, 74.0, 120.0, 122.0, 160.0, 162.0]):
        tid = f"F3-{i}"
        tasks[tid] = {"task_id": tid, "family": "F3", "sub": "", "answer": a, "answer_type": "number",
                      "unit": "ms", "tolerance_abs": 20.0, "truth": {}}
        for r in range(5):
            rows.append({"model": "m", "task_id": tid, "run_idx": r, "status": "ok", "parsed": 80,
                         "correct": abs(80 - a) <= 20, "response": "ANSWER: 80"})
    resp = pd.DataFrame(rows)
    f = classify_runs(resp, tasks)
    assert set(f["category"]) == {"stock_answer"} and len(f) == 20
    tr = answer_tracking(resp, tasks).iloc[0]
    assert tr["modal_answer"] == 80 and tr["modal_share"] == 1.0


def test_no_stock_answer_when_model_tracks_truth():
    import pandas as pd
    from calipers.certify.failures import classify_runs
    tasks, rows = {}, []
    for i, a in enumerate([72.0, 120.0, 160.0]):
        tid = f"F3-{i}"
        tasks[tid] = {"task_id": tid, "family": "F3", "sub": "", "answer": a, "answer_type": "number",
                      "unit": "ms", "tolerance_abs": 20.0, "truth": {}}
        rows.append({"model": "m", "task_id": tid, "run_idx": 0, "status": "ok", "parsed": a + 30,
                     "correct": False, "response": ""})
    f = classify_runs(pd.DataFrame(rows), tasks)
    assert "stock_answer" not in set(f["category"])
