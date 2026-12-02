"""Tests for calipers.certify.stats and calipers.certify.audit."""
import itertools
import json
import math
from fractions import Fraction

import pandas as pd
import pytest

from calipers.certify import audit, stats
from calipers.certify.stats import EASY, HARD, NO_DATA, UNSTABLE, Z95

Z2 = Z95 ** 2


# ---------------------------------------------------------------- Wilson
def test_wilson_k0_and_kn_closed_forms():
    lo, hi = stats.wilson(0, 10)
    assert lo == 0.0 and hi == pytest.approx(Z2 / (10 + Z2), abs=1e-12)   # 0.2775
    lo, hi = stats.wilson(10, 10)
    assert hi == 1.0 and lo == pytest.approx(10 / (10 + Z2), abs=1e-12)   # 0.7225


def test_wilson_n1_and_n0():
    assert stats.wilson(1, 1) == pytest.approx((1 / (1 + Z2), 1.0))
    assert stats.wilson(0, 1) == pytest.approx((0.0, Z2 / (1 + Z2)))
    assert stats.wilson(0, 0) == (0.0, 1.0)


@pytest.mark.parametrize("k,n,lo,hi", [
    (5, 10, 0.236593, 0.763407),
    (3, 10, 0.107791, 0.603222),
    (2, 10, 0.056682, 0.509838),
    (8, 10, 0.490162, 0.943318),
])
def test_wilson_hand_values(k, n, lo, hi):
    assert stats.wilson(k, n) == pytest.approx((lo, hi), abs=1e-6)


def test_wilson_rejects_bad_k():
    with pytest.raises(ValueError):
        stats.wilson(11, 10)


# ---------------------------------------------------------------- labels
def test_label_thresholds_n10():
    got = [stats.label(k, 10) for k in range(11)]
    assert got == [HARD, HARD] + [UNSTABLE] * 7 + [EASY, EASY]


def test_label_small_n():
    assert stats.label(0, 0) == NO_DATA
    assert stats.label(0, 1) == UNSTABLE and stats.label(1, 1) == UNSTABLE
    assert [stats.label(k, 3) for k in range(4)] == [UNSTABLE] * 4   # 3 runs can never certify
    assert stats.label(0, 4) == HARD and stats.label(4, 4) == EASY


def test_label_monotone_in_k():
    order = {HARD: 0, UNSTABLE: 1, EASY: 2}
    for n in range(1, 31):
        seq = [order[stats.label(k, n)] for k in range(n + 1)]
        assert seq == sorted(seq)


# ---------------------------------------------------------------- flip probability
def _brute_flip(k, n):
    runs = [1] * k + [0] * (n - k)
    combos = list(itertools.combinations(range(n), 3))
    passes = sum(sum(runs[i] for i in c) >= 2 for c in combos)
    p_pass3 = Fraction(passes, len(combos))
    return 1 - p_pass3 if 2 * k > n else p_pass3


@pytest.mark.parametrize("n", range(3, 13))
def test_flip_matches_brute_force(n):
    for k in range(n + 1):
        p = stats.flip_probability(k, n)
        if 2 * k == n:
            assert math.isnan(p)
        else:
            assert p == pytest.approx(float(_brute_flip(k, n)), abs=1e-12)


def test_flip_hand_values_and_edges():
    assert stats.flip_probability(6, 10) == pytest.approx(1 / 3)
    assert stats.flip_probability(4, 10) == pytest.approx(1 / 3)
    assert stats.flip_probability(7, 10) == pytest.approx(22 / 120)
    assert stats.flip_probability(8, 10) == pytest.approx(8 / 120)
    for k in (0, 1, 9, 10):
        assert stats.flip_probability(k, 10) == 0.0
    assert math.isnan(stats.flip_probability(5, 10))       # tie
    assert math.isnan(stats.flip_probability(1, 2))        # n < 3
    assert stats.p_majority_fail(0, 10) == 1.0 and stats.p_majority_fail(10, 10) == 0.0


# ---------------------------------------------------------------- certificate
def _rows(model, task, results, fam="F1"):
    """results: list of (status, parsed, correct)."""
    return [dict(model=model, task_id=task, run_idx=i, status=s, parsed=p, question_type=fam,
                 response="", ref_answer="80", correct=str(c), finish_reason="stop", error="")
            for i, (s, p, c) in enumerate(results)]


def test_status_rules():
    df = pd.DataFrame(_rows("m", "t1", [("ok", "80", True), ("error", "", False),
                                        ("truncated", "80", True), ("unparsed", "", False),
                                        ("ok", "81", True)]))
    c = stats.certificate(df, {"t1": {"answer_type": "number", "tolerance_abs": 7, "family": "F1"}}).iloc[0]
    assert (c.n, c.k, c.n_errors, c.n_truncated, c.n_unparsed) == (4, 2, 1, 1, 1)
    assert c.label == UNSTABLE and c.majority == "tie"


def test_unknown_status_raises():
    df = pd.DataFrame(_rows("m", "t1", [("weird", "1", True)]))
    with pytest.raises(ValueError):
        stats.certificate(df)


def test_agreement_binning_numeric():
    vals = ["80", "79.5", "80.4", "81", "95", "95", "", "60", "80", "120"]
    corr = [True, True, True, True, False, False, False, False, True, False]
    st = ["ok"] * 6 + ["unparsed"] + ["ok"] * 3
    df = pd.DataFrame(_rows("m", "t", list(zip(st, vals, corr))))
    tasks = {"t": {"answer_type": "number", "tolerance_abs": 2.0, "family": "F1"}}  # window +-1
    c = stats.certificate(df, tasks).iloc[0]
    assert c.modal_answer == 80.0
    assert c.agreement == pytest.approx(5 / 10)        # 80, 79.5, 80.4, 81, 80
    assert c.modal_wrong_answer == 95.0
    assert c.wrong_consistency == pytest.approx(2 / 4)  # wrong & parsed: 95, 95, 60, 120
    # with tolerance 0 only exact matches agree
    c0 = stats.certificate(df, {"t": {"answer_type": "number", "tolerance_abs": 0}}).iloc[0]
    assert c0.agreement == pytest.approx(2 / 10)


def test_agreement_labels_and_wrong_nan():
    df = pd.DataFrame(_rows("m", "t", [("ok", "Yes", True), ("ok", "yes ", True), ("ok", "no", False)], "F5"))
    c = stats.certificate(df, {"t": {"answer_type": "label", "tolerance_abs": 0}}).iloc[0]
    assert c.modal_answer == "yes" and c.agreement == pytest.approx(2 / 3)
    assert math.isnan(c.wrong_consistency) and c.modal_wrong_answer is None


def test_modal_answer_window():
    assert stats.modal_answer([79.5, 80, 84, 84.4, 84.2], tol=1.0) == (84.2, 3)
    assert stats.modal_answer([79.5, 80], tol=1.0) == (79.5, 2)
    assert stats.modal_answer([], tol=1.0) == (None, 0)


def test_all_errors_is_no_data():
    df = pd.DataFrame(_rows("m", "t", [("error", "", False)] * 3))
    c = stats.certificate(df).iloc[0]
    assert c.n == 0 and c.label == NO_DATA and math.isnan(c.p_flip3) and c.n_errors == 3


def _synthetic_cert(ks, n=10, model="m", fam="F1"):
    rows = []
    for t, k in enumerate(ks):
        rows += _rows(model, f"{fam}-t{t}", [("ok", "1", i < k) for i in range(n)], fam)
    return pd.DataFrame(rows)


def test_model_family_summary_counts_and_ci():
    df = pd.concat([_synthetic_cert([0, 1, 5, 9, 10]), _synthetic_cert([3, 7], fam="F2")])
    s = stats.model_family_summary(stats.certificate(df))
    a = s[s.family == "ALL"].iloc[0]
    assert (a.n_HARD, a.n_UNSTABLE, a.n_EASY, a.n_tasks, a.n_runs) == (2, 3, 2, 7, 70)
    assert a.acc == pytest.approx(35 / 70)
    assert (a.lo, a.hi) == pytest.approx(stats.wilson(3.5, 7))


# ---------------------------------------------------------------- audit
def test_audit_expected_flips_ties_and_3run_hard():
    df = _synthetic_cert([0, 1, 4, 5, 6, 7, 10])
    cert = stats.certificate(df)
    a = audit.flip_audit(cert, df)
    o = a["overall"]
    exp = sum(stats.flip_probability(k, 10) for k in (0, 1, 4, 6, 7, 10))
    assert o["expected_flips"] == pytest.approx(exp)
    assert o["n_ties"] == 1 and o["n_scored"] == 6
    assert o["flip_share"] == pytest.approx(exp / 6)
    st = {k: stats.p_majority_fail(k, 10) for k in (4, 5, 6, 7)}
    assert o["expected_3run_stumped_by_label"][HARD] == pytest.approx(2.0)
    assert o["expected_3run_stumped_not_hard"] == pytest.approx(sum(st.values()))
    assert o["label_counts"] == {HARD: 2, UNSTABLE: 4, EASY: 1, NO_DATA: 0}
    # first-3 check: runs are ordered correct-first, so first 3 runs pass iff k >= 2
    f3 = o["first3"]
    assert f3["n_decided"] == 6 and f3["flips"] == 1        # k=4: first 3 all correct -> pass, 10-run says fail
    json.dumps(a, allow_nan=False)                           # JSON-safe


def test_reference_curve_only_unstable_flips():
    for r in audit.reference_curve(10):
        if r["label"] != UNSTABLE:
            assert r["p_flip3"] == 0.0
