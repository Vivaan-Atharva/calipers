"""Offline tests for calipers/gen/families.py. Truth is built by a local stand-in for
signal.compute_truth (regular sinus schedule, fiducials quantised to 1 ms, partial beats
at the strip edge dropped), so nothing here imports gen.signal or gen.render."""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
import pytest

from calipers.gen import families as fam
from calipers.gen.families import (FAMILIES, F8_SUBS, is_correct, make_question,
                                   naive_answer, sample_spec)
from calipers.types import Question, StripParams, Truth

N_SEEDS = 500


# ---------------------------------------------------------------- local truth stand-in
def fake_truth(spec, **override) -> Truth:
    p = spec.params
    rr_s = round(60000.0 / p.hr_bpm) / 1000.0
    pr, qrs, qt = round(p.pr_ms), round(p.qrs_ms), round(p.qt_ms)
    # beats fully inside the strip (pessimistic: generator drops beats cut by the edge)
    n = 0
    while p.first_p_on_s + n * rr_s + (pr + qt) / 1000.0 <= p.duration_s:
        n += 1
    vals = dict(rate_bpm=60.0 / rr_s, rr_s=rr_s, pr_ms=float(pr), qrs_ms=float(qrs),
                qt_ms=float(qt), qtc_ms=qt / math.sqrt(rr_s), st_mv=p.st_mv,
                pvc_count=sum(1 for i in p.pvc_beats if i < n), n_beats=n)
    vals.update(override)
    if ("qt_ms" in override or "rr_s" in override) and "qtc_ms" not in override:
        vals["qtc_ms"] = vals["qt_ms"] / math.sqrt(vals["rr_s"])
    return Truth(**vals)


_CACHE: dict = {}


def batch(family, difficulty):
    key = (family, difficulty)
    if key not in _CACHE:
        out = []
        for s in range(N_SEEDS):
            spec = sample_spec(family, s, difficulty)
            truth = fake_truth(spec)
            out.append((spec, truth, make_question(spec, truth)))
        _CACHE[key] = out
    return _CACHE[key]


def best_constant_share(questions) -> float:
    """Largest share of tasks one constant number answers correctly."""
    a = np.array([float(q.answer) for q in questions])
    t = np.array([q.tolerance_abs for q in questions])
    cands = np.concatenate([a - t, a, a + t])
    hits = np.abs(a[None, :] - cands[:, None]) <= t[None, :] + 1e-9
    return float(hits.sum(axis=1).max()) / len(a)


GRID = [(f, d) for f in FAMILIES for d in (0, 1, 2)]


# ---------------------------------------------------------------- determinism / settings
def test_deterministic_and_seed_sensitive():
    for f in FAMILIES:
        assert sample_spec(f, 42, 1) == sample_spec(f, 42, 1)
        assert sample_spec(f, 42, 1).params != sample_spec(f, 43, 1).params
        assert sample_spec(f, 42, 0).params != sample_spec(f, 42, 2).params
    assert sample_spec("F2", 5, 1).params.seed != sample_spec("F3", 5, 1).params.seed


def test_bad_inputs():
    with pytest.raises(ValueError):
        sample_spec("F9", 1)
    with pytest.raises(ValueError):
        sample_spec("F1", 1, 3)


@pytest.mark.parametrize("family,difficulty", GRID)
def test_settings_and_constraints(family, difficulty):
    for spec, _, _ in batch(family, difficulty):
        p = spec.params
        assert p.duration_s == pytest.approx(150.0 / spec.speed_mm_s)
        if family == "F8":
            axis = fam.trap_axis(spec.sub)
            assert spec.sub in F8_SUBS
            if axis == "speed":
                assert (spec.speed_mm_s, spec.gain_mm_mv) == (50.0, 10.0)
            else:
                assert spec.speed_mm_s == 25.0 and spec.gain_mm_mv in (5.0, 20.0)
        else:
            assert (spec.speed_mm_s, spec.gain_mm_mv, spec.sub) == (25.0, 10.0, "")
        if difficulty == 0:
            assert spec.style == 0 and p.noise_mv == 0 and p.wander_mv == 0
        assert spec.style in (0, 1, 2)
        rr = 60000.0 / p.hr_bpm
        # contract: T end < next P onset - 40 ms; T onset >= J + 80 ms (T >= 100 ms wide)
        assert p.pr_ms + p.qt_ms + 40.0 < rr
        assert p.qt_ms >= p.qrs_ms + 80.0 + 100.0
        assert 60.0 <= p.p_dur_ms <= p.pr_ms - 40.0 + 1e-9
        assert p.first_p_on_s >= 0.05
        assert 0.0 <= p.noise_mv <= 0.04 and 0.0 <= p.wander_mv <= 0.15
        assert 0.08 <= p.p_amp_mv <= 0.25 and 0.12 <= p.t_amp_mv <= 0.5
        assert fam.strip_constraints_ok(p, gain=spec.gain_mm_mv)
        if family != "F7":
            assert p.pvc_beats == () and p.rr_jitter_ms == 0.0


def test_family_ranges():
    for d in (0, 1, 2):
        for spec, _, _ in batch("F1", d):
            assert 40.0 <= spec.params.hr_bpm <= 150.0
        for spec, _, _ in batch("F2", d):
            assert 110.0 <= spec.params.pr_ms <= 320.0
        for spec, _, _ in batch("F3", d):
            assert 70.0 <= spec.params.qrs_ms <= 170.0
        for spec, _, _ in batch("F6", d):
            assert spec.params.st_mv * 10 in fam.F6_VALUES_MM


# ---------------------------------------------------------------- efficiency / anti-guessing
@pytest.mark.parametrize("family,difficulty", GRID)
def test_acceptance_rate(family, difficulty):
    ok = sum(q is not None for _, _, q in batch(family, difficulty))
    assert ok / N_SEEDS >= 0.60


@pytest.mark.parametrize("family,difficulty",
                         [(f, d) for f in ("F1", "F2", "F3", "F4", "F6", "F8") for d in (0, 1, 2)])
def test_constant_guess_is_weak(family, difficulty):
    qs = [q for _, _, q in batch(family, difficulty) if q is not None]
    assert best_constant_share(qs) <= 0.35


@pytest.mark.parametrize("difficulty", [0, 1, 2])
def test_f5_balanced(difficulty):
    qs = [q for _, _, q in batch("F5", difficulty) if q is not None]
    yes = sum(q.answer == "yes" for q in qs) / len(qs)
    assert 0.45 <= yes <= 0.55


@pytest.mark.parametrize("difficulty", [0, 1, 2])
def test_f7_balanced(difficulty):
    qs = [q for _, _, q in batch("F7", difficulty) if q is not None]
    c = Counter(q.answer for q in qs)
    assert set(c) == {0, 1, 2, 3}
    assert all(0.18 <= c[k] / len(qs) <= 0.32 for k in range(4))


# ---------------------------------------------------------------- family rules
@pytest.mark.parametrize("difficulty", [0, 1, 2])
def test_f4_raw_qt_fails(difficulty):
    for _, truth, q in batch("F4", difficulty):
        if q is None:
            continue
        assert abs(truth.qtc_ms - truth.qt_ms) >= 70.0
        assert not is_correct(q, truth.qt_ms)
        assert is_correct(q, truth.qtc_ms)


def test_f4_rejects_small_correction():
    spec = sample_spec("F4", 3, 1)
    t = fake_truth(spec, rr_s=0.9, qt_ms=400.0)        # QTc 421.6: only 21.6 ms from QT
    assert make_question(spec, t) is None


def test_f5_exclusion_and_label():
    spec = sample_spec("F5", 1, 1)
    assert make_question(spec, fake_truth(spec, pr_ms=220.0)) is None
    assert make_question(spec, fake_truth(spec, pr_ms=170.0)) is None
    assert make_question(spec, fake_truth(spec, pr_ms=240.0)).answer == "yes"
    assert make_question(spec, fake_truth(spec, pr_ms=160.0)).answer == "no"
    for d in (0, 1, 2):
        for _, truth, q in batch("F5", d):
            if q is not None:
                assert abs(truth.pr_ms - 200.0) >= 40.0
                assert q.labels == ("yes", "no")
                assert q.answer == ("yes" if truth.pr_ms > 200 else "no")


def test_f6_requires_allowed_value():
    spec = sample_spec("F6", 2, 1)
    assert make_question(spec, fake_truth(spec, st_mv=0.12)) is None
    q = make_question(spec, fake_truth(spec, st_mv=-0.15))
    assert q.answer == -1.5 and q.unit == "mm" and q.tolerance_abs == 0.5


def test_f1_requires_regular_rhythm():
    spec = sample_spec("F1", 4, 1)
    assert make_question(spec, fake_truth(spec, pvc_count=1)) is None
    assert make_question(spec, fake_truth(spec, n_beats=2)) is None
    q = make_question(spec, fake_truth(spec))
    assert q.tolerance_abs == pytest.approx(max(7.0, 0.08 * q.answer), abs=0.01)


def test_f7_pvc_placement():
    for d in (0, 1, 2):
        for spec, truth, q in batch("F7", d):
            pv = spec.params.pvc_beats
            assert len(pv) <= 3 and list(pv) == sorted(pv)
            assert all(b - a >= 2 for a, b in zip(pv, pv[1:]))
            if pv:
                assert min(pv) >= 1 and max(pv) <= truth.n_beats - 2
                rr = 60000.0 / spec.params.hr_bpm
                assert spec.params.qt_ms <= 0.55 * rr - 80.0     # PVC clears preceding T
            if q is not None:
                assert q.answer == len(pv) and q.answer_type == "integer"
    spec = next(s for s, _, q in batch("F7", 1) if s.params.pvc_beats)
    assert make_question(spec, fake_truth(spec, pvc_count=0)) is None        # PVC dropped
    last = max(spec.params.pvc_beats)
    assert make_question(spec, fake_truth(spec, n_beats=last + 1)) is None   # PVC is last beat


@pytest.mark.parametrize("difficulty", [0, 1, 2])
def test_f8_trap_always_wrong(difficulty):
    subs = Counter()
    for spec, truth, q in batch("F8", difficulty):
        if q is None:
            continue
        subs[spec.sub] += 1
        nv = naive_answer(spec, truth)
        assert nv is not None
        assert abs(nv - q.answer) > 2 * q.tolerance_abs
        assert not is_correct(q, nv)
    assert set(subs) == set(F8_SUBS)
    speed = sum(v for k, v in subs.items() if k.startswith("speed"))
    assert 0.4 <= speed / sum(subs.values()) <= 0.6


def test_naive_answer_none_outside_f8():
    for f in FAMILIES[:-1]:
        spec = sample_spec(f, 9, 1)
        assert naive_answer(spec, fake_truth(spec)) is None


def test_f8_naive_values():
    for spec, truth, q in batch("F8", 1):
        if q is None:
            continue
        nv = naive_answer(spec, truth)
        if spec.sub == "speed_rate":
            assert nv == pytest.approx(truth.rate_bpm / 2, abs=0.1)
        elif spec.sub in ("speed_qrs", "speed_pr"):
            assert nv == pytest.approx(2 * q.answer, abs=0.1)
        else:
            assert nv == pytest.approx(q.answer * spec.gain_mm_mv / 10, abs=1e-3)


# ---------------------------------------------------------------- question text
LEAKY = re.compile(r"mm/s|mm/mv|speed|gain|calibrat|answer:", re.I)


@pytest.mark.parametrize("family", FAMILIES)
def test_question_text_no_leak(family):
    for d in (0, 1, 2):
        texts = set()
        for _, _, q in batch(family, d):
            if q is None:
                continue
            texts.add(q.text)
            assert not LEAKY.search(q.text)
            if q.answer_type == "number":
                for tok in re.findall(r"\d+(?:\.\d+)?", q.text):
                    assert abs(float(tok) - float(q.answer)) > q.tolerance_abs
        # one canonical template per family (F8: one per sub-variant)
        assert len(texts) == (len(F8_SUBS) if family == "F8" else 1)
        assert texts <= set(fam.TEMPLATES.values())


def test_question_units():
    units = {"F1": "bpm", "F2": "ms", "F3": "ms", "F4": "ms", "F5": "", "F6": "mm", "F7": "beats"}
    for f, u in units.items():
        q = next(q for _, _, q in batch(f, 1) if q is not None)
        assert q.unit == u
    for spec, _, q in batch("F8", 1):
        if q is not None:
            assert q.unit == {"speed_rate": "bpm", "speed_qrs": "ms", "speed_pr": "ms",
                              "gain_ramp": "mV", "gain_st": "mV"}[spec.sub]


# ---------------------------------------------------------------- grading
def _q(answer, kind, tol=0.0, labels=()):
    return Question("F0", "", answer, kind, "", tol, labels)


def test_is_correct_number():
    q = _q(160.0, "number", 20.0)
    assert is_correct(q, 180.0) and is_correct(q, 140) and is_correct(q, "175")
    assert not is_correct(q, 180.01) and not is_correct(q, None)
    assert not is_correct(q, float("nan")) and not is_correct(q, "abc") and not is_correct(q, True)


def test_is_correct_integer():
    q = _q(2, "integer")
    assert is_correct(q, 2) and is_correct(q, 2.0000001) and is_correct(q, np.int64(2))
    assert not is_correct(q, 2.5) and not is_correct(q, 3) and not is_correct(q, None)


def test_is_correct_label():
    q = _q("yes", "label", labels=("yes", "no"))
    assert is_correct(q, " Yes ") and is_correct(q, "YES")
    assert not is_correct(q, "no") and not is_correct(q, "y") and not is_correct(q, None)
    assert not is_correct(q, 1)
