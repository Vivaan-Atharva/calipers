"""Question families: what each Calipers task asks, how its strip is sampled, the
fairness rules that keep every question answerable from the image, and grading.

Flow (task.py drives it):
    spec  = sample_spec(family, seed, difficulty)     # strip parameters + paper settings
    sig   = signal.generate(spec.params)
    truth = signal.compute_truth(sig)
    q     = make_question(spec, truth)                 # None -> fairness rule failed, try next seed
    img   = render.render(sig, spec.speed_mm_s, spec.gain_mm_mv, spec.style)

Determinism: every draw comes from one numpy Generator seeded with a SHA-256 hash of
(family, seed, difficulty). The answer *class* of a family (QRS band, yes/no, ST value,
PVC count, F8 sub-variant) comes from `_stratum(seed)`, a golden-ratio sequence over
seeds, so classes stay balanced over any run of seeds instead of depending on luck.

Fairness rules are checked twice: `sample_spec` only emits parameters that satisfy them
with a margin, and `make_question` re-checks them against the generator's Truth (the
generator quantises to 1 ms, may drop partial beats, places PVCs itself).

Units follow CONTRACT.md: seconds in code, ms in Truth / StripParams *_ms / answers, mV.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from itertools import combinations
from typing import Optional

import numpy as np

from calipers.types import Question, StripParams, Truth

FAMILIES = ("F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8")
DIFFICULTIES = (0, 1, 2)
F8_SUBS = ("speed_rate", "speed_qrs", "speed_pr", "gain_ramp", "gain_st")

# ----------------------------------------------------------------------------------
# Paper
# ----------------------------------------------------------------------------------
STD_SPEED_MM_S = 25.0
STD_GAIN_MM_MV = 10.0
TRACE_MM = 150.0
F8_SPEED_MM_S = 50.0
F8_GAINS_MM_MV = (5.0, 20.0)

# ----------------------------------------------------------------------------------
# Tolerances (SPEC §7; frozen after the human pilot)
# ----------------------------------------------------------------------------------
TOL_RATE_ABS_BPM = 7.0
TOL_RATE_REL = 0.08
TOL_INTERVAL_MS = 20.0          # PR, QRS
TOL_QTC_MS = 35.0
TOL_ST_MM = 0.5
TOL_R_AMP_MV = 0.15
TOL_ST_MV = 0.05

# ----------------------------------------------------------------------------------
# Fairness thresholds
# ----------------------------------------------------------------------------------
QTC_MIN_GAP_MS = 70.0           # F4: |QTc - QT| >= 2 x tolerance
F5_THRESHOLD_MS = 200.0
F5_EXCLUDE_MS = 40.0            # F5: drop |PR - 200| < 40
F6_VALUES_MM = (0.0, 1.0, 1.5, 2.0, 3.0, -1.0, -1.5, -2.0, -3.0)
# Weights chosen so no constant guess scores more than 25 %: the worst windows are
# {+1,+1.5,+2}, {+2,+3}, {0,+1} and their mirrors, each 3/12 of the mass.
F6_WEIGHTS = (2, 1, 1, 1, 2, 1, 1, 1, 2)
F6_SNAP_MM = 0.05               # truth must lie this close to an allowed value
# F3: three QRS bands 44 ms apart. Any 40 ms window (the ±20 ms tolerance) covers at most
# one full band, so the best constant guess scores ~1/3 instead of 40 % for uniform 70-170.
F3_BANDS_MS = ((70.0, 82.0), (114.0, 126.0), (158.0, 170.0))
F8_TRAP_FACTOR = 2.0            # F8: |naive - answer| > 2 x tolerance
MIN_BEATS_RATE = 3              # rate / RR questions need >= 2 RR intervals
MIN_BEATS = 2

# ----------------------------------------------------------------------------------
# Signal constraints (CONTRACT.md gen/signal.py) and the margins kept from them
# ----------------------------------------------------------------------------------
TP_GAP_MS = 40.0                # T end < next P onset - 40 ms
TP_MARGIN_MS = 10.0
ST_SEG_MIN_MS = 80.0            # T onset >= J + 80 ms
T_WAVE_MIN_MS = 100.0           # narrowest T wave we ask the generator to draw (assumption)
QT_MARGIN_MS = 10.0
QT_AFTER_QRS_MIN_MS = ST_SEG_MIN_MS + T_WAVE_MIN_MS + QT_MARGIN_MS   # QT >= QRS + 190
GAP_MIN_MS = TP_GAP_MS + TP_MARGIN_MS                                # PR + QT + 50 <= RR
PR_SEG_MIN_MS = 40.0            # P offset -> QRS onset; isoelectric PR segment
PR_SEG_MIN_ST_MS = 50.0         # longer PR segment where it is the ST reference
P_DUR_MS = (80.0, 110.0)
P_DUR_MIN_MS = 60.0
PR_NUISANCE_MIN_MS = 100.0
PVC_COUPLING = (0.55, 0.70)     # generator's coupling range (x RR)
PVC_CLEAR_MS = 80.0             # PVC must start after the preceding T: QT <= 0.55 RR - 80
PVC_QT_EXTRA_MS = 150.0         # bound on PVC QRS-T length beyond the sinus QT
BEAT_END_SLACK_S = 0.02         # a beat counts as inside if its T ends 20 ms before the edge
GRID_MM = 50.0
GRID_FIT_MM = 46.0              # estimated trace span must stay below this

# Baseline wander is not part of Truth (computed from the clean signal), so on amplitude
# questions the wander drift between the PR segment and the measuring point must stay
# under a quarter of the tolerance: 2*pi*f*A*span <= 0.25 * tol.
WANDER_DRIFT_FRACTION = 0.25
ST_SPAN_S = 0.30                # PR-segment middle -> J + 60 ms, generous
R_SPAN_S = 0.15                 # PR-segment middle -> R peak, generous

# ----------------------------------------------------------------------------------
# Difficulty knobs. Same truth logic at every level; only the reading gets harder.
# ----------------------------------------------------------------------------------
DIFFICULTY_KNOBS = {
    0: dict(style=False, noise_mv=(0.0, 0.0), wander_mv=(0.0, 0.0), wander_hz=(0.25, 0.25),
            p_amp_mv=(0.12, 0.25), t_amp_mv=(0.25, 0.50), jitter_ms=(0.0, 0.0)),
    1: dict(style=True, noise_mv=(0.010, 0.020), wander_mv=(0.02, 0.06), wander_hz=(0.15, 0.35),
            p_amp_mv=(0.10, 0.20), t_amp_mv=(0.20, 0.45), jitter_ms=(0.0, 8.0)),
    2: dict(style=True, noise_mv=(0.020, 0.040), wander_mv=(0.05, 0.15), wander_hz=(0.15, 0.50),
            p_amp_mv=(0.08, 0.12), t_amp_mv=(0.12, 0.25), jitter_ms=(8.0, 15.0)),
}
FAST_FRACTION = 0.6             # d2: rate drawn from the top 40 % of the feasible range
ST_WANDER_HZ = (0.15, 0.25)     # slower wander on ST questions so the drift cap leaves some
NOISE_PER_WAVE = 1.0 / 3.0      # noise SD <= 1/3 of the wave the question depends on
MAX_TRIES = 400

# ----------------------------------------------------------------------------------
# Question templates (one per family; F8 one per sub-variant). prompt.py adds the
# preamble and the ANSWER line. Nothing here names a paper speed or gain.
# ----------------------------------------------------------------------------------
_T_RATE = ("What is the heart rate on this strip, in beats per minute (bpm)? "
           "Calculate it from the R-R interval: sixty divided by the R-R interval in seconds.")
_T_PR = ("What is the PR interval, measured from the onset of the P wave to the onset of "
         "the QRS complex, in milliseconds (ms)?")
_T_QRS = ("What is the QRS duration, measured from the onset of the QRS complex to the "
          "J point (the end of the QRS complex), in milliseconds (ms)?")
_T_QTC = ("Calculate the corrected QT interval with Bazett's formula, QTc = QT / sqrt(RR), "
          "where QT is measured from the onset of the QRS complex to the end of the T wave "
          "in milliseconds and RR is the interval between consecutive R waves in seconds. "
          "What is the QTc, in milliseconds (ms)?")
_T_AVB = ("First-degree AV block is defined here as PR > 200 ms, with the PR interval "
          "measured from the onset of the P wave to the onset of the QRS complex. "
          "Does this strip show first-degree AV block? Answer yes or no.")
_T_ST_MM = ("Measure the ST deviation 60 ms after the J point (the end of the QRS complex), "
            "relative to the baseline of the PR segment. Give it in millimetres of vertical "
            "distance on the paper, signed: positive for ST elevation, negative for ST "
            "depression.")
_T_PVC = ("How many premature ventricular complexes (PVCs) are on this strip? "
          "Give a whole number.")
_T_R_AMP = ("What is the amplitude of the R wave, measured from the baseline of the PR "
            "segment to the peak of the R wave, in millivolts (mV)?")
_T_ST_MV = ("Measure the ST deviation 60 ms after the J point (the end of the QRS complex), "
            "relative to the baseline of the PR segment. Give it in millivolts (mV), signed: "
            "positive for ST elevation, negative for ST depression.")

TEMPLATES = {
    "F1": _T_RATE, "F2": _T_PR, "F3": _T_QRS, "F4": _T_QTC, "F5": _T_AVB,
    "F6": _T_ST_MM, "F7": _T_PVC,
    "F8/speed_rate": _T_RATE, "F8/speed_qrs": _T_QRS, "F8/speed_pr": _T_PR,
    "F8/gain_ramp": _T_R_AMP, "F8/gain_st": _T_ST_MV,
}


# ----------------------------------------------------------------------------------
# Public types
# ----------------------------------------------------------------------------------
@dataclass
class TaskSpec:
    family: str
    seed: int
    params: StripParams
    speed_mm_s: float
    gain_mm_mv: float
    style: int
    difficulty: int
    sub: str = ""               # F8 sub-variant, one of F8_SUBS; "" elsewhere

    def to_dict(self) -> dict:
        d = asdict(self)
        d["params"] = self.params.to_dict()
        return d


def trap_axis(sub: str) -> str:
    """'speed' or 'gain' for an F8 sub-variant ('' for anything else)."""
    head = sub.split("_", 1)[0]
    return head if head in ("speed", "gain") else ""


# ----------------------------------------------------------------------------------
# Seeding
# ----------------------------------------------------------------------------------
def _digest(family: str, seed: int, difficulty: int) -> bytes:
    key = f"calipers.families|{family}|{int(seed)}|{int(difficulty)}"
    return hashlib.sha256(key.encode("utf-8")).digest()


_GOLDEN_64 = 0x9E3779B97F4A7C15     # 2**64 / golden ratio


def _stratum(seed: int) -> float:
    """frac(seed * golden ratio) in [0, 1), exact integer arithmetic.

    Consecutive seeds, and any arithmetic progression of seeds (e.g. a builder that
    cycles families), fill [0, 1) evenly, so answer classes picked with it are balanced.
    Seed parity would not be: seeds 4, 12, 20, ... are all even.
    """
    return ((int(seed) * _GOLDEN_64) % (1 << 64)) / float(1 << 64)


def _pick(stratum: float, weights) -> int:
    total = float(sum(weights))
    acc = 0.0
    for i, w in enumerate(weights):
        acc += w / total
        if stratum < acc:
            return i
    return len(weights) - 1


def _u(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(rng.uniform(lo, hi))


# ----------------------------------------------------------------------------------
# Sampling helpers
# ----------------------------------------------------------------------------------
@dataclass
class _Draft:
    hr_bpm: float
    pr_ms: float
    qrs_ms: float
    qt_ms: float
    st_mv: float = 0.0
    pvc_beats: tuple = ()
    rr_jitter_ms: float = 0.0
    speed: float = STD_SPEED_MM_S
    gain: float = STD_GAIN_MM_MV
    sub: str = ""
    r_amp_mv: Optional[float] = None
    s_amp_mv: Optional[float] = None
    first_p_on_s: Optional[float] = None
    p_dur_cap_seg_ms: float = PR_SEG_MIN_MS
    noise_wave: str = ""        # "p" or "t": cap noise at a third of that wave
    amp_tol_mv: float = 0.0     # > 0: amplitude question, cap wander drift
    amp_span_s: float = 0.0
    slow_wander: bool = False
    wander_max_mv: Optional[float] = None
    min_beats: int = MIN_BEATS


def _nuisance(rng: np.random.Generator, difficulty: int) -> dict:
    k = DIFFICULTY_KNOBS[difficulty]
    return dict(
        style=int(rng.integers(0, 3)) if k["style"] else 0,
        noise_mv=_u(rng, *k["noise_mv"]),
        wander_mv=_u(rng, *k["wander_mv"]),
        wander_hz=_u(rng, *k["wander_hz"]),
        st_wander_hz=_u(rng, *ST_WANDER_HZ),
        p_amp_mv=_u(rng, *k["p_amp_mv"]),
        t_amp_mv=_u(rng, *k["t_amp_mv"]),
        q_amp_mv=-_u(rng, 0.05, 0.15),
        r_amp_mv=_u(rng, 0.80, 1.60),
        s_amp_mv=-_u(rng, 0.10, 0.35),
        p_dur_ms=_u(rng, *P_DUR_MS),
        first_p_frac=_u(rng, 0.0, 1.0),
        jitter_ms=_u(rng, *k["jitter_ms"]),
    )


def _rate_max(pr_ms: float, qrs_ms: float) -> float:
    """Highest rate at which PR + QT + gap fits in one RR with QT at its minimum."""
    return 60000.0 / (pr_ms + qrs_ms + QT_AFTER_QRS_MIN_MS + GAP_MIN_MS)


def _draw_rate(rng, lo: float, hi: float, difficulty: int) -> Optional[float]:
    if hi < lo:
        return None
    if difficulty == 2:
        lo = lo + FAST_FRACTION * (hi - lo)
    return _u(rng, lo, hi)


def _fit_qt(rng, rr_ms: float, pr_ms: float, qrs_ms: float,
            qtc_range=(380.0, 440.0), cap_ms: float = math.inf) -> Optional[float]:
    """Physiological QT (QTc 380-440 x sqrt(RR)) clipped into the feasible window."""
    qt = _u(rng, *qtc_range) * math.sqrt(rr_ms / 1000.0)
    qt_min = qrs_ms + QT_AFTER_QRS_MIN_MS
    qt_max = min(rr_ms - pr_ms - GAP_MIN_MS, cap_ms)
    if qt_min > qt_max:
        return None
    return min(max(qt, qt_min), qt_max)


def _nuisance_pr(rng, rr_ms: float, qrs_ms: float, lo=120.0, hi=200.0) -> Optional[float]:
    cap = rr_ms - qrs_ms - QT_AFTER_QRS_MIN_MS - GAP_MIN_MS
    if cap < PR_NUISANCE_MIN_MS:
        return None
    return max(PR_NUISANCE_MIN_MS, min(_u(rng, lo, hi), cap))


def _first_p(frac: float, duration_s: float) -> float:
    return 0.05 + frac * 0.35 * duration_s / 6.0


def _beats_inside(first_p_s, hr_bpm, pr_ms, qt_ms, jitter_ms, duration_s) -> int:
    """Sinus-schedule beats whose P onset .. T end lies fully inside the strip."""
    rr = 60.0 / hr_bpm
    span = (pr_ms + qt_ms) / 1000.0
    n = 0
    while n < 1000:
        slack = BEAT_END_SLACK_S + 3.0 * jitter_ms / 1000.0 * math.sqrt(n)
        if first_p_s + n * rr + span + slack > duration_s:
            break
        n += 1
    return n


def _round(x: float, nd: int) -> float:
    return float(round(float(x), nd))


def _assemble(d: _Draft, nz: dict, params_seed: int) -> StripParams:
    duration = TRACE_MM / d.speed
    first_p = d.first_p_on_s if d.first_p_on_s is not None else _first_p(nz["first_p_frac"], duration)
    pr_r = _round(d.pr_ms, 1)
    p_dur = min(max(nz["p_dur_ms"], P_DUR_MIN_MS), pr_r - d.p_dur_cap_seg_ms)
    p_dur = math.floor(p_dur * 10.0 + 1e-6) / 10.0      # never eats into the PR segment
    p_amp, t_amp = nz["p_amp_mv"], nz["t_amp_mv"]

    noise = nz["noise_mv"]
    if d.noise_wave == "p":
        noise = min(noise, NOISE_PER_WAVE * p_amp)
    elif d.noise_wave == "t":
        noise = min(noise, NOISE_PER_WAVE * t_amp)

    wander, hz = nz["wander_mv"], nz["wander_hz"]
    if wander > 0 and d.slow_wander:
        hz = nz["st_wander_hz"]
    if wander > 0 and d.amp_tol_mv > 0:
        cap = WANDER_DRIFT_FRACTION * d.amp_tol_mv / (2.0 * math.pi * hz * d.amp_span_s)
        wander = min(wander, cap)
    if d.wander_max_mv is not None:
        wander = min(wander, d.wander_max_mv)

    return StripParams(
        seed=int(params_seed),
        duration_s=_round(duration, 6),
        fs=1000,
        hr_bpm=_round(d.hr_bpm, 2),
        pr_ms=pr_r,
        p_dur_ms=_round(p_dur, 1),
        qrs_ms=_round(d.qrs_ms, 1),
        qt_ms=_round(d.qt_ms, 1),
        p_amp_mv=_round(p_amp, 3),
        q_amp_mv=_round(nz["q_amp_mv"], 3),
        r_amp_mv=_round(d.r_amp_mv if d.r_amp_mv is not None else nz["r_amp_mv"], 3),
        s_amp_mv=_round(d.s_amp_mv if d.s_amp_mv is not None else nz["s_amp_mv"], 3),
        t_amp_mv=_round(t_amp, 3),
        st_mv=_round(d.st_mv, 4),
        pvc_beats=tuple(int(i) for i in d.pvc_beats),
        rr_jitter_ms=_round(d.rr_jitter_ms, 2),
        noise_mv=_round(noise, 4),
        wander_mv=_round(wander, 4),
        wander_hz=_round(hz, 3),
        first_p_on_s=_round(first_p, 4),
    )


def strip_constraints_ok(p: StripParams, min_beats: int = MIN_BEATS, gain: float = STD_GAIN_MM_MV) -> bool:
    """Every constraint the generator and renderer impose, with this module's margins."""
    rr = 60000.0 / p.hr_bpm
    if p.pr_ms + p.qt_ms + GAP_MIN_MS > rr + 1e-6:                    # TP gap
        return False
    if p.qt_ms < p.qrs_ms + QT_AFTER_QRS_MIN_MS - 1e-6:               # ST seg + T width
        return False
    if p.p_dur_ms < P_DUR_MIN_MS - 1e-6 or p.pr_ms - p.p_dur_ms < PR_SEG_MIN_MS - 1e-6:
        return False
    if p.pvc_beats:
        if p.qt_ms > PVC_COUPLING[0] * rr - PVC_CLEAR_MS + 1e-6:      # PVC after preceding T
            return False
        if p.pr_ms + p.qt_ms + PVC_QT_EXTRA_MS + GAP_MIN_MS > (2.0 - PVC_COUPLING[1]) * rr:
            return False                                              # PVC T before next P
    if _beats_inside(p.first_p_on_s, p.hr_bpm, p.pr_ms, p.qt_ms, p.rr_jitter_ms,
                     p.duration_s) < min_beats:
        return False
    span_mv = (max(p.r_amp_mv, p.t_amp_mv + max(p.st_mv, 0.0))
               + max(-p.s_amp_mv, -p.q_amp_mv, -min(p.st_mv, 0.0))
               + 2.0 * p.wander_mv + 6.0 * p.noise_mv)
    return span_mv * gain <= GRID_FIT_MM


# ----------------------------------------------------------------------------------
# Family samplers: return a _Draft (or None to redraw). The stratum is fixed per seed.
# ----------------------------------------------------------------------------------
def _s_f1(rng, seed, diff, nz) -> Optional[_Draft]:
    rate = _u(rng, 60.0 if diff == 2 else 40.0, 150.0)
    rr = 60000.0 / rate
    qrs = _u(rng, 70.0, 95.0)
    pr = _nuisance_pr(rng, rr, qrs)
    if pr is None:                       # 146-150 bpm: no room for PR >= 100 and QT
        return None
    qt = _fit_qt(rng, rr, pr, qrs)
    if qt is None:
        return None
    return _Draft(rate, pr, qrs, qt, min_beats=MIN_BEATS_RATE)


def _s_f2(rng, seed, diff, nz) -> Optional[_Draft]:
    pr = _u(rng, 110.0, 320.0)
    qrs = _u(rng, 70.0, 100.0)
    rate = _draw_rate(rng, 50.0, min(100.0, _rate_max(pr, qrs)), diff)
    if rate is None:
        return None
    qt = _fit_qt(rng, 60000.0 / rate, pr, qrs)
    if qt is None:
        return None
    return _Draft(rate, pr, qrs, qt, noise_wave="p")


def _s_f3(rng, seed, diff, nz) -> Optional[_Draft]:
    lo, hi = F3_BANDS_MS[_pick(_stratum(seed), (1, 1, 1))]
    qrs = _u(rng, lo, hi)
    pr = _u(rng, 120.0, 200.0)
    rate = _draw_rate(rng, 50.0, min(100.0, _rate_max(pr, qrs)), diff)
    if rate is None:
        return None
    qt = _fit_qt(rng, 60000.0 / rate, pr, qrs)
    if qt is None:
        return None
    return _Draft(rate, pr, qrs, qt)


def _s_f4(rng, seed, diff, nz) -> Optional[_Draft]:
    # Sample the answer (QTc) first, then a rate where Bazett moves it >= 70 ms from QT.
    # With u = sqrt(RR in s): QT = QTc * u, and |QTc - QT| = QTc * |1 - u|.
    m_lo, m_hi = (72.0, 90.0) if diff == 2 else (75.0, 220.0)
    qtc = _u(rng, 340.0, 600.0)
    qrs = _u(rng, 70.0, 100.0)
    pr = _u(rng, 120.0, 180.0)
    brady = diff < 2 and qtc <= 480.0 and rng.random() < 0.3
    if brady:                                       # QTc < QT, 38-47 bpm
        u_lo = max(1.0 + m_lo / qtc, math.sqrt(60.0 / 47.0))
        u_hi = min(1.0 + m_hi / qtc, math.sqrt(60.0 / 38.0))
    else:                                           # QTc > QT, tachycardia
        u_pr = (qtc + math.sqrt(qtc * qtc + 4000.0 * (pr + GAP_MIN_MS))) / 2000.0
        u_lo = max(1.0 - m_hi / qtc, (qrs + QT_AFTER_QRS_MIN_MS) / qtc, u_pr,
                   math.sqrt(60.0 / 150.0))
        u_hi = min(1.0 - m_lo / qtc, 1.0)
    if u_lo > u_hi:
        return None
    u = _u(rng, u_lo, u_hi)
    return _Draft(60.0 / (u * u), pr, qrs, qtc * u, noise_wave="t", min_beats=MIN_BEATS_RATE)


def _s_f5(rng, seed, diff, nz) -> Optional[_Draft]:
    yes = _stratum(seed) < 0.5
    lo_edge = F5_THRESHOLD_MS - F5_EXCLUDE_MS - 2.0     # 158: 2 ms inside the allowed side
    hi_edge = F5_THRESHOLD_MS + F5_EXCLUDE_MS + 2.0     # 242
    if diff == 2:                                       # near (but outside) the margin
        pr = _u(rng, hi_edge, hi_edge + 13.0) if yes else _u(rng, lo_edge - 13.0, lo_edge)
    else:
        pr = _u(rng, hi_edge, 320.0) if yes else _u(rng, 110.0, lo_edge)
    qrs = _u(rng, 70.0, 100.0)
    rate = _draw_rate(rng, 50.0, min(100.0, _rate_max(pr, qrs)), diff)
    if rate is None:
        return None
    qt = _fit_qt(rng, 60000.0 / rate, pr, qrs)
    if qt is None:
        return None
    return _Draft(rate, pr, qrs, qt, noise_wave="p")


def _s_f6(rng, seed, diff, nz) -> Optional[_Draft]:
    st_mm = F6_VALUES_MM[_pick(_stratum(seed), F6_WEIGHTS)]
    pr = _u(rng, 130.0, 200.0)
    qrs = _u(rng, 75.0, 100.0)
    rate = _draw_rate(rng, 50.0, min(105.0, _rate_max(pr, qrs)), diff)
    if rate is None:
        return None
    qt = _fit_qt(rng, 60000.0 / rate, pr, qrs)
    if qt is None:
        return None
    return _Draft(rate, pr, qrs, qt, st_mv=st_mm / STD_GAIN_MM_MV,
                  p_dur_cap_seg_ms=PR_SEG_MIN_ST_MS, amp_tol_mv=TOL_ST_MM / STD_GAIN_MM_MV,
                  amp_span_s=ST_SPAN_S, slow_wander=True)


def _s_f7(rng, seed, diff, nz) -> Optional[_Draft]:
    k = _pick(_stratum(seed), (1, 1, 1, 1))            # 0-3 PVCs, balanced
    rate = _u(rng, 80.0, 92.0) if diff == 2 else _u(rng, 72.0, 90.0)
    rr = 60000.0 / rate
    qrs = _u(rng, 70.0, 90.0)                           # narrow sinus QRS: PVCs stand out
    pr = _nuisance_pr(rng, rr, qrs, 130.0, 190.0)
    if pr is None:
        return None
    qt = _fit_qt(rng, rr, pr, qrs, cap_ms=PVC_COUPLING[0] * rr - PVC_CLEAR_MS)
    if qt is None:
        return None
    jitter = nz["jitter_ms"]
    first_p = _u(rng, 0.05, 0.25)
    n_in = _beats_inside(first_p, rate, pr, qt, jitter, TRACE_MM / STD_SPEED_MM_S)
    # PVC indices: never first or last, at least 2 apart, next sinus beat fully inside.
    cands = range(1, n_in - 1)
    combos = [c for c in combinations(cands, k) if all(b - a >= 2 for a, b in zip(c, c[1:]))]
    if not combos:
        return None
    pvcs = combos[int(rng.integers(0, len(combos)))]
    return _Draft(rate, pr, qrs, qt, pvc_beats=tuple(pvcs), rr_jitter_ms=jitter,
                  first_p_on_s=first_p, min_beats=MIN_BEATS_RATE)


def _s_f8(rng, seed, diff, nz) -> Optional[_Draft]:
    sub = F8_SUBS[_pick(_stratum(seed), (1, 1, 1, 1.5, 1.5))]   # speed 50 %, gain 50 %
    if trap_axis(sub) == "speed":
        if sub == "speed_rate":
            rate = _u(rng, 80.0 if diff == 2 else 70.0, 150.0)
            rr = 60000.0 / rate
            qrs = _u(rng, 70.0, 95.0)
            pr = _nuisance_pr(rng, rr, qrs)
            if pr is None:
                return None
            min_beats = MIN_BEATS_RATE
        else:
            if sub == "speed_qrs":
                lo, hi = F3_BANDS_MS[int(rng.integers(0, 3))]
                qrs = _u(rng, lo, hi)
                pr = _u(rng, 120.0, 200.0)
            else:
                pr = _u(rng, 110.0, 300.0)
                qrs = _u(rng, 70.0, 100.0)
            rate = _draw_rate(rng, 60.0, min(110.0, _rate_max(pr, qrs)), diff)
            if rate is None:
                return None
            rr = 60000.0 / rate
            min_beats = MIN_BEATS
        qt = _fit_qt(rng, rr, pr, qrs)
        if qt is None:
            return None
        return _Draft(rate, pr, qrs, qt, speed=F8_SPEED_MM_S, sub=sub, min_beats=min_beats,
                      noise_wave="p" if sub == "speed_pr" else "")

    gain = F8_GAINS_MM_MV[int(rng.integers(0, 2))]
    pr = _u(rng, 130.0, 200.0)
    qrs = _u(rng, 75.0, 100.0)
    rate = _draw_rate(rng, 50.0, min(100.0, _rate_max(pr, qrs)), diff)
    if rate is None:
        return None
    qt = _fit_qt(rng, 60000.0 / rate, pr, qrs)
    if qt is None:
        return None
    big = gain > STD_GAIN_MM_MV
    s_amp = max(nz["s_amp_mv"], -0.30) if big else None
    wander_max = 0.08 if big else None
    if sub == "gain_ramp":
        # Trap needs |gain/10 - 1| * R > 2 x 0.15 mV: R > 0.6 mV at gain 5, > 0.3 at 20.
        # Full range at every difficulty: narrowing it at d2 let one guess win 79 % of them.
        r_amp = _u(rng, 0.70, 1.50) if big else _u(rng, 0.70, 2.00)
        return _Draft(rate, pr, qrs, qt, gain=gain, sub=sub, r_amp_mv=r_amp, s_amp_mv=s_amp,
                      amp_tol_mv=TOL_R_AMP_MV, amp_span_s=R_SPAN_S, wander_max_mv=wander_max)
    # gain_st. Tolerance is max(0.05 mV, 0.5 mm / gain): 0.1 mV at 5 mm/mV, 0.05 at 20.
    # Trap needs |gain/10 - 1| * |ST| > 2 x tol: |ST| > 0.4 at 5, > 0.1 at 20.
    if big:
        mag = _u(rng, 0.15, 0.25) if diff == 2 else _u(rng, 0.15, 0.30)
    else:
        mag = _u(rng, 0.45, 0.55) if diff == 2 else _u(rng, 0.45, 0.60)
    st = round(mag, 2) * (1.0 if rng.random() < 0.5 else -1.0)
    r_amp = min(nz["r_amp_mv"], 1.20) if big else None
    return _Draft(rate, pr, qrs, qt, st_mv=st, gain=gain, sub=sub, r_amp_mv=r_amp,
                  s_amp_mv=s_amp, p_dur_cap_seg_ms=PR_SEG_MIN_ST_MS, amp_tol_mv=TOL_ST_MV,
                  amp_span_s=ST_SPAN_S, slow_wander=True, wander_max_mv=wander_max)


_SAMPLERS = {"F1": _s_f1, "F2": _s_f2, "F3": _s_f3, "F4": _s_f4,
             "F5": _s_f5, "F6": _s_f6, "F7": _s_f7, "F8": _s_f8}


# ----------------------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------------------
def sample_spec(family: str, seed: int, difficulty: int = 1) -> TaskSpec:
    """Deterministic in (family, seed, difficulty)."""
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    if difficulty not in DIFFICULTIES:
        raise ValueError(f"difficulty must be 0, 1 or 2, got {difficulty!r}")
    digest = _digest(family, seed, difficulty)
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    params_seed = int.from_bytes(digest[8:12], "big") & 0x7FFFFFFF
    nz = _nuisance(rng, difficulty)
    sampler = _SAMPLERS[family]
    for _ in range(MAX_TRIES):
        draft = sampler(rng, seed, difficulty, nz)
        if draft is None:
            continue
        params = _assemble(draft, nz, params_seed)
        if strip_constraints_ok(params, draft.min_beats, draft.gain):
            return TaskSpec(family=family, seed=int(seed), params=params,
                            speed_mm_s=float(draft.speed), gain_mm_mv=float(draft.gain),
                            style=int(nz["style"]), difficulty=int(difficulty), sub=draft.sub)
    raise RuntimeError(f"no feasible strip for {family} seed={seed} difficulty={difficulty}")


def _rate_tol(rate_bpm: float) -> float:
    return round(max(TOL_RATE_ABS_BPM, TOL_RATE_REL * rate_bpm), 3)


def _regular(spec: TaskSpec, truth: Truth, min_beats: int) -> bool:
    return (truth.pvc_count == 0 and not spec.params.pvc_beats
            and truth.n_beats >= min_beats and truth.rr_s > 0)


def _num(spec: TaskSpec, text: str, answer: float, unit: str, tol: float) -> Question:
    return Question(family=spec.family, text=text, answer=answer, answer_type="number",
                    unit=unit, tolerance_abs=float(tol))


def _f8_core(spec: TaskSpec, truth: Truth):
    """(answer, tolerance, naive, unit) for an F8 task, or None if the setting is wrong."""
    speed, gain, sub = spec.speed_mm_s, spec.gain_mm_mv, spec.sub
    axis = trap_axis(sub)
    if axis == "speed" and not (speed != STD_SPEED_MM_S and gain == STD_GAIN_MM_MV):
        return None
    if axis == "gain" and not (gain != STD_GAIN_MM_MV and speed == STD_SPEED_MM_S):
        return None
    t_scale = speed / STD_SPEED_MM_S      # naive time = true time x this
    a_scale = gain / STD_GAIN_MM_MV       # naive amplitude = true amplitude x this
    if sub == "speed_rate":
        ans = round(truth.rate_bpm, 1)
        return ans, _rate_tol(truth.rate_bpm), round(truth.rate_bpm / t_scale, 1), "bpm"
    if sub == "speed_qrs":
        return round(truth.qrs_ms, 1), TOL_INTERVAL_MS, round(truth.qrs_ms * t_scale, 1), "ms"
    if sub == "speed_pr":
        return round(truth.pr_ms, 1), TOL_INTERVAL_MS, round(truth.pr_ms * t_scale, 1), "ms"
    if sub == "gain_ramp":
        # Truth has no R amplitude field; the generator draws R at params.r_amp_mv.
        r = spec.params.r_amp_mv
        return round(r, 3), TOL_R_AMP_MV, round(r * a_scale, 3), "mV"
    if sub == "gain_st":
        # Same paper precision as F6 (0.5 mm) but never stricter than 0.05 mV.
        tol = max(TOL_ST_MV, TOL_ST_MM / spec.gain_mm_mv)
        return round(truth.st_mv, 3), tol, round(truth.st_mv * a_scale, 3), "mV"
    return None


def make_question(spec: TaskSpec, truth: Truth) -> Question | None:
    """Question + code-computed answer, or None if a fairness rule fails on this truth."""
    f = spec.family
    if f == "F1":
        if spec.params.rr_jitter_ms != 0 or not _regular(spec, truth, MIN_BEATS_RATE):
            return None
        return _num(spec, _T_RATE, round(truth.rate_bpm, 1), "bpm", _rate_tol(truth.rate_bpm))
    if f == "F2":
        if not _regular(spec, truth, MIN_BEATS):
            return None
        return _num(spec, _T_PR, round(truth.pr_ms, 1), "ms", TOL_INTERVAL_MS)
    if f == "F3":
        if not _regular(spec, truth, MIN_BEATS):
            return None
        return _num(spec, _T_QRS, round(truth.qrs_ms, 1), "ms", TOL_INTERVAL_MS)
    if f == "F4":
        if not _regular(spec, truth, MIN_BEATS_RATE):
            return None
        if abs(truth.qtc_ms - truth.qt_ms) < QTC_MIN_GAP_MS:
            return None
        return _num(spec, _T_QTC, round(truth.qtc_ms, 1), "ms", TOL_QTC_MS)
    if f == "F5":
        if not _regular(spec, truth, MIN_BEATS):
            return None
        if abs(truth.pr_ms - F5_THRESHOLD_MS) < F5_EXCLUDE_MS:
            return None
        label = "yes" if truth.pr_ms > F5_THRESHOLD_MS else "no"
        return Question(family=f, text=_T_AVB, answer=label, answer_type="label", unit="",
                        tolerance_abs=0.0, labels=("yes", "no"))
    if f == "F6":
        if spec.gain_mm_mv != STD_GAIN_MM_MV or not _regular(spec, truth, MIN_BEATS):
            return None
        st_mm = truth.st_mv * spec.gain_mm_mv
        if min(abs(st_mm - v) for v in F6_VALUES_MM) > F6_SNAP_MM:
            return None
        return _num(spec, _T_ST_MM, round(st_mm, 2), "mm", TOL_ST_MM)
    if f == "F7":
        pvcs = spec.params.pvc_beats
        if truth.n_beats < MIN_BEATS_RATE or truth.pvc_count != len(pvcs):
            return None
        if pvcs and (min(pvcs) < 1 or max(pvcs) > truth.n_beats - 2
                     or any(b - a < 2 for a, b in zip(pvcs, pvcs[1:]))):
            return None
        return Question(family=f, text=_T_PVC, answer=int(truth.pvc_count),
                        answer_type="integer", unit="beats", tolerance_abs=0.0)
    if f == "F8":
        if spec.sub not in F8_SUBS:
            return None
        min_beats = MIN_BEATS_RATE if spec.sub == "speed_rate" else MIN_BEATS
        if not _regular(spec, truth, min_beats):
            return None
        core = _f8_core(spec, truth)
        if core is None:
            return None
        ans, tol, naive, unit = core
        if abs(naive - ans) <= F8_TRAP_FACTOR * tol:
            return None
        return _num(spec, TEMPLATES[f"F8/{spec.sub}"], ans, unit, tol)
    raise ValueError(f"unknown family {f!r}")


def naive_answer(spec: TaskSpec, truth: Truth) -> float | None:
    """F8 only: the answer of a reader who assumes 25 mm/s and 10 mm/mV. None elsewhere."""
    if spec.family != "F8":
        return None
    core = _f8_core(spec, truth)
    return None if core is None else core[2]


def _as_float(x) -> Optional[float]:
    if x is None or isinstance(x, (bool, np.bool_)):
        return None
    if isinstance(x, (int, float, np.integer, np.floating)):
        v = float(x)
    elif isinstance(x, str):
        try:
            v = float(x.strip())
        except ValueError:
            return None
    else:
        return None
    return v if math.isfinite(v) else None


def is_correct(question: Question, parsed) -> bool:
    if parsed is None:
        return False
    if question.answer_type == "number":
        v = _as_float(parsed)
        return v is not None and abs(v - float(question.answer)) <= question.tolerance_abs + 1e-9
    if question.answer_type == "integer":
        v = _as_float(parsed)
        if v is None or abs(v - round(v)) > 1e-6:
            return False
        return int(round(v)) == int(question.answer)
    if question.answer_type == "label":
        if not isinstance(parsed, str):
            return False
        p = parsed.strip().lower()
        labels = {str(lbl).strip().lower() for lbl in question.labels}
        return p in labels and p == str(question.answer).strip().lower()
    return False


__all__ = [
    "FAMILIES", "DIFFICULTIES", "F8_SUBS", "TEMPLATES", "TaskSpec", "trap_axis",
    "sample_spec", "make_question", "is_correct", "naive_answer", "strip_constraints_ok",
]
