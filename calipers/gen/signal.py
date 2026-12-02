"""Candidate A: parametric lead-II ECG with exact, compactly supported waves.

Every wave is a truncated-and-shifted (optionally asymmetric) Gaussian lobe

    h(t) = A * (g(z) - g(k)) / (1 - g(k)),   g(z) = exp(-z^2 / 2),   |z| < k

which equals A at its peak, reaches exactly 0 at the window edge (continuous there) and is
set to exactly 0 outside the open window (a, b). Each side of a lobe has its own sigma
(window half-width / k), so one lobe can rise slowly and fall fast (T wave).

Fiducials are the window edges, so they are exact by construction:
    P onset / offset = P window,  QRS onset = start of the first QRS lobe,
    J = end of the last QRS lobe, T onset / end = T window.

ST deviation is a separate component: a smootherstep ramp inside the QRS (from the start of the
S lobe to J), an exact plateau st_mv on [J, T onset], and a smootherstep decay to 0 over the T
window. The PR segment and the TP segment are never touched.

At the end of generate() the three arrays are quantised to 1 uV (np.round(x, 3)) so that
platform ULP differences in exp/sin never reach the rendered PNG.
"""
from __future__ import annotations

import math

import numpy as np

from calipers.types import BeatFiducials, Signal, StripParams, Truth

# ----------------------------------------------------------------------------- constants
# Truncation (in sigmas) at the edges that get measured. k = 3 hides the last ~1 sigma of each
# wave in the baseline (NeuroKit2 then reads P onset ~14 ms late and T end ~22 ms early); k = 2
# leaves a small, visible corner at the declared fiducial and NeuroKit2 agrees within ~3 ms.
K_P = 2.0     # P onset / offset
K_OUT = 2.0   # QRS onset and J
K_T = 2.0     # T end
K_IN = 3.0    # edges hidden inside a complex (overlapping QRS lobes, T upstroke)

MIN_PR_SEGMENT_S = 0.020   # P offset -> QRS onset; p_dur is clamped to keep at least this
MIN_P_DUR_S = 0.040
MIN_ST_S = 0.080           # contract: T onset >= J + 80 ms
MAX_ST_S = 0.150
ST_FRACTION = 0.30         # ST segment = 30 % of (QT - QRS), clamped to [80, 150] ms
MIN_T_DUR_S = 0.100
T_PEAK_FRAC = 0.62         # T apex position inside its window (slow rise, faster fall)
TP_GAP_S = 0.040           # contract: T end < next P onset - 40 ms
PVC_PRE_GAP_S = 0.020      # isoelectric gap between the previous T end and a PVC's QRS onset
PVC_COUPLING = (0.55, 0.70)
PVC_QRS_S = (0.130, 0.160)
QUANTUM_DECIMALS = 3       # 1 uV

# Normal QRS template: (start, peak, end) as fractions of the QRS duration.
_Q_LOBE = (0.00, 0.17, 0.34)
_R_LOBE = (0.14, 0.44, 0.78)
_S_LOBE = (0.52, 0.76, 1.00)
_ST_RAMP_START = 0.52      # ST ramp starts with the S lobe (after the R apex)
_TINY_MV = 1e-3            # |amp| below this counts as "wave absent"

# PVC template (fractions of the PVC QRS duration): slurred initial lobe + tall wide R + terminal S.
_V_R1 = (0.00, 0.26, 0.55)
_V_R2 = (0.12, 0.52, 0.90)
_V_S = (0.66, 0.86, 1.00)
_V_ST_RAMP_START = 0.66


# ----------------------------------------------------------------------------- primitives
def _lobe(tt: np.ndarray, a: float, mu: float, b: float, kl: float, kr: float) -> np.ndarray:
    """Unit-height truncated Gaussian on the open window (a, b); exactly 0 elsewhere."""
    out = np.zeros_like(tt, dtype=float)
    inside = (tt > a) & (tt < b)
    if not inside.any():
        return out
    x = tt[inside]
    left = x < mu
    z = np.where(left, (x - mu) / (mu - a) * kl, (x - mu) / (b - mu) * kr)
    e = np.where(left, math.exp(-0.5 * kl * kl), math.exp(-0.5 * kr * kr))
    h = (np.exp(-0.5 * z * z) - e) / (1.0 - e)
    out[inside] = np.maximum(h, 0.0)
    return out


def _smootherstep(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return u * u * u * (u * (6.0 * u - 15.0) + 10.0)


def _window_idx(a: float, b: float, fs: int, n: int) -> np.ndarray:
    """Sample indices covering [a, b] (the strict-inside test is done by the callers)."""
    i0 = max(int(math.floor(a * fs)), 0)
    i1 = min(int(math.ceil(b * fs)), n - 1)
    if i1 < i0:
        return np.zeros(0, dtype=np.int64)
    return np.arange(i0, i1 + 1, dtype=np.int64)


def _add_lobe(y, fs, a, mu, b, amp, kl, kr):
    if amp == 0.0:
        return
    idx = _window_idx(a, b, fs, y.size)
    if idx.size:
        y[idx] += amp * _lobe(idx / fs, a, mu, b, kl, kr)


def _st_shape(tt, r0, j, t_on, t_end):
    """Unit ST component: ramp on (r0, j), exactly 1 on [j, t_on], decay on (t_on, t_end)."""
    out = np.zeros_like(tt, dtype=float)
    ramp = (tt > r0) & (tt < j)
    out[ramp] = _smootherstep((tt[ramp] - r0) / (j - r0))
    out[(tt >= j) & (tt <= t_on)] = 1.0
    dec = (tt > t_on) & (tt < t_end)
    out[dec] = 1.0 - _smootherstep((tt[dec] - t_on) / (t_end - t_on))
    return out


def _add_st(y, fs, level, r0, j, t_on, t_end):
    if level == 0.0:
        return
    idx = _window_idx(r0, t_end, fs, y.size)
    if idx.size:
        y[idx] += level * _st_shape(idx / fs, r0, j, t_on, t_end)


# ----------------------------------------------------------------------------- beat models
class _Beat:
    """Internal beat: fiducials plus the lobes needed to synthesise it."""

    __slots__ = ("kind", "slot", "p_on", "p_off", "qrs_on", "r_peak", "j", "t_on", "t_end",
                 "lobes", "st")

    def __init__(self, kind, slot):
        self.kind = kind
        self.slot = slot
        self.p_on = self.p_off = None
        self.lobes = []          # (a, mu, b, amp, kl, kr)
        self.st = None           # (level, r0, j, t_on, t_end)

    def start(self):
        return self.p_on if self.p_on is not None else self.qrs_on

    def fiducials(self) -> BeatFiducials:
        return BeatFiducials(kind=self.kind, p_on=self.p_on, p_off=self.p_off, qrs_on=self.qrs_on,
                             r_peak=self.r_peak, j=self.j, t_on=self.t_on, t_end=self.t_end)


def _qrs_template(q_amp, s_amp):
    """Return [(frac_start, frac_peak, frac_end, which, kl, kr)] for a normal QRS, plus R apex."""
    has_q = abs(q_amp) >= _TINY_MV
    has_s = abs(s_amp) >= _TINY_MV
    r_a, r_mu, r_b = _R_LOBE
    r_kl, r_kr = K_IN, K_IN
    if not has_q:                      # R must start the complex so QRS onset stays visible
        r_a, r_kl = 0.0, K_OUT
    if not has_s:                      # R must end the complex so J stays visible
        r_b, r_kr = 1.0, K_OUT
    out = [(*_Q_LOBE, "q", K_OUT, K_IN)] if has_q else []
    out.append((r_a, r_mu, r_b, "r", r_kl, r_kr))
    if has_s:
        out.append((*_S_LOBE, "s", K_IN, K_OUT))
    return out, r_mu


def _st_seg_s(qt, qrs):
    return min(max(ST_FRACTION * (qt - qrs), MIN_ST_S), MAX_ST_S)


def _normal_beat(slot, p_on, P) -> _Beat:
    b = _Beat("N", slot)
    pr, p_dur, qrs, qt = P["pr"], P["p_dur"], P["qrs"], P["qt"]
    b.p_on, b.p_off = p_on, p_on + p_dur
    b.lobes.append((b.p_on, p_on + 0.5 * p_dur, b.p_off, P["p_amp"], K_P, K_P))
    q0 = p_on + pr
    b.qrs_on, b.j = q0, q0 + qrs
    amps = {"q": P["q_amp"], "r": P["r_amp"], "s": P["s_amp"]}
    tmpl, r_mu = _qrs_template(P["q_amp"], P["s_amp"])
    for fa, fm, fb, w, kl, kr in tmpl:
        b.lobes.append((q0 + fa * qrs, q0 + fm * qrs, q0 + fb * qrs, amps[w], kl, kr))
    b.r_peak = q0 + r_mu * qrs     # only the R lobe is non-zero here, and the ST ramp starts later
    b.t_on = b.j + _st_seg_s(qt, qrs)
    b.t_end = q0 + qt
    t_dur = b.t_end - b.t_on
    b.lobes.append((b.t_on, b.t_on + T_PEAK_FRAC * t_dur, b.t_end, P["t_amp"], K_IN, K_T))
    if P["st"] != 0.0:
        b.st = (P["st"], q0 + _ST_RAMP_START * qrs, b.j, b.t_on, b.t_end)
    return b


def _pvc_beat(slot, qrs_on, dur, r_amp, t_amp, st_level, t_end) -> _Beat:
    b = _Beat("V", slot)
    b.qrs_on, b.j = qrs_on, qrs_on + dur
    sgn = 1.0 if r_amp >= 0 else -1.0
    for (fa, fm, fb), amp, kl, kr in (
            (_V_R1, 0.42 * r_amp, 2.0, K_IN),     # abrupt, slurred start (no P, no q)
            (_V_R2, r_amp, K_IN, K_IN),
            (_V_S, -0.14 * abs(r_amp) * sgn, K_IN, K_OUT)):
        b.lobes.append((qrs_on + fa * dur, qrs_on + fm * dur, qrs_on + fb * dur, amp, kl, kr))
    b.t_on = b.j + MIN_ST_S
    b.t_end = t_end
    t_dur = b.t_end - b.t_on
    # discordant T: opposite to the QRS, early apex (steep initial limb), broad
    b.lobes.append((b.t_on, b.t_on + 0.45 * t_dur, b.t_end, t_amp, K_IN, K_T))
    b.st = (st_level, qrs_on + _V_ST_RAMP_START * dur, b.j, b.t_on, b.t_end)
    # R apex of the summed lobes, located on a dense 0.1 ms grid (stored to 0.1 ms)
    tt = qrs_on + np.arange(int(round(dur * 10000)) + 1) / 10000.0
    yy = np.zeros_like(tt)
    for a, mu, bb, amp, kl, kr in b.lobes[:3]:
        yy += amp * _lobe(tt, a, mu, bb, kl, kr)
    b.r_peak = round(float(tt[int(np.argmax(sgn * yy))]), 4)
    return b


# ----------------------------------------------------------------------------- validation
def _resolved(params: StripParams) -> dict:
    """Validate params and return them in seconds. Raises ValueError with a short reason."""
    p = params
    if not (isinstance(p.fs, (int, np.integer)) and p.fs >= 250):
        raise ValueError(f"bad_fs: fs must be an integer >= 250 Hz, got {p.fs!r}")
    if not p.duration_s > 0:
        raise ValueError(f"bad_duration: duration_s must be > 0, got {p.duration_s}")
    if not 20.0 <= p.hr_bpm <= 250.0:
        raise ValueError(f"bad_hr: hr_bpm {p.hr_bpm} outside 20-250")
    for name in ("pr_ms", "p_dur_ms", "qrs_ms", "qt_ms"):
        if not getattr(p, name) > 0:
            raise ValueError(f"bad_{name}: must be > 0, got {getattr(p, name)}")
    for name in ("rr_jitter_ms", "noise_mv", "wander_mv", "wander_hz"):
        if getattr(p, name) < 0:
            raise ValueError(f"bad_{name}: must be >= 0, got {getattr(p, name)}")
    if p.first_p_on_s < 0:
        raise ValueError(f"bad_first_p_on: first_p_on_s must be >= 0, got {p.first_p_on_s}")
    if any((not isinstance(i, (int, np.integer))) or i < 0 for i in p.pvc_beats):
        raise ValueError(f"bad_pvc_beats: need non-negative ints, got {p.pvc_beats!r}")

    pr, qrs, qt = p.pr_ms / 1000.0, p.qrs_ms / 1000.0, p.qt_ms / 1000.0
    rr = 60.0 / p.hr_bpm
    if pr < MIN_P_DUR_S + MIN_PR_SEGMENT_S - 1e-12:
        raise ValueError(f"pr_too_short: pr_ms {p.pr_ms} < {1000 * (MIN_P_DUR_S + MIN_PR_SEGMENT_S):g}"
                         " (P wave + PR segment)")
    # P duration is cosmetic (never asked about): clamp it so a PR segment always exists.
    p_dur = min(p.p_dur_ms / 1000.0, pr - MIN_PR_SEGMENT_S)
    if p_dur < MIN_P_DUR_S - 1e-12:
        raise ValueError(f"p_too_short: P duration {1000 * p_dur:g} ms < {1000 * MIN_P_DUR_S:g}")
    if qrs < 0.040 or qrs > 0.200:
        raise ValueError(f"bad_qrs: qrs_ms {p.qrs_ms} outside 40-200")
    if qt - qrs < MIN_ST_S + MIN_T_DUR_S - 1e-12:
        raise ValueError(f"qt_short_for_qrs: qt_ms - qrs_ms = {p.qt_ms - p.qrs_ms:g} < "
                         f"{1000 * (MIN_ST_S + MIN_T_DUR_S):g} (80 ms ST + 100 ms T)")
    if pr + qt + TP_GAP_S >= rr:
        raise ValueError(f"tp_overlap: pr+qt+40 = {p.pr_ms + p.qt_ms + 40:g} ms >= RR "
                         f"{1000 * rr:.1f} ms at {p.hr_bpm:g} bpm (T end must precede next P - 40 ms)")
    return dict(rr=rr, pr=pr, p_dur=p_dur, qrs=qrs, qt=qt, p_amp=float(p.p_amp_mv),
                q_amp=float(p.q_amp_mv), r_amp=float(p.r_amp_mv), s_amp=float(p.s_amp_mv),
                t_amp=float(p.t_amp_mv), st=float(p.st_mv), jit=p.rr_jitter_ms / 1000.0)


def validate_params(params: StripParams) -> None:
    """Raise ValueError if generate(params) would reject the combination (cheap pre-check)."""
    generate(params)


# ----------------------------------------------------------------------------- generate
def _schedule(params: StripParams, P: dict, g_rr, g_pvc) -> list[_Beat]:
    rr0, dur = P["rr"], float(params.duration_s)
    n_slots = int(dur / (0.5 * rr0)) + 3
    if P["jit"] > 0:
        dev = np.clip(g_rr.normal(0.0, P["jit"], n_slots), -2.5 * P["jit"], 2.5 * P["jit"])
        rr = rr0 + dev
        if rr.min() < 0.5 * rr0:
            raise ValueError(f"jitter_too_large: rr_jitter_ms {params.rr_jitter_ms} vs RR {1000 * rr0:.0f} ms")
    else:
        rr = np.full(n_slots, rr0)
    p_sched = params.first_p_on_s + np.concatenate([[0.0], np.cumsum(rr)])   # n_slots + 1
    pvc = set(int(i) for i in params.pvc_beats)

    beats: list[_Beat] = []
    for k in range(n_slots):
        if p_sched[k] > dur:
            break
        if k not in pvc:
            b = _normal_beat(k, float(p_sched[k]), P)
            if beats and beats[-1].t_end >= b.p_on - TP_GAP_S:
                raise ValueError(f"tp_overlap: beat {k - 1} T end {beats[-1].t_end:.3f}s not < next "
                                 f"P onset - 40 ms ({b.p_on - TP_GAP_S:.3f}s)")
            beats.append(b)
            continue
        # ---- PVC at slot k: five draws per PVC in a fixed order (stream stays stable)
        u_c, u_d, u_r, u_t, u_q = g_pvc.random(5)
        rr_loc = float(rr[k - 1]) if k > 0 else rr0
        if beats:
            prev_on, prev_tend = beats[-1].qrs_on, beats[-1].t_end
        else:                                   # virtual sinus beat one RR before slot 0
            prev_on, prev_tend = float(p_sched[0]) + P["pr"] - rr0, -math.inf
        lo = max(PVC_COUPLING[0], (prev_tend + PVC_PRE_GAP_S - prev_on) / rr_loc)
        hi = PVC_COUPLING[1]
        if lo > hi:
            raise ValueError(f"pvc_no_room: beat {k} needs coupling >= {lo:.2f} x RR (> 0.70); "
                             "previous T wave is too long for this rate")
        coupling = lo + u_c * (hi - lo)
        qrs_on = prev_on + coupling * rr_loc
        d_lo = min(max(P["qrs"] + 0.010, PVC_QRS_S[0]), PVC_QRS_S[1])
        dur_v = round(d_lo + u_d * (PVC_QRS_S[1] - d_lo), 4)
        r_v = P["r_amp"] * (1.35 + 0.35 * u_r) if abs(P["r_amp"]) >= 0.3 else 1.4 + 0.4 * u_r
        sgn = 1.0 if r_v >= 0 else -1.0
        t_v = -sgn * min(max(0.30 * abs(r_v), 0.25), 0.60) * (0.9 + 0.2 * u_t)
        st_v = -sgn * 0.07 * abs(r_v)
        next_p = float(p_sched[k + 1])           # the sinus schedule is not reset by a PVC
        t_end_v = min(qrs_on + P["qt"] + 0.5 * (dur_v - P["qrs"]) + 0.020 + 0.020 * u_q,
                      next_p - TP_GAP_S - 0.005)
        if t_end_v - (qrs_on + dur_v + MIN_ST_S) < MIN_T_DUR_S:
            raise ValueError(f"pvc_no_room: beat {k} T wave would be < 100 ms before the next sinus P")
        beats.append(_pvc_beat(k, qrs_on, dur_v, r_v, t_v, st_v, t_end_v))
    return beats


def generate(params: StripParams) -> Signal:
    """Synthesise one strip. Raises ValueError (short reason first) for impossible combinations."""
    P = _resolved(params)
    fs = int(params.fs)
    dur = float(params.duration_s)
    n = int(round(dur * fs)) + 1
    t = np.arange(n) / fs

    g_rr, g_pvc, g_wander, g_noise = np.random.default_rng(params.seed).spawn(4)
    sched = _schedule(params, P, g_rr, g_pvc)
    # keep only beats that are fully inside the strip
    beats = [b for b in sched if b.start() >= 0.0 and b.t_end <= t[-1]]

    clean = np.zeros(n)
    for b in beats:
        for a, mu, bb, amp, kl, kr in b.lobes:
            _add_lobe(clean, fs, a, mu, bb, amp, kl, kr)
        if b.st is not None:
            _add_st(clean, fs, *b.st)

    phase = float(g_wander.uniform(0.0, 2.0 * math.pi))
    if params.wander_mv > 0:
        wander = params.wander_mv * np.sin(2.0 * math.pi * params.wander_hz * t + phase)
    else:
        wander = np.zeros(n)
    noise = g_noise.normal(0.0, params.noise_mv, n) if params.noise_mv > 0 else np.zeros(n)

    clean = np.round(clean, QUANTUM_DECIMALS) + 0.0      # +0.0 turns -0.0 into 0.0
    wander = np.round(wander, QUANTUM_DECIMALS) + 0.0
    mv = np.round(clean + wander + noise, QUANTUM_DECIMALS) + 0.0
    return Signal(params=params, t=t, clean_mv=clean, mv=mv, wander_mv=wander,
                  beats=[b.fiducials() for b in beats])


# ----------------------------------------------------------------------------- truth
def _r9(x: float) -> float:
    return float("nan") if x != x else round(float(x), 9)


def compute_truth(sig: Signal) -> Truth:
    """Measurements from the fiducials (ST from the clean signal, as the contract defines it)."""
    beats = sig.beats
    normal = [b for b in beats if b.kind == "N"]
    nan = float("nan")

    # RR: consecutive N-N pairs only. If a PVC separates every pair, fall back to N-N spans
    # divided by the number of sinus cycles they cover (exact under the full-compensatory model).
    adjacent, spans = [], []
    n_idx = [i for i, b in enumerate(beats) if b.kind == "N"]
    for i0, i1 in zip(n_idx, n_idx[1:]):
        d = (beats[i1].r_peak - beats[i0].r_peak) / (i1 - i0)
        (adjacent if i1 - i0 == 1 else spans).append(d)
    rrs = adjacent or spans
    rr_s = sum(rrs) / len(rrs) if rrs else nan
    rate = 60.0 / rr_s if rrs else nan

    def mean_ms(f):
        return 1000.0 * sum(f(b) for b in normal) / len(normal) if normal else nan

    pr = mean_ms(lambda b: b.qrs_on - b.p_on)
    qrs = mean_ms(lambda b: b.j - b.qrs_on)
    qt = mean_ms(lambda b: b.t_end - b.qrs_on)
    qtc = qt / math.sqrt(rr_s) if rrs and normal else nan

    st_vals = []
    t, y = sig.t, sig.clean_mv
    for b in normal:
        seg = (t >= b.p_off) & (t <= b.qrs_on)
        base = float(y[seg].mean()) if seg.any() else 0.0
        st_vals.append(float(np.interp(b.j + 0.060, t, y)) - base)
    st = sum(st_vals) / len(st_vals) if st_vals else nan

    dur = float(sig.params.duration_s)
    return Truth(rate_bpm=_r9(rate), rr_s=_r9(rr_s), pr_ms=_r9(pr), qrs_ms=_r9(qrs), qt_ms=_r9(qt),
                 qtc_ms=_r9(qtc), st_mv=_r9(st), pvc_count=sum(1 for b in beats if b.kind == "V"),
                 n_beats=sum(1 for b in beats if 0.0 <= b.qrs_on <= dur))
