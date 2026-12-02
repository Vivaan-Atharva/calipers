"""V1: an independent signal-processing delineator (NeuroKit2) re-measures the asked quantity.

Input is the DRAWN signal ``sig.mv`` (noise + wander included) at ``sig.params.fs``. Nothing
from the generator's fiducials is used to measure; they are only compared against afterwards
(``details["fiducial_err_ms"]``, informational).

Robustness for short strips (3 s at 50 mm/s can hold only 2-3 beats):
  * the strip is tiled 3x (left copy | original | right copy) with a 300 ms raised-cosine ramp
    on the outer copies so the junctions are continuous; only beats whose R peak lies in the
    middle (unaltered) copy are measured, and RR intervals that cross a junction are ignored;
  * R peaks: ``nk.ecg_findpeaks`` methods neurokit -> pantompkins1985 -> hamilton2002;
  * delineation: ``nk.ecg_delineate`` methods dwt -> cwt -> peak, first one that yields the
    fiducials the measure needs on at least one normal beat. ``details["method"]`` says which.
Medians over beats. PVCs (wide QRS, or premature + pause) are excluded from interval medians.

Agreement: |NK - answer| <= tolerance, except that for intervals with a measured systematic
NeuroKit bias (``NK_BIAS_MS``, calibrated on stub strips; see VALIDATION.md) the window is widened
on the bias side by |bias|, never beyond 1.5 x tolerance.
"""
from __future__ import annotations

import warnings

import numpy as np

from calipers.types import CheckResult

NAME = "v1_neurokit"
PEAK_METHODS = ("neurokit", "pantompkins1985", "hamilton2002")
DELINEATE_METHODS = ("dwt", "cwt", "peak")
MARGIN_CAP = 1.5          # never widen beyond 1.5 x the question tolerance
TILE_RAMP_S = 0.30
PVC_WIDTH_MS = 120.0      # QRS this wide (NK-measured) = ventricular beat
PREMATURE = 0.85          # RR_prev < 0.85 x reference RR
PAUSE = 1.15              # RR_next > 1.15 x reference RR

# Median NeuroKit bias (NK - truth, ms) per interval and delineation method, measured on 120
# random stub strips (truncated-Gaussian waves, noise 0-0.02 mV, wander 0-0.05 mV, 25 and 50 mm/s).
# Regenerate with ``calibrate_bias`` if the generator's wave shapes change.
# dwt measured: PR -10.0 (p05..p95 -19.5..-3.2), QRS -8.0 (-19.5..+13.1), QT -23.5 (-38.1..-10.2).
# Per fiducial: P onset +11.6 ms late, QRS onset +3.0, J -5.0, T end -20.4 ms early.
NK_BIAS_MS = {
    "dwt": {"pr": -10.0, "qrs": -8.0, "qt": -23.5},
    "cwt": {"pr": -12.0, "qrs": -10.0, "qt": -19.0},
    "peak": {"pr": 0.0, "qrs": 0.0, "qt": -30.0},   # peak has no QRS onset; only T end is used
}

_REQ = {  # fiducials (besides the R peak) a measure needs on normal beats
    "rate": (), "pvc": (), "r_amp": (),
    "pr": ("p_on", "r_on"), "pr_rule": ("p_on", "r_on"),
    "qrs": ("r_on", "r_off"), "qtc": ("r_on", "t_off"), "st": ("r_off",),
}
_KEYS = {"p_on": "ECG_P_Onsets", "p_pk": "ECG_P_Peaks", "p_off": "ECG_P_Offsets", "r_on": "ECG_R_Onsets",
         "r_off": "ECG_R_Offsets", "t_pk": "ECG_T_Peaks", "t_off": "ECG_T_Offsets"}
# search window (ms, relative to the R peak) and which candidate to keep
_WIN = {"p_on": (-480, -40, "last"), "p_pk": (-450, -20, "last"), "p_off": (-300, -5, "last"),
        "r_on": (-160, 0, "last"), "r_off": (0, 220, "first"), "t_pk": (60, 700, "first"),
        "t_off": (80, 800, "first")}
MIN_WAVE_MV = 0.025       # a delineated P/T must stand this far (and 4 noise SD) off its baseline


# ---------------------------------------------------------------------------------------------
def tile3(x: np.ndarray, fs: int, ramp_s: float = TILE_RAMP_S) -> np.ndarray:
    """[left copy | x | right copy]; outer copies are ramped so every junction is continuous."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    m = max(1, min(int(0.05 * fs), n // 4))
    delta = x[-m:].mean() - x[:m].mean()
    r = max(2, min(int(ramp_s * fs), n // 3))
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(r) / (r - 1))
    left = x.copy()
    left[n - r:] -= delta * ramp            # left copy ends at the level x starts with
    right = x.copy()
    right[:r] += delta * ramp[::-1]         # right copy starts at the level x ends with
    return np.concatenate([left, x, right])


def _find_rpeaks(xt: np.ndarray, fs: int):
    for meth in PEAK_METHODS:
        try:
            info = __import__("neurokit2").ecg_findpeaks(xt, sampling_rate=fs, method=meth)
            rp = np.unique(np.asarray(info.get("ECG_R_Peaks", []), dtype=int))
            if len(rp) >= 3:
                return rp, meth
        except Exception:
            continue
    return np.array([], dtype=int), None


def _refine_rpeaks(xt, rp, fs):
    """Snap each detected peak to the largest |deviation| within +-40 ms (detectors can sit on
    the upstroke); the reference level is the median of the surrounding 400 ms."""
    w = int(0.04 * fs)
    out = []
    for r in rp:
        a, b = max(0, r - w), min(len(xt), r + w + 1)
        lo, hi = max(0, r - int(0.2 * fs)), min(len(xt), r + int(0.2 * fs))
        ref = np.median(xt[lo:hi])
        out.append(a + int(np.argmax(np.abs(xt[a:b] - ref))))
    return np.unique(np.asarray(out, dtype=int))


def _pick(vals: np.ndarray, lo: float, hi: float, which: str) -> float:
    v = vals[(vals >= lo) & (vals <= hi)]
    if not len(v):
        return np.nan
    return float(v[-1] if which == "last" else v[0])


def _beats(xt, rp, waves, fs, n):
    """Per beat in the middle copy: sample indices (relative to the original strip) of the
    R peak and the delineated fiducials (NaN when missing), plus RR to neighbours."""
    arrs = {k: np.asarray([v for v in waves.get(key, []) if v == v], dtype=float) for k, key in _KEYS.items()}
    beats = []
    for i, r in enumerate(rp):
        if not (n <= r < 2 * n):
            continue
        b = {"r": float(r - n)}
        prev_r = rp[i - 1] if i > 0 else None
        next_r = rp[i + 1] if i + 1 < len(rp) else None
        for k, (lo, hi, which) in _WIN.items():
            lo_s, hi_s = r + lo * fs / 1e3, r + hi * fs / 1e3
            if k in ("p_on", "p_pk", "p_off") and prev_r is not None:
                lo_s = max(lo_s, prev_r + 0.15 * fs)
            if k in ("r_off", "t_pk", "t_off") and next_r is not None:
                hi_s = min(hi_s, next_r - 0.05 * fs)
            v = _pick(arrs[k], lo_s, hi_s, which) if len(arrs[k]) else np.nan
            b[k] = v - n if v == v else np.nan
        # RR to neighbours, only if the neighbour is in the same (middle) copy
        b["rr_prev"] = (r - prev_r) / fs if prev_r is not None and prev_r >= n else np.nan
        b["rr_next"] = (next_r - r) / fs if next_r is not None and next_r < 2 * n else np.nan
        beats.append(b)
    return beats


def _classify(beats, fs):
    """Mark each beat N or V. V = clearly wider than the strip's typical QRS, or premature and
    followed by a pause / lacking a P wave. Returns the reference (median) RR in seconds."""
    rrs = [b["rr_next"] for b in beats if b["rr_next"] == b["rr_next"]]
    ref = float(np.median(rrs)) if rrs else np.nan
    for b in beats:
        ok = b["r_off"] == b["r_off"] and b["r_on"] == b["r_on"]
        b["qrs_ms"] = (b["r_off"] - b["r_on"]) * 1e3 / fs if ok else np.nan
    widths = [b["qrs_ms"] for b in beats if b["qrs_ms"] == b["qrs_ms"]]
    wmed = float(np.median(widths)) if widths else np.nan
    for b in beats:
        w = b["qrs_ms"]
        wide = w == w and wmed == wmed and w >= PVC_WIDTH_MS and w >= wmed + 30.0
        premature = ref == ref and b["rr_prev"] == b["rr_prev"] and b["rr_prev"] < PREMATURE * ref
        pause = ref == ref and b["rr_next"] == b["rr_next"] and b["rr_next"] > PAUSE * ref
        no_p = b["p_on"] != b["p_on"]
        b["kind"] = "V" if (wide or (premature and (pause or no_p or b["rr_next"] != b["rr_next"]))) else "N"
    return ref


def _smooth(x, fs, win_s=0.010):
    k = max(1, int(round(win_s * fs)))
    return np.convolve(x, np.ones(k) / k, mode="same") if k > 1 else x


def _noise_sd(x):
    d = np.diff(x)
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)) if len(d) else 0.0


def _gate_waves(xs, beats, fs, noise):
    """Drop P (T) fiducials whose delineated wave does not stand off its own baseline: dwt can
    lock onto a flat PR segment when the PR interval is long. Gated fiducials become NaN so the
    next delineation method is tried."""
    thr = max(MIN_WAVE_MV, 4.0 * noise)
    w30 = int(0.03 * fs)
    for b in beats:
        if b["p_on"] == b["p_on"] and b["p_on"] < 0:
            b["p_on"] = b["p_off"] = b["p_pk"] = np.nan   # before the strip start
        if b["p_on"] == b["p_on"]:
            a = int(round(b["p_on"]))
            base = float(np.median(xs[max(0, a - w30): a + 1]))
            pk = b["p_pk"]
            if pk == pk and pk > a:
                amp = abs(xs[int(round(pk))] - base)
            else:
                e = int(round(b["p_off"])) if b["p_off"] == b["p_off"] and b["p_off"] > a else a + int(0.12 * fs)
                amp = float(np.max(np.abs(xs[a:max(e, a + 1)] - base)))
            b["p_amp"] = amp
            if amp < thr:
                b["p_on"] = b["p_off"] = b["p_pk"] = np.nan
        if b["t_off"] == b["t_off"] and b["t_off"] >= len(xs) - 1:
            b["t_off"] = b["t_pk"] = np.nan
        if b["t_off"] == b["t_off"]:
            e = int(round(b["t_off"]))
            base = float(np.median(xs[e: e + w30 + 1]))
            pk = b["t_pk"]
            if pk == pk and pk < e:
                amp = abs(xs[int(round(pk))] - base)
            else:
                amp = float(np.max(np.abs(xs[max(0, e - int(0.15 * fs)):e + 1] - base)))
            b["t_amp"] = amp
            if amp < thr:
                b["t_off"] = b["t_pk"] = np.nan


def _baseline(x, b, fs):
    """PR-segment level: median between P offset and QRS onset, else the 30 ms before QRS onset."""
    r_on = b.get("r_on", np.nan)
    if r_on != r_on:
        r_on = b["r"] - 0.06 * fs
    p_off = b.get("p_off", np.nan)
    if p_off == p_off and r_on - p_off >= 0.01 * fs:
        a, c = int(round(p_off)), int(round(r_on))
    else:
        a, c = int(round(r_on - 0.03 * fs)), int(round(r_on))
    a, c = max(0, a), min(len(x), max(c, a + 1))
    return float(np.median(x[a:c])) if c > a else np.nan


def _measure(x, beats, ref_rr, fs, measure):
    """Return (value in check units, per-beat values) or (None, reason)."""
    N = [b for b in beats if b["kind"] == "N"]
    ms = 1e3 / fs
    if measure == "rate":
        nn = [b["rr_next"] for i, b in enumerate(beats[:-1])
              if b["kind"] == "N" and beats[i + 1]["kind"] == "N" and b["rr_next"] == b["rr_next"]]
        if not nn:
            return None, "no_nn_interval"
        return 60.0 / float(np.median(nn)), nn
    if measure == "pvc":
        return int(sum(b["kind"] == "V" for b in beats)), [b["kind"] for b in beats]
    need = _REQ[measure]
    ok = [b for b in N if all(b[k] == b[k] for k in need)]
    if not ok:
        return None, "missing_fiducials"
    if measure in ("pr", "pr_rule"):
        vals = [(b["r_on"] - b["p_on"]) * ms for b in ok]
    elif measure == "qrs":
        vals = [(b["r_off"] - b["r_on"]) * ms for b in ok]
    elif measure == "qtc":
        if ref_rr != ref_rr:
            return None, "no_rr"
        vals = [(b["t_off"] - b["r_on"]) * ms / np.sqrt(ref_rr) for b in ok]
    elif measure == "st":
        vals = []
        for b in ok:
            j60 = int(round(b["r_off"] + 0.060 * fs))
            base = _baseline(x, b, fs)
            if 0 <= j60 < len(x) and base == base:
                vals.append(float(np.mean(x[max(0, j60 - 2): j60 + 3])) - base)
        if not vals:
            return None, "missing_fiducials"
    elif measure == "r_amp":
        vals = [float(x[int(b["r"])]) - _baseline(x, b, fs) for b in ok]
    else:
        return None, f"unknown_measure:{measure}"
    return float(np.median(vals)), vals


def _fiducial_errors(beats, sig, fs):
    """Median NK - generator error per fiducial (ms) over matched normal beats (informational)."""
    pairs = {"p_on": "p_on", "r_on": "qrs_on", "r_off": "j", "t_off": "t_end"}
    errs = {k: [] for k in pairs}
    for b in beats:
        if b["kind"] != "N":
            continue
        g = min(sig.beats, key=lambda gb: abs(gb.r_peak * fs - b["r"]), default=None)
        if g is None or abs(g.r_peak * fs - b["r"]) > 0.08 * fs or g.kind != "N":
            continue
        for k, gk in pairs.items():
            gv = getattr(g, gk)
            if b[k] == b[k] and gv is not None:
                errs[k].append(b[k] * 1e3 / fs - gv * 1e3)
    return {k: (round(float(np.median(v)), 1) if v else None) for k, v in errs.items()}


def nk_measure(x: np.ndarray, fs: int, measure: str, methods=DELINEATE_METHODS):
    """Run the NK pipeline on a strip and return a dict with value / method / beats / reason."""
    import neurokit2 as nk

    x = np.asarray(x, dtype=float)
    n = len(x)
    out = {"measure": measure, "value": None, "method": None, "peaks_method": None, "attempts": []}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np_err = np.seterr(all="ignore")
        try:
            xt = tile3(x, fs)
            rp, pm = _find_rpeaks(xt, fs)
            out["peaks_method"] = pm
            if pm is None:
                out["reason"] = "no_rpeaks"
                return out
            rp = _refine_rpeaks(xt, rp, fs)
            xs = _smooth(x, fs)
            noise = _noise_sd(xs)
            if not np.any((rp >= n) & (rp < 2 * n)):
                out["reason"] = "no_rpeaks"
                return out
            last = None
            for meth in methods:
                try:
                    _, waves = nk.ecg_delineate(xt, rp, sampling_rate=fs, method=meth)
                except Exception as e:
                    out["attempts"].append(f"{meth}:error:{type(e).__name__}")
                    continue
                beats = _beats(xt, rp, waves, fs, n)
                _gate_waves(xs, beats, fs, noise)
                ref = _classify(beats, fs)
                val, extra = _measure(x, beats, ref, fs, measure)
                if val is None:
                    out["attempts"].append(f"{meth}:{extra}")
                    last = (meth, beats, ref)
                    continue
                out.update(value=val, method=meth, beats=beats, per_beat=extra, ref_rr_s=ref)
                return out
            out["reason"] = "nk_failed"
            if last is not None:
                out["beats"] = last[1]
            return out
        finally:
            np.seterr(**np_err)


def _window(measure, tol, method, ref_rr):
    """Allowed (lo, hi) for NK - answer, in answer units, and the bias used."""
    b = 0.0
    tab = NK_BIAS_MS.get(method or "", {})
    if measure in ("pr", "qrs"):
        b = tab.get(measure, 0.0)
    elif measure == "qtc" and ref_rr and ref_rr == ref_rr:
        b = tab.get("qt", 0.0) / np.sqrt(ref_rr)
    lo = -min(tol + max(0.0, -b), MARGIN_CAP * tol)
    hi = min(tol + max(0.0, b), MARGIN_CAP * tol)
    return lo, hi, b


def nk_check(sig, truth, question, measure: str | None = None, gain_mm_mv: float | None = None) -> CheckResult:
    """V1. ``measure``: rate|pr|qrs|qtc|pr_rule|st|pvc|r_amp (default: from the question).
    ``gain_mm_mv`` converts a mm answer (F6 ST) to mV; default 10 mm/mV."""
    from calipers.validate.run import answer_value, jsonable, resolve_measure, to_answer_units

    m = resolve_measure(question, measure)
    if m is None:
        return CheckResult(NAME, False, "unknown_measure", {"family": getattr(question, "family", None)})
    fs = int(sig.params.fs)
    ans, tol = answer_value(question, m, gain_mm_mv)
    res = nk_measure(sig.mv, fs, m)
    det = {"measure": m, "method": res.get("method"), "peaks_method": res.get("peaks_method"),
           "attempts": res.get("attempts"), "answer": question.answer, "tolerance": tol}
    beats = res.get("beats") or []
    det["n_beats"] = len(beats)
    det["kinds"] = "".join(b["kind"] for b in beats)
    if beats:
        try:
            det["fiducial_err_ms"] = _fiducial_errors(beats, sig, fs)
        except Exception:
            pass
    if res.get("value") is None:
        det["why"] = res.get("reason")
        return CheckResult(NAME, False, "nk_failed", jsonable(det))
    val = res["value"]
    ref_rr = res.get("ref_rr_s")
    if m == "pvc":
        det["nk_value"] = val
        ok = int(val) == int(ans)
        return CheckResult(NAME, ok, "" if ok else "disagree:pvc", jsonable(det))
    if m == "pr_rule":
        b = NK_BIAS_MS.get(res["method"], {}).get("pr", 0.0)
        pr = val - b
        label = "yes" if pr > 200.0 else "no"
        det.update(nk_pr_ms=val, nk_pr_bias_corrected_ms=pr, nk_value=label)
        ok = label == ans
        return CheckResult(NAME, ok, "" if ok else "disagree:pr_rule", jsonable(det))
    lo, hi, b = _window(m, tol, res["method"], ref_rr)
    diff = val - ans
    det.update(nk_value=val, nk_value_answer_units=to_answer_units(question, m, val, gain_mm_mv),
               diff=diff, allowed=[lo, hi], bias=b)
    if m == "qtc":
        det["nk_rr_s"] = ref_rr
    ok = lo <= diff <= hi
    return CheckResult(NAME, ok, "" if ok else f"disagree:{m}", jsonable(det))


def calibrate_bias(signals, method: str = "dwt") -> dict:
    """Median and spread of NK - truth (ms) for PR, QRS and QT over generated signals whose
    ``beats`` hold exact fiducials. Used to fill NK_BIAS_MS; not called at validation time."""
    out = {"pr": [], "qrs": [], "qt": []}
    for sig in signals:
        fs = int(sig.params.fs)
        res = nk_measure(sig.mv, fs, "qrs", methods=(method,))
        for b in res.get("beats") or []:
            if b["kind"] != "N":
                continue
            g = min(sig.beats, key=lambda gb: abs(gb.r_peak * fs - b["r"]))
            if abs(g.r_peak * fs - b["r"]) > 0.08 * fs or g.kind != "N":
                continue
            ms = 1e3 / fs
            if b["p_on"] == b["p_on"] and b["r_on"] == b["r_on"]:
                out["pr"].append((b["r_on"] - b["p_on"]) * ms - (g.qrs_on - g.p_on) * 1e3)
            if b["r_on"] == b["r_on"] and b["r_off"] == b["r_off"]:
                out["qrs"].append((b["r_off"] - b["r_on"]) * ms - (g.j - g.qrs_on) * 1e3)
            if b["r_on"] == b["r_on"] and b["t_off"] == b["t_off"]:
                out["qt"].append((b["t_off"] - b["r_on"]) * ms - (g.t_end - g.qrs_on) * 1e3)
    return {k: {"median": float(np.median(v)) if v else None, "p05": float(np.percentile(v, 5)) if v else None,
                "p95": float(np.percentile(v, 95)) if v else None, "n": len(v)} for k, v in out.items()}
