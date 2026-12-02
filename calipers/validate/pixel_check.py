"""V2: the answer can be re-measured from the PIXELS of the rendered strip.

1. Trace extraction (image + RenderMeta only). Trace pixels are near-black; grid lines are
   pink/red, so "ink" = darkness of the brightest channel (max(R,G,B) < 215; the major grid
   #E0605A has max 224). Per pixel column inside the trace span: the connected run of ink rows
   (nearest the previous column's run), its ink-weighted centroid (sub-pixel), top and bottom.
   mv(t) = (y0 - y) / (gain * px_per_mm), t = t0 + (x - x0) / (speed * px_per_mm).
2. Sub-checks (all must pass; each reported in details):
   a  reconstruction vs sig.mv at the column times: RMS <= 0.25 mm on paper and correlation
      >= 0.98 after the best sub-pixel alignment (|dx| <= 1 px), no missing column in the trace
      span, trace not clipped at the paper edge.
   b  caliper re-measurement of the asked quantity from the reconstructed trace (R peaks,
      threshold crossings off a local isoelectric baseline, ST at J+60 vs PR segment, PVCs by
      width / prematurity), within the question tolerance.
   c  calibration pulse in the left margin: height = gain mm (+-0.3), width = 0.2 s x speed (+-0.3).
   d  visibility: P (for PR questions) / T (for QT questions) at least 0.5 mm tall on paper.
"""
from __future__ import annotations

import numpy as np

from calipers.types import CheckResult

NAME = "v2_pixels"
HEADER_MM = 8.0            # CONTRACT geometry: grid area starts 8 mm from the top
INK_MAX = 215.0            # max(R,G,B) below this is trace ink (grid >= 224)
RMS_MAX_MM = 0.25
CORR_MIN = 0.98
CAL_TOL_MM = 0.3
VISIBLE_MM = 0.5
MAX_SHIFT_PX = 1.0


# --------------------------------------------------------------------------------------------- extraction
def ink_map(img, trace_rgb=(0, 0, 0)) -> np.ndarray:
    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    mx = a.max(axis=2)
    dark = float(max(trace_rgb)) if trace_rgb else 0.0
    ink = np.clip((250.0 - mx) / max(250.0 - dark, 1.0), 0.0, 1.0)
    ink[mx >= INK_MAX] = 0.0
    return ink


def _runs(idx: np.ndarray, gap: int = 2):
    if not len(idx):
        return []
    cut = np.nonzero(np.diff(idx) > gap)[0]
    starts = np.r_[0, cut + 1]
    ends = np.r_[cut, len(idx) - 1]
    return [(idx[s], idx[e]) for s, e in zip(starts, ends)]


def extract_trace(img, meta) -> dict:
    """Per-column reconstruction of the trace from the image (meta supplies the scale only)."""
    ink = ink_map(img, getattr(meta, "trace_rgb", (0, 0, 0)))
    H, W = ink.shape
    ppm = float(meta.px_per_mm)
    top = int(round(HEADER_MM * ppm))
    x_end = meta.t_to_x(meta.trace_t1_s)
    c0, c1 = int(np.ceil(meta.x0_px)) + 1, min(W - 1, int(np.floor(x_end)) - 1)
    cols = np.arange(c0, c1 + 1)
    yc = np.full(len(cols), np.nan)
    ytop = np.full(len(cols), np.nan)
    ybot = np.full(len(cols), np.nan)
    mass = np.zeros(len(cols))
    edge = np.zeros(len(cols), dtype=bool)
    rows = np.arange(top, H, dtype=float)
    sub = ink[top:, :]
    prev = None
    for i, c in enumerate(cols):
        v = sub[:, c]
        idx = np.nonzero(v > 0.15)[0]
        if not len(idx):
            continue
        runs = _runs(idx)
        big = [r for r in runs if float(v[r[0]:r[1] + 1].sum()) >= 0.5]
        runs = big or runs
        if len(runs) > 1:
            if prev is None:
                runs.sort(key=lambda r: -float(v[r[0]:r[1] + 1].sum()))
            else:
                runs.sort(key=lambda r: abs((rows[r[0]] + rows[r[1]]) / 2 - prev))
        a, b = runs[0]
        w = v[a:b + 1]
        m = float(w.sum())
        yc[i] = float((rows[a:b + 1] * w).sum() / m)
        ytop[i], ybot[i] = rows[a], rows[b]
        mass[i] = m
        edge[i] = a == 0 or b == len(rows) - 1
        prev = yc[i]
    k = meta.gain_mm_mv * ppm
    t = meta.trace_t0_s + (cols - meta.x0_px) / (meta.speed_mm_s * ppm)
    missing = mass < 0.5
    flat = (~missing) & (ybot - ytop <= 4)
    thick = float(np.median(mass[flat])) if flat.any() else 2.0
    return {"cols": cols, "t": t, "y": yc, "top": ytop, "bot": ybot, "mass": mass, "missing": missing,
            "edge": edge, "mv": (meta.y0_px - yc) / k, "mv_hi": (meta.y0_px - ytop + thick / 2 - 0.5) / k,
            "mv_lo": (meta.y0_px - ybot - thick / 2 + 0.5) / k, "thick_px": thick, "grid_top": top, "H": H}


def _check_reconstruction(tr, meta, sig) -> dict:
    ppm = float(meta.px_per_mm)
    g = float(meta.gain_mm_mv)
    ok_cols = ~tr["missing"]
    out = {"n_cols": int(len(tr["cols"])), "missing_cols": int(tr["missing"].sum()),
           "edge_cols": int(tr["edge"].sum())}
    # clipping predicted from the signal itself: would the trace leave the grid area?
    y_exp = meta.mv_to_y(np.asarray(sig.mv))
    out["expected_out_of_grid"] = bool(np.any(y_exp < tr["grid_top"]) or np.any(y_exp > tr["H"] - 1))
    if ok_cols.sum() < 10:
        out.update(rms_mm=None, corr=None, ok=False)
        return out
    px_s = meta.speed_mm_s * ppm
    best = None
    # Per-column error = vertical distance from the ink centroid to the signal curve over the
    # part of the stroke that crosses that column (+-(0.5 px + half stroke width)): 0 when the
    # curve passes through the centroid (steep QRS slopes), the plain vertical error on flat parts.
    hw = 0.5 + 0.5 * tr["thick_px"]
    sub = np.linspace(-hw, hw, 13)
    yc = tr["mv"][ok_cols]
    for dx in np.arange(-MAX_SHIFT_PX, MAX_SHIFT_PX + 1e-9, 0.25):
        v = np.interp(tr["t"][ok_cols][:, None] + (dx + sub[None, :]) / px_s, sig.t, sig.mv)
        mid = v[:, 6]
        dy = float(np.clip(np.median(yc - mid), -1.0 / (g * ppm), 1.0 / (g * ppm)))
        r = (yc - dy) - np.clip(yc - dy, v.min(axis=1), v.max(axis=1))
        rms = float(np.sqrt(np.mean(r ** 2))) * g
        if best is None or rms < best[0]:
            best = (rms, dx, dy, np.clip(yc - dy, v.min(axis=1), v.max(axis=1)))
    rms, dx, dy, ref = best
    corr = float(np.corrcoef(yc, ref)[0, 1]) if np.std(ref) > 0 else 0.0
    out.update(rms_mm=rms, corr=corr, shift_px=float(dx), offset_mm=dy * g)
    out["ok"] = (rms <= RMS_MAX_MM and corr >= CORR_MIN and out["missing_cols"] == 0
                 and out["edge_cols"] == 0 and not out["expected_out_of_grid"])
    return out


# --------------------------------------------------------------------------------------------- calipers
def _smooth(y, k=3):
    return np.convolve(np.pad(y, k // 2, mode="edge"), np.ones(k) / k, mode="valid") if k > 1 else y


def _cross(r, i_in, i_out, lev):
    """Sub-sample position between neighbours i_in (|r|>=lev) and i_out (|r|<lev)."""
    a, b = abs(r[i_out]), abs(r[i_in])
    f = (lev - a) / (b - a) if b != a else 0.5
    return i_out + f * (i_in - i_out)


def _edge(r, start, step, thr, gap, lo, hi):
    """Walk from ``start`` in ``step`` direction while |r| > thr (gaps <= ``gap`` samples are
    bridged). Returns the last active index."""
    last = start
    i = start
    quiet = 0
    while lo <= i + step <= hi:
        i += step
        if abs(r[i]) > thr:
            last, quiet = i, 0
        else:
            quiet += 1
            if quiet > gap:
                break
    return last


def _extrap(r, last, step, thr, cap):
    """Two-point back-extrapolation of a wave edge: crossings of thr and 2*thr on the edge
    limb, extended linearly to zero. ``last`` is the outermost active index; step points outward."""
    out = last + step
    if not (0 <= out < len(r)):
        return float(last)
    t1 = _cross(r, last, out, thr)
    j = last
    while 0 <= j - step < len(r) and abs(r[j]) < 2 * thr:
        j -= step
    if abs(r[j]) >= 2 * thr and j != last:
        t2 = _cross(r, j, j + step, 2 * thr)
    else:
        t2 = t1
    d = float(np.clip(abs(t2 - t1), 0, cap))
    return t1 + step * d


def _find_qrs(a, curv, y, dt, ms):
    """QRS complexes as a reader finds them. Candidates are the steep deflections; "primary"
    ones are both steep and sharp (high curvature). A blunter candidate (wide PVC, tall T) is
    kept unless it sits in the 200 ms refractory period after a complex or recurs at the same
    delay after most primary complexes (that pattern is a T wave)."""
    act = np.nonzero(a > 0.2 * float(np.max(a)))[0]
    groups = []
    for i in act:
        if groups and i - groups[-1][1] <= ms(0.10) and i - groups[-1][0] <= ms(0.18):
            groups[-1][1] = i
        else:
            groups.append([i, i])
    if not groups:
        return []
    S = np.array([float(np.max(a[g0:g1 + 1])) for g0, g1 in groups])
    C = np.array([float(np.max(curv[max(0, g0 - ms(0.02)):g1 + ms(0.02) + 1])) for g0, g1 in groups])
    prim = (S >= 0.5 * S.max()) & (C >= 0.5 * C[S >= 0.5 * S.max()].max())
    strong = [g for g, p in zip(groups, prim) if p]
    weak = [g for g, p in zip(groups, prim) if not p]
    delays = []
    for g in weak:
        prev = [h for h in strong if h[1] < g[0]]
        delays.append((g[0] - prev[-1][1]) * dt if prev else None)
    known = [d for d in delays if d is not None]

    def exc(g):
        return float(np.ptp(y[max(0, g[0] - ms(0.04)):g[1] + ms(0.04) + 1]))

    e_strong = float(np.median([exc(g) for g in strong]))

    def t_like(g, d):
        if d is None or not known or exc(g) >= 0.7 * e_strong:   # as tall as a QRS: not a T
            return False
        return sum(1 for e in known if abs(e - d) < 0.04) >= max(2, 0.6 * len(strong))

    acc = list(strong)
    for g, d in sorted(zip(weak, delays), key=lambda z: z[0][0]):
        before = [h for h in acc if h[1] < g[0]]
        if before and (g[0] - max(h[1] for h in before)) * dt < 0.20:
            continue
        if t_like(g, d):
            continue
        acc.append(g)
    return sorted(acc)


def caliper_measure(tr, meta) -> dict:
    """Human-style caliper measurements on the reconstructed trace. Times in s, amplitudes mV."""
    t, y = tr["t"], tr["mv"].copy()
    good = ~np.isnan(y)
    if good.sum() < 10:
        return {"error": "no_trace"}
    y[~good] = np.interp(t[~good], t[good], y[good])
    dt = float(t[1] - t[0])
    n = len(y)
    ms = lambda s: max(1, int(round(s / dt)))  # noqa: E731
    ys = _smooth(y, 3)
    s = np.gradient(ys, dt)
    a = np.abs(s)
    curv = np.abs(np.gradient(np.gradient(_smooth(y, max(3, ms(0.012) | 1)), dt), dt))
    groups = _find_qrs(a, curv, y, dt, ms)
    if not groups:
        return {"error": "no_qrs"}
    # local isoelectric baseline: flattest 40 ms window in the late part of each gap
    wlen = ms(0.04)
    knots = []
    bounds = [0] + [g[1] for g in groups]
    for k, g in enumerate(groups + [[n + ms(0.015), n]]):
        lo = bounds[k] + (int(0.45 * (g[0] - bounds[k])) if k > 0 else 0)
        hi = g[0] - ms(0.015)
        if k == len(groups) and (n - bounds[k]) * dt < 0.3:
            continue
        if k == len(groups):
            lo = bounds[k] + int(0.55 * (n - bounds[k]))
            hi = n
        if hi - lo < wlen:
            continue
        tv = np.array([np.abs(np.diff(ys[j:j + wlen])).sum() for j in range(lo, hi - wlen + 1)])
        j = lo + int(np.argmin(tv))
        knots.append((j + wlen / 2, float(np.median(y[j:j + wlen]))))
    if not knots:
        return {"error": "no_baseline"}
    kx, ky = np.array(knots).T
    base = np.interp(np.arange(n), kx, ky)
    r = y - base
    noise = float(1.4826 * np.median(np.abs(np.diff(r) - np.median(np.diff(r)))) / np.sqrt(2))
    thr = max(0.18 / meta.gain_mm_mv, 3.0 * noise)   # 0.18 mm on paper, or 3 noise SD
    s_thr = max(4.0, 3.0 * noise * np.sqrt(2) / dt / np.sqrt(3))
    gap = ms(0.008)
    beats = []
    prev_end = 0
    for gi, g in enumerate(groups):
        a0, a1 = max(0, g[0] - ms(0.03)), min(n - 1, g[1] + ms(0.03))
        R = a0 + int(np.argmax(np.abs(r[a0:a1 + 1])))
        if 0 < R < n - 1:  # parabolic sub-sample R position
            d = r[R - 1] - 2 * r[R] + r[R + 1]
            Rf = R + (0.5 * (r[R - 1] - r[R + 1]) / d if d != 0 else 0.0)
        else:
            Rf = float(R)
        on_last = _edge(r, R, -1, thr, gap, max(prev_end, 0), n - 1)
        q_on = _extrap(r, on_last, -1, thr, ms(0.015))
        j_amp = _edge(r, R, +1, thr, gap, 0, n - 1)
        j_sl = R
        quiet = 0
        for i in range(R + 1, min(n, R + ms(0.25))):
            if abs(s[i]) < s_thr:
                quiet += 1
                if quiet >= max(2, ms(0.010)):
                    j_sl = i - quiet + 1
                    break
            else:
                quiet = 0
        # J: end of the deflection relative to the ST level (median 20-50 ms after the slope end)
        L = float(np.median(r[min(n - 1, j_sl + ms(0.02)):min(n, j_sl + ms(0.05)) + 1]))
        rj = r - L
        j_last = _edge(rj, R, +1, thr, gap, 0, min(n - 1, R + ms(0.25)))
        J = _extrap(rj, j_last, +1, thr, ms(0.015)) if j_last > R else float(j_sl)
        nxt = groups[gi + 1][0] - ms(0.03) if gi + 1 < len(groups) else n - 1
        b = {"r": Rf * dt + t[0], "r_i": R, "q_on": q_on, "j": J}
        # P wave: largest deflection 30-400 ms before QRS onset, after the previous beat's T
        p_lo, p_hi = int(max(prev_end, q_on - ms(0.40))), int(q_on - ms(0.03))
        b["p_on"] = b["p_off"] = None
        b["p_amp"] = 0.0
        if p_hi - p_lo > ms(0.02):
            pk = p_lo + int(np.argmax(np.abs(r[p_lo:p_hi + 1])))
            b["p_amp"] = float(abs(r[pk]))
            if abs(r[pk]) >= 2 * thr:
                pl = _edge(r, pk, -1, thr, gap, max(prev_end, 0), n - 1)
                pr_ = _edge(r, pk, +1, thr, gap, 0, int(q_on))
                b["p_on"] = _extrap(r, pl, -1, thr, ms(0.015))
                b["p_off"] = _extrap(r, pr_, +1, thr, ms(0.015))
        # T wave: largest deflection from J+80 ms to the next complex
        t_lo, t_hi = int(J + ms(0.08)), int(nxt)
        b["t_end"] = None
        b["t_amp"] = 0.0
        if t_hi - t_lo > ms(0.04):
            pk = t_lo + int(np.argmax(np.abs(r[t_lo:t_hi + 1])))
            b["t_amp"] = float(abs(r[pk]))
            if abs(r[pk]) >= 2 * thr:
                tl = _edge(r, pk, +1, thr, ms(0.02), 0, t_hi)
                if tl < t_hi:
                    b["t_end"] = _extrap(r, tl, +1, thr, ms(0.02))
        # ST at J+60 ms vs the PR segment (or the baseline just before QRS onset)
        j60 = J + 0.060 / dt
        if j60 < n - 1:
            st = float(np.interp(j60, np.arange(n), r))
            if b["p_off"] is not None and q_on - b["p_off"] >= ms(0.012):
                pr_seg = float(np.median(r[int(np.ceil(b["p_off"])):int(q_on) + 1]))
            else:
                pr_seg = float(np.median(r[max(0, int(q_on) - ms(0.02)):int(q_on) + 1]))
            b["st"] = st - pr_seg
        else:
            b["st"] = None
        w0, w1 = max(0, R - 2), min(n, R + 3)
        hi_mv = tr["mv_hi"][w0:w1]
        b["r_amp"] = float(np.nanmax(hi_mv - base[w0:w1])) if np.any(~np.isnan(hi_mv)) else float(r[R])
        b["qrs_s"] = (J - q_on) * dt
        beats.append(b)
        prev_end = int((b["t_end"] if b["t_end"] is not None else J + ms(0.1)))
    # rhythm and PVC classification
    for i, b in enumerate(beats):
        b["rr_prev"] = b["r"] - beats[i - 1]["r"] if i > 0 else None
        b["rr_next"] = beats[i + 1]["r"] - b["r"] if i + 1 < len(beats) else None
    rrs = [b["rr_next"] for b in beats if b["rr_next"] is not None]
    ref = float(np.median(rrs)) if rrs else None
    wmed = float(np.median([b["qrs_s"] for b in beats]))
    for b in beats:
        wide = b["qrs_s"] >= max(0.120, wmed + 0.040)
        prem = ref is not None and b["rr_prev"] is not None and b["rr_prev"] < 0.85 * ref
        pause = ref is not None and b["rr_next"] is not None and b["rr_next"] > 1.15 * ref
        no_p = b["p_on"] is None
        b["kind"] = "V" if (wide and (prem or no_p)) or (prem and (pause or no_p or b["rr_next"] is None)) else "N"
    N = [b for b in beats if b["kind"] == "N"]
    nn = [b["rr_next"] for i, b in enumerate(beats[:-1]) if b["kind"] == "N" and beats[i + 1]["kind"] == "N"]
    rr = float(np.median(nn)) if nn else None
    med = lambda v: float(np.median(v)) if v else None  # noqa: E731
    pr = med([(b["q_on"] - b["p_on"]) * dt * 1e3 for b in N if b["p_on"] is not None])
    qt = med([(b["t_end"] - b["q_on"]) * dt * 1e3 for b in N if b["t_end"] is not None])
    return {
        "n_beats": len(beats), "kinds": "".join(b["kind"] for b in beats),
        "rate": 60.0 / rr if rr else None, "rr_s": rr,
        "pr": pr, "pr_rule": (None if pr is None else ("yes" if pr > 200 else "no")),
        "qrs": med([b["qrs_s"] * 1e3 for b in N]),
        "qt_ms": qt, "qtc": (qt / np.sqrt(rr) if (qt is not None and rr) else None),
        "st": med([b["st"] for b in N if b["st"] is not None]),
        "r_amp": med([b["r_amp"] for b in N]),
        "pvc": int(sum(b["kind"] == "V" for b in beats)),
        "p_amp_mv": med([b["p_amp"] for b in N]), "t_amp_mv": med([b["t_amp"] for b in N]),
        "thr_mv": thr, "noise_mv": noise,
    }


# --------------------------------------------------------------------------------------------- cal pulse
def find_cal_pulse(img, meta) -> dict:
    """Locate the 1 mV x 0.2 s pulse in the left margin from ink alone; sizes in mm."""
    ink = ink_map(img, getattr(meta, "trace_rgb", (0, 0, 0)))
    ppm = float(meta.px_per_mm)
    top = int(round(HEADER_MM * ppm))
    reg = ink[top:, : max(1, int(np.floor(meta.x0_px)) - 1)]
    on = reg > 0.15
    tall = []
    for c in range(reg.shape[1]):
        idx = np.nonzero(on[:, c])[0]
        if len(idx) and max(b - a for a, b in _runs(idx)) >= 2.0 * ppm:
            tall.append(c)
    strokes = [list(range(a, b + 1)) for a, b in _runs(np.array(tall), gap=1)] if tall else []
    if len(strokes) < 2:
        return {"found": False}
    left, right = strokes[0], strokes[-1]
    xc = lambda cs: float(np.average(cs, weights=[reg[:, c].sum() for c in cs]))  # noqa: E731
    xr, xf = xc(left), xc(right)
    inner = [c for c in range(int(np.ceil(xr)) + 3, int(np.floor(xf)) - 2)]
    outer = [c for c in range(reg.shape[1]) if c < left[0] - 2 or c > right[-1] + 2]
    rows = np.arange(reg.shape[0], dtype=float)

    def level(cs):
        ys = []
        for c in cs:
            v = reg[:, c]
            if v.sum() > 0.5:
                ys.append(float((rows * v).sum() / v.sum()))
        return float(np.median(ys)) if ys else None

    y_top = level(inner)
    y_base = level(outer)
    if y_base is None:  # no baseline legs: bottom of the vertical strokes
        idx = np.nonzero(on[:, left[len(left) // 2]])[0]
        y_base = float(idx.max()) - 0.5 if len(idx) else None
    if y_top is None or y_base is None:
        return {"found": False}
    return {"found": True, "height_mm": (y_base - y_top) / ppm, "width_mm": (xf - xr) / ppm,
            "x_rise_px": xr + 0, "x_fall_px": xf, "y_top_px": y_top + top, "y_base_px": y_base + top}


# --------------------------------------------------------------------------------------------- check
def pixel_check(img, meta, sig, truth, question, measure: str | None = None) -> CheckResult:
    from calipers.validate.run import answer_value, jsonable, resolve_measure, to_answer_units

    m = resolve_measure(question, measure)
    det = {"measure": m}
    tr = extract_trace(img, meta)
    a = _check_reconstruction(tr, meta, sig)
    det["a_reconstruction"] = a
    cal = find_cal_pulse(img, meta)
    want_h, want_w = float(meta.gain_mm_mv), 0.2 * float(meta.speed_mm_s)
    cal["ok"] = bool(cal.get("found") and abs(cal["height_mm"] - want_h) <= CAL_TOL_MM
                     and abs(cal["width_mm"] - want_w) <= CAL_TOL_MM)
    cal.update(expected_height_mm=want_h, expected_width_mm=want_w)
    det["c_cal_pulse"] = cal
    meas = caliper_measure(tr, meta)
    bres = {"ok": False}
    dres = {"ok": True}
    if m is None:
        bres["why"] = "unknown_measure"
    elif "error" in meas:
        bres["why"] = meas["error"]
    else:
        ans, tol = answer_value(question, m, meta.gain_mm_mv)
        val = meas.get(m)
        bres.update(px_value=val, px_value_answer_units=to_answer_units(question, m, val, meta.gain_mm_mv),
                    answer=question.answer, tolerance=tol, kinds=meas["kinds"], n_beats=meas["n_beats"])
        if val is None:
            bres["why"] = "not_measurable"
        elif m in ("pvc", "pr_rule"):
            bres["ok"] = val == ans
        else:
            bres["diff"] = val - ans
            bres["ok"] = abs(val - ans) <= tol
        g = float(meta.gain_mm_mv)
        if m in ("pr", "pr_rule"):
            dres = {"wave": "P", "height_mm": (meas["p_amp_mv"] or 0.0) * g}
        elif m == "qtc":
            dres = {"wave": "T", "height_mm": (meas["t_amp_mv"] or 0.0) * g}
        if "height_mm" in dres:
            dres["ok"] = dres["height_mm"] >= VISIBLE_MM
    det["b_remeasure"] = bres
    det["d_visibility"] = dres
    det["caliper"] = {k: v for k, v in meas.items() if k not in ("error",)} if "error" not in meas else meas
    if a.get("missing_cols") or a.get("edge_cols") or a.get("expected_out_of_grid"):
        reason = "trace_missing_or_clipped"
    elif not a.get("ok"):
        reason = "reconstruction_mismatch"
    elif not cal["ok"]:
        reason = "cal_pulse_mismatch"
    elif not bres["ok"]:
        reason = f"disagree:{m}"
    elif not dres["ok"]:
        reason = f"not_visible:{dres.get('wave')}"
    else:
        reason = ""
    return CheckResult(NAME, reason == "", reason, jsonable(det))
