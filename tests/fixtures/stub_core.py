"""STUB generator + renderer -- FOR VALIDATOR TESTS ONLY. NOT the real Calipers factory.

This file is a deliberately simple stand-in for ``calipers/gen/signal.py`` and
``calipers/gen/render.py`` so that ``calipers/validate`` can be developed and tested before
the real modules exist. It follows CONTRACT.md (types, paper geometry, header text, wave
supports) but makes no attempt at realism or byte-compatibility with the real renderer.
Never import it from package code.

Signal: every wave is a Gaussian truncated at +-3 sigma and shifted so it is exactly 0 outside
its support (SPEC section 5), so the fiducials in ``BeatFiducials`` are exact by construction.
Renderer: 9 px/mm, 1530 x 522 px, 8 mm header, 15 mm left margin with a 1 mV x 0.2 s pulse,
150 mm of trace, grid #F4B6B0 / #E0605A, anti-aliased ~2 px black trace (4x supersampling).
"""
from __future__ import annotations

import os
from dataclasses import replace

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from calipers.types import BeatFiducials, RenderMeta, Signal, StripParams, Truth

# ---------------------------------------------------------------------------------------------
# signal
# ---------------------------------------------------------------------------------------------
_E3 = np.exp(-4.5)


def _tg(t: np.ndarray, mu: float, sigma: float, amp: float) -> np.ndarray:
    """Gaussian truncated at mu +- 3 sigma, offset so it is exactly 0 at and outside the edges."""
    u = (t - mu) / sigma
    g = (np.exp(-0.5 * u * u) - _E3) / (1.0 - _E3)
    g[np.abs(u) >= 3.0] = 0.0
    return amp * g


def _atg(t: np.ndarray, mu: float, s_rise: float, s_fall: float, amp: float) -> np.ndarray:
    """Asymmetric truncated Gaussian (rise sigma before mu, fall sigma after)."""
    s = np.where(t < mu, s_rise, s_fall)
    u = (t - mu) / s
    g = (np.exp(-0.5 * u * u) - _E3) / (1.0 - _E3)
    g[np.abs(u) >= 3.0] = 0.0
    return amp * g


def _cos_ramp(t: np.ndarray, a: float, b: float) -> np.ndarray:
    """0 before a, 1 after b, raised-cosine in between."""
    x = np.clip((t - a) / max(b - a, 1e-9), 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * x)


def _normal_beat(t, p_on, p: StripParams):
    pr, qrs, qt, pdur = p.pr_ms / 1e3, p.qrs_ms / 1e3, p.qt_ms / 1e3, p.p_dur_ms / 1e3
    qrs_on = p_on + pr
    j = qrs_on + qrs
    t_end = qrs_on + qt
    t_on = j + max(0.080, 0.30 * (t_end - j))
    y = _tg(t, p_on + pdur / 2, pdur / 6, p.p_amp_mv)
    # Q, R, S: supports [0, .42], [.18, .72], [.58, 1.0] of the QRS duration
    sq, sr, ss = 0.07 * qrs, 0.09 * qrs, 0.07 * qrs
    mu_r = qrs_on + 0.45 * qrs
    if p.q_amp_mv != 0:
        y = y + _tg(t, qrs_on + 3 * sq, sq, p.q_amp_mv)
    y = y + _tg(t, mu_r, sr, p.r_amp_mv)
    if p.s_amp_mv != 0:
        y = y + _tg(t, j - 3 * ss, ss, p.s_amp_mv)
    L = t_end - t_on
    mu_t = t_on + 0.6 * L
    y = y + _atg(t, mu_t, 0.6 * L / 3, 0.4 * L / 3, p.t_amp_mv)
    if p.st_mv != 0:
        # level shift: 0 at the R peak -> st at J, flat to T onset, fades to 0 at T end
        y = y + p.st_mv * (_cos_ramp(t, mu_r, j) * (t <= t_on) + (t > t_on) * (1 - _cos_ramp(t, t_on, t_end)))
    q_start = qrs_on if p.q_amp_mv != 0 else mu_r - 3 * sr
    j_end = j if p.s_amp_mv != 0 else mu_r + 3 * sr
    fid = BeatFiducials("N", p_on, p_on + pdur, q_start, mu_r, j_end, t_on, t_end)
    return y, fid


def _pvc_beat(t, qrs_on, p: StripParams, rng, max_t_end):
    d = float(rng.uniform(0.135, 0.155))
    j = qrs_on + d
    amp = 1.0 + 0.4 * float(rng.uniform())
    y = _tg(t, qrs_on + d / 2, d / 6, amp)
    t_on = j + 0.080
    t_end = min(qrs_on + 0.44, max_t_end)
    if t_end - t_on < 0.12:
        raise ValueError("stub: no room for PVC T wave")
    L = t_end - t_on
    y = y + _atg(t, t_on + 0.55 * L, 0.55 * L / 3, 0.45 * L / 3, -0.45)
    return y, BeatFiducials("V", None, None, qrs_on, qrs_on + d / 2, j, t_on, t_end)


def stub_generate(params: StripParams, coupling: float | None = None) -> Signal:
    """Stand-in for gen.signal.generate. Raises ValueError on contract-constraint violations."""
    p = params
    rng = np.random.default_rng(p.seed)
    fs = int(p.fs)
    D = float(p.duration_s)
    n = int(round(D * fs)) + 1
    t = np.arange(n) / fs
    rr = 60.0 / p.hr_bpm
    clean = np.zeros(n)
    beats: list[BeatFiducials] = []
    p_on = p.first_p_on_s
    k = 0
    prev_qrs_on = None
    while True:
        qrs_on_sched = p_on + p.pr_ms / 1e3
        if k in p.pvc_beats and prev_qrs_on is not None:
            c = coupling if coupling is not None else float(rng.uniform(0.55, 0.70))
            q_on = prev_qrs_on + c * rr
            next_p_on = p_on + rr
            y, fid = _pvc_beat(t, q_on, p, rng, next_p_on - 0.045)
        else:
            y, fid = _normal_beat(t, p_on, p)
        if fid.t_end > D - 0.02:
            break
        if beats and (fid.p_on if fid.p_on is not None else fid.qrs_on) < beats[-1].t_end + 0.040:
            raise ValueError("stub: T end must precede next onset by 40 ms")
        clean += y
        beats.append(fid)
        # the sinus schedule is unchanged by a PVC (full compensatory pause)
        prev_qrs_on = fid.qrs_on if fid.kind == "N" else qrs_on_sched
        jitter = float(rng.normal(0, p.rr_jitter_ms / 1e3)) if p.rr_jitter_ms > 0 else 0.0
        p_on = p_on + rr + jitter
        k += 1
    wander = np.zeros(n)
    if p.wander_mv > 0:
        wander = p.wander_mv * np.sin(2 * np.pi * p.wander_hz * t + float(rng.uniform(0, 2 * np.pi)))
    noise = rng.normal(0, p.noise_mv, n) if p.noise_mv > 0 else np.zeros(n)
    return Signal(params=p, t=t, clean_mv=clean, mv=clean + wander + noise, wander_mv=wander, beats=beats)


def stub_truth(sig: Signal) -> Truth:
    """Stand-in for gen.signal.compute_truth: from fiducials only."""
    fs = sig.params.fs
    D = sig.params.duration_s
    bs = [b for b in sig.beats if 0 <= b.qrs_on <= D]
    nb = [b for b in bs if b.kind == "N"]
    rrs = [b2.r_peak - b1.r_peak for b1, b2 in zip(bs[:-1], bs[1:]) if b1.kind == "N" and b2.kind == "N"]
    rr = float(np.mean(rrs)) if rrs else float("nan")
    st = []
    for b in nb:
        i0, i1 = int(round(b.p_off * fs)), int(round(b.qrs_on * fs))
        base = float(np.mean(sig.clean_mv[i0:i1 + 1]))
        st.append(float(sig.clean_mv[int(round((b.j + 0.060) * fs))]) - base)
    qt = float(np.mean([(b.t_end - b.qrs_on) * 1e3 for b in nb]))
    return Truth(
        rate_bpm=60.0 / rr, rr_s=rr,
        pr_ms=float(np.mean([(b.qrs_on - b.p_on) * 1e3 for b in nb])),
        qrs_ms=float(np.mean([(b.j - b.qrs_on) * 1e3 for b in nb])),
        qt_ms=qt, qtc_ms=qt / np.sqrt(rr), st_mv=float(np.mean(st)),
        pvc_count=sum(b.kind == "V" for b in bs), n_beats=len(bs))


# ---------------------------------------------------------------------------------------------
# renderer
# ---------------------------------------------------------------------------------------------
PX_PER_MM = 9.0
HEADER_MM, GRID_MM = 8.0, 50.0
LEFT_MM, TRACE_MM, RIGHT_MM = 15.0, 150.0, 5.0
W = int((LEFT_MM + TRACE_MM + RIGHT_MM) * PX_PER_MM)   # 1530
H = int((HEADER_MM + GRID_MM) * PX_PER_MM)             # 522
MINOR = (0xF4, 0xB6, 0xB0)
MAJOR = (0xE0, 0x60, 0x5A)


def _font(size: int):
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (os.path.join(here, "..", "..", "calipers", "gen", "fonts", "DejaVuSans.ttf"),
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size=size)


def stub_render(sig: Signal, speed_mm_s: float = 25, gain_mm_mv: float = 10, style: int = 0, *,
                header_text: str | None = None, y0_px: float | None = None,
                clip_to_grid: bool = True, ss: int = 4):
    """Stand-in for gen.render.render. Extra keyword args exist only to build negative tests:
    ``header_text`` overrides the printed text (meta keeps the true speed/gain), ``y0_px`` forces
    the baseline (to push the trace off the paper)."""
    ppm = PX_PER_MM
    top = HEADER_MM * ppm
    bg = (255, 255, 255) if style != 1 else (255, 247, 246)
    a = np.empty((H, W, 3), dtype=np.float32)
    a[:] = bg
    y_start = 0 if style == 2 else int(top)
    for i, x in enumerate(range(0, W, int(ppm))):
        a[y_start:, x] = MAJOR if i % 5 == 0 else MINOR
    for i, y in enumerate(range(int(top), H, int(ppm))):
        a[y, :] = MAJOR if i % 5 == 0 else MINOR
    if style == 2:
        for i, y in enumerate(range(int(top) - int(ppm), -1, -int(ppm))):
            a[y, :] = MAJOR if (i + 1) % 5 == 0 else MINOR
    # re-draw major columns over the horizontal minor lines
    for x in range(0, W, int(5 * ppm)):
        a[y_start:, x] = MAJOR

    k = gain_mm_mv * ppm
    t0 = float(sig.t[0])
    t1 = t0 + TRACE_MM / speed_mm_s
    if y0_px is None:
        lo = min(float(sig.mv.min()), 0.0)
        hi = max(float(sig.mv.max()), 1.0)
        y0_px = round((top + H) / 2 + (hi + lo) / 2 * k)
    x0 = LEFT_MM * ppm
    sel = (sig.t >= t0 - 1e-9) & (sig.t <= t1 + 1e-9)
    xs = x0 + (sig.t[sel] - t0) * speed_mm_s * ppm
    ys = y0_px - sig.mv[sel] * k
    thick = {0: 2.0, 1: 2.4, 2: 1.8}.get(style, 2.0)

    mask = Image.new("L", (W * ss, H * ss), 0)
    d = ImageDraw.Draw(mask)
    off = (ss - 1) / 2.0  # integer pixel coordinate = pixel centre after reduce()

    def hs(xv, yv):
        return [(ss * float(u) + off, ss * float(v) + off) for u, v in zip(xv, yv)]

    d.line(hs(xs, ys), fill=255, width=int(round(thick * ss)), joint="curve")
    xr = 3.0 * ppm
    xf = xr + 0.2 * speed_mm_s * ppm
    yt = y0_px - 1.0 * k
    cal = [(1.0 * ppm, y0_px), (xr, y0_px), (xr, yt), (xf, yt), (xf, y0_px), (14.0 * ppm, y0_px)]
    d.line(hs([c[0] for c in cal], [c[1] for c in cal]), fill=255, width=int(round(thick * ss)), joint="curve")
    m = np.asarray(mask.reduce(ss), dtype=np.float32) / 255.0
    if clip_to_grid:
        m[: int(top)] = 0.0
    trace_rgb = (0, 0, 0)
    a = a * (1 - m[..., None]) + np.array(trace_rgb, np.float32) * m[..., None]
    img = Image.fromarray(np.clip(np.rint(a), 0, 255).astype(np.uint8), "RGB")

    text = header_text if header_text is not None else f"Lead II   {speed_mm_s:g} mm/s   {gain_mm_mv:g} mm/mV"
    font = _font(36)
    dr = ImageDraw.Draw(img)
    pos = (2.0 * ppm, 1.6 * ppm)
    dr.text(pos, text, fill=(25, 25, 25), font=font)
    hb = tuple(int(v) for v in dr.textbbox(pos, text, font=font))

    meta = RenderMeta(
        width_px=W, height_px=H, px_per_mm=ppm, speed_mm_s=float(speed_mm_s), gain_mm_mv=float(gain_mm_mv),
        x0_px=x0, y0_px=float(y0_px), trace_t0_s=t0, trace_t1_s=t1,
        cal_pulse_bbox_px=(int(round(xr)), int(round(yt)), int(round(xf)), int(round(y0_px))),
        header_text=text, header_bbox_px=hb, style=style, trace_rgb=trace_rgb)
    return img, meta


def stub_params(**kw) -> StripParams:
    """StripParams with stub-friendly defaults; duration follows the speed if given."""
    speed = kw.pop("speed_mm_s", 25)
    kw.setdefault("duration_s", 150.0 / speed)
    kw.setdefault("seed", 1)
    return replace(StripParams(seed=kw["seed"]), **kw)
