"""Candidate A: render a Signal as a lead-II rhythm strip on standard ECG paper.

Geometry (CONTRACT.md): 9 px/mm, 1530 x 522 px; 8 mm header band, 50 mm grid area;
15 mm left margin with the 1 mV x 0.2 s calibration pulse, 150 mm trace, 5 mm right margin.

Pixel convention: integer coordinates are pixel centres, so the 1 mm grid line at x = 9*m mm
is pixel column 9*m, and RenderMeta.t_to_x / mv_to_y give the exact centre line of the stroke.

The trace is rasterised analytically: for every pixel near the polyline we take the exact
distance d to the nearest segment and set coverage = clip(w/2 + 0.5 - d, 0, 1) (a box-filtered
round-capped stroke of width w). Only + - * / and sqrt (IEEE correctly rounded) touch signal
values, so equal inputs give equal pixels on any platform. Fonts come only from the vendored
calipers/gen/fonts directory.
"""
from __future__ import annotations

import io
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from calipers.types import RenderMeta, Signal

# ----------------------------------------------------------------------------- geometry
PX_PER_MM = 9.0
WIDTH_MM, HEIGHT_MM = 170, 58
HEADER_MM, LEFT_MM, TRACE_MM, RIGHT_MM, GRID_MM = 8, 15, 150, 5, 50
WIDTH_PX = int(WIDTH_MM * PX_PER_MM)           # 1530
HEIGHT_PX = int(HEIGHT_MM * PX_PER_MM)         # 522
GRID_TOP_PX = int(HEADER_MM * PX_PER_MM)       # 72: first row of the grid area (a 5 mm line)
X0_PX = LEFT_MM * PX_PER_MM                    # 135.0: trace time 0
MINOR_RGB = (0xF4, 0xB6, 0xB0)
MAJOR_RGB = (0xE0, 0x60, 0x5A)

CAL_RISE_MM = 3.0         # calibration pulse: lead-in from 1 mm, step up at 3 mm
CAL_LEAD_IN_MM = 1.0
CAL_LEAD_OUT_MM = 2.0
CAL_MAX_END_MM = 14.0     # keep a gap before the trace starts at 15 mm
EDGE_GAP_PX = 1.0         # stroke must stay this far inside the grid area

STYLES = {
    0: dict(bg=(255, 255, 255), trace=(0, 0, 0), width=2.0, text=(20, 20, 20),
            font="DejaVuSans.ttf", font_px=30, grid_in_header=False),
    1: dict(bg=(255, 246, 244), trace=(12, 14, 30), width=2.4, text=(30, 24, 24),
            font="DejaVuSans-Bold.ttf", font_px=28, grid_in_header=False),
    2: dict(bg=(255, 251, 249), trace=(36, 34, 34), width=1.8, text=(45, 45, 45),
            font="DejaVuSansMono.ttf", font_px=29, grid_in_header=False),
}

_MAX_SEG_PX = 1.0         # polyline segments are split to at most this length before rasterising


def _font_dir() -> Path:
    import calipers.gen
    return Path(calipers.gen.__file__).resolve().parent / "fonts"


@lru_cache(maxsize=8)
def _font(name: str, size: int) -> ImageFont.FreeTypeFont:
    path = _font_dir() / name
    if not path.is_file():
        raise FileNotFoundError(f"vendored font missing: {path}")
    return ImageFont.truetype(str(path), size)


def header_text(speed_mm_s: float, gain_mm_mv: float) -> str:
    return f"Lead II   {speed_mm_s:g} mm/s   {gain_mm_mv:g} mm/mV"


# ----------------------------------------------------------------------------- paper
@lru_cache(maxsize=8)
def _paper(style: int) -> bytes:
    """Background + grid for one style, as raw RGB bytes (cached; grids never change)."""
    st = STYLES[style]
    a = np.empty((HEIGHT_PX, WIDTH_PX, 3), dtype=np.uint8)
    a[:] = st["bg"]
    y_first = 0 if st["grid_in_header"] else GRID_TOP_PX
    rows = np.arange(HEIGHT_PX)
    cols = np.arange(WIDTH_PX)
    step = int(PX_PER_MM)
    rel = rows - GRID_TOP_PX                      # lattice anchored at the grid-area top
    minor_r = rows[(rel % step == 0) & (rows >= y_first)]
    major_r = rows[(rel % (5 * step) == 0) & (rows >= y_first)]
    minor_c = cols[cols % step == 0]
    major_c = cols[cols % (5 * step) == 0]
    a[minor_r, :] = MINOR_RGB
    a[y_first:, minor_c] = MINOR_RGB
    a[major_r, :] = MAJOR_RGB
    a[y_first:, major_c] = MAJOR_RGB
    return a.tobytes()


# ----------------------------------------------------------------------------- stroke raster
def _segments(xs: np.ndarray, ys: np.ndarray):
    """Split a polyline into straight pieces no longer than _MAX_SEG_PX (vertices unchanged)."""
    dx, dy = np.diff(xs), np.diff(ys)
    length = np.sqrt(dx * dx + dy * dy)
    nsub = np.maximum(1, np.ceil(length / _MAX_SEG_PX).astype(np.int64))
    seg = np.repeat(np.arange(dx.size), nsub)
    k = np.arange(seg.size) - np.repeat(np.cumsum(nsub) - nsub, nsub)
    f0 = k / nsub[seg]
    f1 = (k + 1) / nsub[seg]
    ax, ay = xs[seg] + dx[seg] * f0, ys[seg] + dy[seg] * f0
    bx, by = xs[seg] + dx[seg] * f1, ys[seg] + dy[seg] * f1
    last = k == nsub[seg] - 1                     # make the piece ends land exactly on vertices
    bx[last], by[last] = xs[seg[last] + 1], ys[seg[last] + 1]
    return ax, ay, bx, by


def _stroke_coverage(polylines, width: float, h: int, w: int) -> np.ndarray:
    """Anti-aliased coverage (0..1, shape h x w) of round-capped polylines of the given width."""
    parts = [_segments(np.asarray(x, float), np.asarray(y, float)) for x, y in polylines]
    ax, ay, bx, by = (np.concatenate([p[i] for p in parts]) for i in range(4))
    r = width / 2.0 + 0.5
    kbox = int(math.ceil(2.0 * r + _MAX_SEG_PX)) + 2
    x_lo = np.floor(np.minimum(ax, bx) - r).astype(np.int64)
    y_lo = np.floor(np.minimum(ay, by) - r).astype(np.int64)
    off = np.arange(kbox)
    px = x_lo[:, None, None] + off[None, None, :]          # (nseg, 1, k)
    py = y_lo[:, None, None] + off[None, :, None]          # (nseg, k, 1)
    sx, sy = (bx - ax)[:, None, None], (by - ay)[:, None, None]
    l2 = sx * sx + sy * sy
    l2 = np.where(l2 > 0.0, l2, 1.0)
    u = ((px - ax[:, None, None]) * sx + (py - ay[:, None, None]) * sy) / l2
    u = np.clip(u, 0.0, 1.0)
    ex = px - (ax[:, None, None] + u * sx)
    ey = py - (ay[:, None, None] + u * sy)
    d = np.sqrt(ex * ex + ey * ey)                         # (nseg, k, k)
    px = np.broadcast_to(px, d.shape)
    py = np.broadcast_to(py, d.shape)
    keep = (d < r) & (px >= 0) & (px < w) & (py >= 0) & (py < h)
    dmin = np.full(h * w, np.inf)
    np.minimum.at(dmin, (py[keep] * w + px[keep]), d[keep])
    return np.clip(width / 2.0 + 0.5 - dmin, 0.0, 1.0).reshape(h, w)


# ----------------------------------------------------------------------------- render
def _choose_y0(mv_hi: float, mv_lo: float, px_per_mv: float, width: float) -> float:
    pad = width / 2.0 + 0.5 + EDGE_GAP_PX
    top, bot = GRID_TOP_PX + pad, (HEIGHT_PX - 1) - pad   # allowed centre-line rows
    lo_y0, hi_y0 = top + mv_hi * px_per_mv, bot + mv_lo * px_per_mv
    if lo_y0 > hi_y0:
        need = (mv_hi - mv_lo) * px_per_mv / PX_PER_MM
        raise ValueError(f"trace_too_tall: needs {need:.1f} mm (+cal pulse) but grid area is "
                         f"{GRID_MM} mm at {px_per_mv / PX_PER_MM:g} mm/mV")
    mid = (lo_y0 + hi_y0) / 2.0
    step = PX_PER_MM
    j = round((mid - GRID_TOP_PX) / step)                 # snap the baseline to a 1 mm line
    for cand in (j, j - 1, j + 1):
        y0 = GRID_TOP_PX + cand * step
        if lo_y0 <= y0 <= hi_y0:
            return float(y0)
    y0 = float(math.ceil(lo_y0))                           # range narrower than 1 mm
    if y0 > hi_y0:
        raise ValueError("trace_too_tall: no integer baseline row fits")
    return y0


def render(sig: Signal, speed_mm_s: float = 25, gain_mm_mv: float = 10, style: int = 0):
    """Draw the strip. Returns (PIL RGB image, RenderMeta). ValueError if it cannot fit."""
    if style not in STYLES:
        raise ValueError(f"bad_style: {style!r} (use 0, 1 or 2)")
    if speed_mm_s <= 0 or gain_mm_mv <= 0:
        raise ValueError("bad_calibration: speed and gain must be > 0")
    st = STYLES[style]
    t = np.asarray(sig.t, dtype=float)
    mv = np.asarray(sig.mv, dtype=float)
    t0 = 0.0
    span_s = TRACE_MM / speed_mm_s
    if t[-1] - t0 > span_s + 1e-9:
        raise ValueError(f"duration_mismatch: signal is {t[-1]:g} s but {TRACE_MM} mm at "
                         f"{speed_mm_s:g} mm/s shows {span_s:g} s")
    px_per_mv = gain_mm_mv * PX_PER_MM
    width = float(st["width"])
    y0 = _choose_y0(max(float(mv.max()), 1.0), min(float(mv.min()), 0.0), px_per_mv, width)

    text = header_text(speed_mm_s, gain_mm_mv)
    cal_w = 0.2 * speed_mm_s * PX_PER_MM
    x_in = CAL_LEAD_IN_MM * PX_PER_MM
    x_rise = CAL_RISE_MM * PX_PER_MM
    x_fall = x_rise + cal_w
    x_out = min(x_fall + CAL_LEAD_OUT_MM * PX_PER_MM, CAL_MAX_END_MM * PX_PER_MM)
    y_top = y0 - px_per_mv
    meta = RenderMeta(width_px=WIDTH_PX, height_px=HEIGHT_PX, px_per_mm=PX_PER_MM,
                      speed_mm_s=float(speed_mm_s), gain_mm_mv=float(gain_mm_mv), x0_px=X0_PX,
                      y0_px=y0, trace_t0_s=t0, trace_t1_s=float(t[-1]),
                      cal_pulse_bbox_px=(int(round(x_rise)), int(round(y_top)),
                                         int(round(x_fall)), int(round(y0))),
                      header_text=text, header_bbox_px=(0, 0, 0, 0), style=int(style),
                      trace_rgb=tuple(st["trace"]))

    xs = meta.t_to_x(t)
    ys = meta.mv_to_y(mv)
    cal_x = np.array([x_in, x_rise, x_rise, x_fall, x_fall, x_out])
    cal_y = np.array([y0, y0, y_top, y_top, y0, y0])
    cov = _stroke_coverage([(xs, ys), (cal_x, cal_y)], width, HEIGHT_PX, WIDTH_PX)

    img = Image.frombytes("RGB", (WIDTH_PX, HEIGHT_PX), _paper(style))
    draw = ImageDraw.Draw(img)
    font = _font(st["font"], st["font_px"])
    anchor_xy = (x_rise, GRID_TOP_PX / 2.0)
    if st["grid_in_header"]:          # paper label box: keeps the text clean for OCR
        bl, bt, br, bb = draw.textbbox(anchor_xy, text, font=font, anchor="lm")
        draw.rectangle((bl - 8, bt - 6, br + 8, bb + 6), fill=tuple(st["bg"]))
    draw.text(anchor_xy, text, fill=tuple(st["text"]), font=font, anchor="lm")
    meta.header_bbox_px = tuple(int(v) for v in draw.textbbox(anchor_xy, text, font=font, anchor="lm"))

    paper = np.asarray(img, dtype=np.float64)
    c = cov[:, :, None]
    ink = np.asarray(st["trace"], dtype=np.float64)[None, None, :]
    out = np.rint(paper * (1.0 - c) + ink * c).astype(np.uint8)
    return Image.fromarray(out, "RGB"), meta


def save_png(img, path) -> None:
    """Write a PNG with no ancillary chunks (no time, text, dpi, gamma) and fixed compression."""
    bare = Image.frombytes(img.mode, img.size, img.tobytes())
    if isinstance(path, (str, Path)):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    bare.save(path, format="PNG", optimize=False, compress_level=6)


def png_bytes(img) -> bytes:
    buf = io.BytesIO()
    save_png(img, buf)
    return buf.getvalue()


# ----------------------------------------------------------------------------- samples
SAMPLES = {
    # name: (StripParams kwargs, speed, gain, style)
    "01_hr45_style0": (dict(seed=101, hr_bpm=45, pr_ms=180, qt_ms=440, first_p_on_s=0.55), 25, 10, 0),
    "02_hr75_style1": (dict(seed=102), 25, 10, 1),
    "03_hr110_style2": (dict(seed=103, hr_bpm=110, pr_ms=140, qrs_ms=80, qt_ms=320, t_amp_mv=0.25), 25, 10, 2),
    "04_hr140_style0": (dict(seed=104, hr_bpm=140, pr_ms=110, qrs_ms=76, qt_ms=270, p_dur_ms=80,
                             t_amp_mv=0.22, first_p_on_s=0.15), 25, 10, 0),
    "05_pr260_style1": (dict(seed=105, hr_bpm=62, pr_ms=260, qt_ms=410), 25, 10, 1),
    "06_qrs150_style2": (dict(seed=106, hr_bpm=68, qrs_ms=150, qt_ms=460, q_amp_mv=0.0, s_amp_mv=-0.45,
                              r_amp_mv=0.9), 25, 10, 2),
    "07_st_plus2mm_style0": (dict(seed=107, hr_bpm=80, st_mv=0.20, t_amp_mv=0.40, qt_ms=370), 25, 10, 0),
    "08_st_minus1p5mm_style1": (dict(seed=108, hr_bpm=88, st_mv=-0.15, t_amp_mv=0.18, qt_ms=360), 25, 10, 1),
    "09_two_pvcs_style2": (dict(seed=109, hr_bpm=72, pvc_beats=(2, 5), qt_ms=390), 25, 10, 2),
    "10_speed50_style0": (dict(seed=110, hr_bpm=80, duration_s=3.0, first_p_on_s=0.20), 50, 10, 0),
    "11_gain5_style1": (dict(seed=111, hr_bpm=70), 25, 5, 1),
    "12_gain20_style2": (dict(seed=112, hr_bpm=66, r_amp_mv=1.1, s_amp_mv=-0.2), 25, 20, 2),
    "13_noise_wander_style0": (dict(seed=113, hr_bpm=76, noise_mv=0.02, wander_mv=0.05, wander_hz=0.3,
                                    rr_jitter_ms=25), 25, 10, 0),
}


def make_samples(out_dir=None) -> list[Path]:
    from calipers.types import StripParams
    from calipers.gen.signal import generate

    out = Path(out_dir) if out_dir else Path(__file__).resolve().parent / "samples"
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, (kw, speed, gain, style) in SAMPLES.items():
        img, _ = render(generate(StripParams(**kw)), speed, gain, style)
        p = out / f"{name}.png"
        save_png(img, p)
        paths.append(p)
    return paths


if __name__ == "__main__":     # python -m calipers.gen.render  (from the project root)
    for p in make_samples():
        print(p)
