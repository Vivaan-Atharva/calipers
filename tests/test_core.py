"""Tests for candidate A (run: cd /home/claude/calipers && python -m pytest -q tests/test_core.py)."""
from __future__ import annotations

import io
import shutil
import struct
import time

import numpy as np
import pytest
from PIL import Image

from calipers.types import StripParams
from calipers.gen.render import (GRID_TOP_PX, HEIGHT_PX, MAJOR_RGB, MINOR_RGB, STYLES, WIDTH_PX,
                                 png_bytes, render, save_png)
from calipers.gen.signal import TP_GAP_S, compute_truth, generate


# ----------------------------------------------------------------------------- helpers
def random_params(rng, i):
    """A random (often infeasible) combo across the SPEC ranges; µV-grid ST values."""
    hr = float(rng.uniform(45, 140))
    kw = dict(seed=int(i), hr_bpm=hr, pr_ms=float(rng.uniform(100, 320)),
              qrs_ms=float(rng.uniform(70, 160)), qt_ms=float(rng.uniform(280, 560)),
              p_dur_ms=float(rng.uniform(70, 120)), q_amp_mv=float(rng.choice([0.0, -0.05, -0.12])),
              r_amp_mv=float(rng.uniform(0.6, 1.5)), s_amp_mv=float(rng.choice([0.0, -0.2, -0.4])),
              t_amp_mv=float(rng.choice([-0.2, 0.15, 0.3, 0.45])),
              st_mv=float(rng.choice([0, 0.05, 0.1, 0.15, -0.15, 0.2, -0.2, 0.3, 0.075])),
              first_p_on_s=float(rng.uniform(0.0, 0.6)))
    if rng.random() < 0.3:
        kw["pvc_beats"] = tuple(sorted(set(int(x) for x in rng.integers(0, 6, rng.integers(1, 3)))))
    if rng.random() < 0.3:
        kw.update(noise_mv=0.02, wander_mv=0.05)
    return StripParams(**kw)


def valid_cases(n_needed=220, seed=7):
    rng = np.random.default_rng(seed)
    out, i = [], 0
    while len(out) < n_needed:
        i += 1
        p = random_params(rng, i)
        try:
            out.append((p, generate(p)))
        except ValueError:
            pass
        assert i < 50 * n_needed
    return out


CASES = valid_cases()


def support_mask(sig):
    m = np.zeros(sig.t.size, bool)
    for b in sig.beats:
        if b.p_on is not None:
            m |= (sig.t >= b.p_on) & (sig.t <= b.p_off)
        m |= (sig.t >= b.qrs_on) & (sig.t <= b.t_end)
    return m


# ----------------------------------------------------------------------------- signal exactness
def test_enough_cases_with_pvcs_and_noise():
    assert len(CASES) >= 200
    assert sum(compute_truth(s).pvc_count > 0 for _, s in CASES) >= 20
    assert sum(p.noise_mv > 0 for p, _ in CASES) >= 20


@pytest.mark.parametrize("k", range(0, 220, 1))
def test_truth_reproduces_params(k):
    p, sig = CASES[k]
    tr = compute_truth(sig)
    assert abs(tr.pr_ms - p.pr_ms) < 1e-6
    assert abs(tr.qrs_ms - p.qrs_ms) < 1e-6
    assert abs(tr.qt_ms - p.qt_ms) < 1e-6
    if tr.rr_s == tr.rr_s:
        assert abs(tr.rate_bpm - p.hr_bpm) < 1e-6 and abs(tr.rr_s - 60 / p.hr_bpm) < 1e-9
        assert abs(tr.qtc_ms - p.qt_ms / np.sqrt(60 / p.hr_bpm)) < 1e-6
    assert abs(tr.st_mv - p.st_mv) < 1e-6
    assert tr.pvc_count == sum(b.kind == "V" for b in sig.beats)
    assert tr.n_beats == len(sig.beats)


@pytest.mark.parametrize("k", range(0, 220, 1))
def test_compact_support_and_constraints(k):
    p, sig = CASES[k]
    clean = sig.clean_mv
    assert np.all(clean[~support_mask(sig)] == 0.0)          # exactly baseline outside the waves
    for b in sig.beats:
        # the wave starts promptly: first non-zero sample within 3 ms of each declared onset
        i = int(np.searchsorted(sig.t, b.qrs_on, side="right"))
        assert np.any(clean[i:i + 3] != 0.0)
        assert np.all(clean[(sig.t >= b.j) & (sig.t <= b.t_on)] == clean[np.searchsorted(sig.t, b.j)])
        assert b.t_on >= b.j + 0.080 - 1e-12
        assert b.t_on < b.t_end <= sig.t[-1]
        if b.kind == "N":
            seg = (sig.t >= b.p_off) & (sig.t <= b.qrs_on)
            assert seg.any() and np.all(clean[seg] == 0.0)         # PR baseline never moved
            ip = int(np.searchsorted(sig.t, b.p_on, side="right"))
            assert p.p_amp_mv == 0 or np.any(clean[ip:ip + 3] != 0.0)
            assert np.all(clean[(sig.t >= b.j) & (sig.t <= b.t_on)] == p.st_mv)
    for a, b in zip(sig.beats, sig.beats[1:]):
        nxt = b.p_on if b.p_on is not None else b.qrs_on
        assert a.t_end < nxt - (TP_GAP_S if b.p_on is not None else 0.0)


def test_pvc_morphology_and_timing():
    p = StripParams(seed=9, hr_bpm=72, pvc_beats=(2, 5), qt_ms=390)
    sig = generate(p)
    rr = 60 / p.hr_bpm
    beats = sig.beats
    kinds = "".join(b.kind for b in beats)
    assert kinds.count("V") == 2 and compute_truth(sig).pvc_count == 2
    n_r = max(sig.clean_mv[np.abs(sig.t - b.r_peak) < 0.0005].max() for b in beats if b.kind == "N")
    for i, b in enumerate(beats):
        if b.kind != "V":
            continue
        prev, nxt = beats[i - 1], beats[i + 1]
        assert b.p_on is None and b.p_off is None
        assert 0.130 - 1e-9 <= b.j - b.qrs_on <= 0.160 + 1e-9
        c = (b.qrs_on - prev.qrs_on) / rr
        assert 0.55 - 1e-9 <= c <= 0.70 + 1e-9
        assert abs((nxt.r_peak - prev.r_peak) - 2 * rr) < 1e-9          # full compensatory pause
        w = (sig.t > b.qrs_on) & (sig.t < b.j)
        r_v = sig.clean_mv[w].max()
        assert r_v > 1.2 * n_r                                           # larger R
        tw = (sig.t > b.t_on) & (sig.t < b.t_end)
        assert sig.clean_mv[tw].min() < -0.2 and sig.clean_mv[tw].max() <= 1e-12   # discordant T
        assert sig.clean_mv[(sig.t > prev.t_end) & (sig.t <= b.qrs_on)].max() == 0.0
    # coupling is seeded: same seed same timing, other seed different
    assert generate(p).beats == beats
    assert generate(StripParams(seed=10, hr_bpm=72, pvc_beats=(2, 5), qt_ms=390)).beats != beats


def test_rate_fallback_when_pvcs_separate_every_pair():
    sig = generate(StripParams(seed=3, hr_bpm=50, pvc_beats=(1, 3), qt_ms=420, first_p_on_s=0.1))
    assert [b.kind for b in sig.beats][:4] == ["N", "V", "N", "V"]
    assert abs(compute_truth(sig).rate_bpm - 50) < 1e-6


def test_noise_and_wander_only_in_mv():
    base = StripParams(seed=5, pvc_beats=(3,))
    noisy = StripParams(seed=5, pvc_beats=(3,), noise_mv=0.02, wander_mv=0.05, wander_hz=0.3)
    a, b = generate(base), generate(noisy)
    assert np.array_equal(a.clean_mv, b.clean_mv) and a.beats == b.beats
    assert np.all(a.wander_mv == 0) and np.array_equal(a.mv, a.clean_mv)
    assert abs(np.abs(b.wander_mv).max() - 0.05) < 0.002
    resid = b.mv - b.clean_mv - b.wander_mv
    assert 0.017 < resid.std() < 0.023
    assert compute_truth(a) == compute_truth(b)
    for arr in (b.clean_mv, b.mv, b.wander_mv):                        # quantised to 1 uV
        assert np.array_equal(arr, np.round(arr, 3))


def test_generate_is_deterministic():
    p = StripParams(seed=11, noise_mv=0.01, wander_mv=0.03, rr_jitter_ms=20, pvc_beats=(2,))
    a, b = generate(p), generate(p)
    assert np.array_equal(a.mv, b.mv) and a.beats == b.beats


@pytest.mark.parametrize("kw, msg", [
    (dict(hr_bpm=140, pr_ms=160, qt_ms=360), "tp_overlap"),
    (dict(qrs_ms=160, qt_ms=320), "qt_short_for_qrs"),
    (dict(pr_ms=50), "pr_too_short"),
    (dict(hr_bpm=120, pr_ms=100, qt_ms=340, pvc_beats=(2,)), "pvc_no_room"),
    (dict(noise_mv=-1), "bad_noise_mv"),
])
def test_impossible_combos_raise(kw, msg):
    with pytest.raises(ValueError, match=msg):
        generate(StripParams(seed=1, **kw))


def test_p_duration_is_clamped_to_keep_pr_segment():
    sig = generate(StripParams(seed=1, pr_ms=110, p_dur_ms=110))
    b = sig.beats[0]
    assert b.qrs_on - b.p_off >= 0.020 - 1e-12
    assert abs(compute_truth(sig).pr_ms - 110) < 1e-9


# ----------------------------------------------------------------------------- rendering
RENDER_CASES = [
    (dict(seed=21), 25, 10, 0),
    (dict(seed=22, hr_bpm=60, duration_s=3.0), 50, 10, 1),
    (dict(seed=23, hr_bpm=90, pr_ms=150, qt_ms=350), 25, 5, 2),
    (dict(seed=24, hr_bpm=66, r_amp_mv=1.0), 25, 20, 0),
    (dict(seed=25, hr_bpm=80, noise_mv=0.02, wander_mv=0.05, pvc_beats=(3,)), 25, 10, 1),
]


def darkness(img):
    return 255.0 - np.asarray(img.convert("L"), dtype=float)


@pytest.mark.parametrize("kw, speed, gain, style", RENDER_CASES)
def test_geometry_and_meta(kw, speed, gain, style):
    sig = generate(StripParams(**kw))
    img, meta = render(sig, speed, gain, style)
    assert img.size == (WIDTH_PX, HEIGHT_PX) == (1530, 522) and img.mode == "RGB"
    assert meta.px_per_mm == 9.0 and meta.x0_px == 135.0 and meta.t_to_x(150 / speed) == 1485.0
    assert meta.header_text == f"Lead II   {speed:g} mm/s   {gain:g} mm/mV"
    l, t, r, b = meta.header_bbox_px
    assert 0 <= t < b <= GRID_TOP_PX and r - l > 200
    cl, ct, cr, cb = meta.cal_pulse_bbox_px
    assert cr - cl == round(0.2 * speed * 9) and cb - ct == round(gain * 9) and cb == meta.y0_px
    assert cr < 135
    a = np.asarray(img)
    # grid colours at pixels far from the trace (bottom row band of the grid area)
    assert tuple(a[GRID_TOP_PX, 4]) == MAJOR_RGB
    assert tuple(a[GRID_TOP_PX + 1, 45]) == MAJOR_RGB and tuple(a[GRID_TOP_PX + 1, 9]) == MINOR_RGB
    assert tuple(a[GRID_TOP_PX + 9, 4]) == MINOR_RGB
    assert tuple(a[GRID_TOP_PX + 4, 4]) == STYLES[style]["bg"]
    # trace never clipped: dark pixels only inside the grid area, away from its edges
    dark = darkness(img) > 128
    dark[:GRID_TOP_PX] = False
    rows = np.nonzero(dark.any(axis=1))[0]
    assert rows.min() > GRID_TOP_PX and rows.max() < HEIGHT_PX - 1
    hdr = darkness(img)[:GRID_TOP_PX] > 128
    assert hdr.any()


@pytest.mark.parametrize("kw, speed, gain, style", RENDER_CASES)
def test_r_peaks_land_where_meta_says(kw, speed, gain, style):
    sig = generate(StripParams(**kw))
    img, meta = render(sig, speed, gain, style)
    dk = darkness(img) / 255.0
    w = STYLES[style]["width"]
    n_checked = 0
    for b in sig.beats:
        if b.kind != "N":
            continue
        i = int(round(b.r_peak * sig.params.fs))
        xe, ye = meta.t_to_x(sig.t[i]), meta.mv_to_y(sig.mv[i - 3:i + 4].max())
        x0 = int(round(xe))
        win = dk[GRID_TOP_PX + 1:, x0 - 4:x0 + 5]
        rows = np.nonzero((win > 0.5).any(axis=1))[0]
        y_top = rows[0] + GRID_TOP_PX + 1
        cols = np.nonzero(win[rows[0]] > 0.5)[0] + x0 - 4
        assert abs(y_top + (w / 2 - 0.5) - ye) <= 1.5
        assert abs(cols.mean() - xe) <= 1.5
        n_checked += 1
    assert n_checked >= 2


def test_baseline_centroid_matches_mv_to_y():
    sig = generate(StripParams(seed=31))
    img, meta = render(sig, 25, 10, 0)
    dk = darkness(img)
    for b0, b1 in zip(sig.beats, sig.beats[1:]):
        tm = (b0.t_end + b1.p_on) / 2                 # middle of the TP segment
        x = int(round(meta.t_to_x(tm)))
        y_exp = meta.mv_to_y(0.0)
        r0 = int(y_exp) - 8
        col = dk[r0:r0 + 17, x]
        col = np.where(col > 140, col, 0)              # ignore grid lines (major darkness ~122)
        yc = (col * np.arange(col.size)).sum() / col.sum() + r0
        assert abs(yc - meta.mv_to_y(0.0)) <= 0.5


def test_calibration_pulse_pixels():
    sig = generate(StripParams(seed=32))
    img, meta = render(sig, 25, 10, 0)
    dk = darkness(img) > 128
    l, t, r, b = meta.cal_pulse_bbox_px
    mid = (l + r) // 2
    ys = np.nonzero(dk[GRID_TOP_PX:, mid])[0] + GRID_TOP_PX
    assert abs(ys.mean() - t) <= 1.0                    # top edge
    xs = np.nonzero(dk[(t + b) // 2, :135])[0]
    assert abs(xs.min() + xs.max() - (l + r)) / 2 <= 1.0 and abs((xs.max() - xs.min()) - (r - l)) <= 3


def test_trace_too_tall_raises():
    with pytest.raises(ValueError, match="trace_too_tall"):
        render(generate(StripParams(seed=1, r_amp_mv=2.4)), 25, 20, 0)


def test_duration_mismatch_raises():
    with pytest.raises(ValueError, match="duration_mismatch"):
        render(generate(StripParams(seed=1, duration_s=6.0)), 50, 10, 0)


@pytest.mark.parametrize("style", [0, 1, 2])
def test_png_deterministic_and_bare(style, tmp_path):
    p = StripParams(seed=40 + style, noise_mv=0.02, wander_mv=0.04, pvc_beats=(2,))
    b1 = png_bytes(render(generate(p), 25, 10, style)[0])
    b2 = png_bytes(render(generate(p), 25, 10, style)[0])
    assert b1 == b2
    save_png(render(generate(p), 25, 10, style)[0], tmp_path / "x.png")
    assert (tmp_path / "x.png").read_bytes() == b1
    chunks, pos = [], 8
    while pos < len(b1):
        n, typ = struct.unpack(">I4s", b1[pos:pos + 8])
        chunks.append(typ.decode())
        pos += 12 + n
    assert set(chunks) == {"IHDR", "IDAT", "IEND"}
    assert Image.open(io.BytesIO(b1)).size == (1530, 522)


def test_speed_budget():
    jobs = [(StripParams(seed=50, noise_mv=0.02, wander_mv=0.05, pvc_beats=(2,)), 25, 10, 1),
            (StripParams(seed=51, noise_mv=0.02, wander_mv=0.05, r_amp_mv=1.0), 25, 20, 2),
            (StripParams(seed=52, duration_s=3.0), 50, 10, 0)]
    render(generate(jobs[0][0]), 25, 10, 1)
    t0 = time.perf_counter()
    for p, sp, g, st in jobs * 2:
        png_bytes(render(generate(p), sp, g, st)[0])
    per = (time.perf_counter() - t0) / 6
    assert per < 0.5, f"{per:.3f} s per strip"


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract not installed")
@pytest.mark.parametrize("speed, gain, style", [(25, 10, 0), (50, 5, 1), (25, 20, 2)])
def test_header_ocr(speed, gain, style):
    import pytesseract
    dur = 150 / speed
    img, meta = render(generate(StripParams(seed=60, duration_s=dur, r_amp_mv=1.0)), speed, gain, style)
    txt = pytesseract.image_to_string(img.crop((0, 0, 700, GRID_TOP_PX)), config="--psm 7")
    norm = " ".join(txt.split())
    # Tesseract builds differ in small glyph slips ("mm/mvV", "Lead Il"); the V3 check reads the
    # header with a tolerant parser, so test what V3 actually relies on: the two numbers.
    from calipers.validate.ocr_check import ocr_check, parse_header
    assert parse_header(norm) == (speed, gain), norm
    assert ocr_check(img, meta).ok


@pytest.mark.parametrize("gain", [5, 10, 20])
def test_voltage_axis_follows_gain(gain):
    """Added after mutation testing: RenderMeta.mv_to_y must use the strip's own gain."""
    import numpy as np
    from calipers.types import StripParams
    sig = generate(StripParams(seed=77, duration_s=6.0, r_amp_mv=1.0))
    img, meta = render(sig, 25, gain, 0)
    a = np.asarray(img.convert("L"), dtype=float)
    for b in sig.beats[1:3]:
        x = int(round(meta.t_to_x(b.r_peak)))
        cols = a[GRID_TOP_PX:, max(0, x - 1): x + 2].min(axis=1)   # below the header text
        top = GRID_TOP_PX + int(np.argmax(cols < 100))          # first dark trace pixel from the top
        mv = float(np.interp(b.r_peak, sig.t, sig.mv))
        y_expected = meta.y0_px - mv * gain * meta.px_per_mm      # independent of mv_to_y
        assert abs(top - y_expected) <= 2.5, (gain, top, y_expected)
        assert abs(meta.mv_to_y(mv) - y_expected) < 1e-9
