"""V3: Tesseract reads the printed calibration text and it matches the render settings.

Crop ``meta.header_bbox_px`` (+6 px pad), keep the darkest channel-max (grid lines are pink/red
and vanish; text is dark grey/black), upscale 3x, binarise, Tesseract ``--psm 7``. Parse speed
(``<n> mm/s``) and gain (``<n> mm/mV``) with a tolerant regex (O->0, l/I/|->1, S->5 inside
numbers, any spacing, "mmis"/"mm/'s" style unit damage). If the first pass cannot read both
numbers, a second pass without binarisation and with ``--psm 6`` is tried.
Reasons: ``ocr_unreadable`` (speed or gain not parsed), ``ocr_mismatch`` (parsed != meta).
"""
from __future__ import annotations

import re

import numpy as np
from PIL import Image

from calipers.types import CheckResult

NAME = "v3_ocr"
PAD = 6
SCALE = 3

_NUM = r"([0-9OoIl|S]{1,3}(?:[.,][0-9Oo]{1,2})?)"
_SPEED = re.compile(_NUM + r"\s*m\s*m\s*[/|\\Il1i]?\s*['`]?\s*[s5S]\b")
_GAIN = re.compile(_NUM + r"\s*m\s*m\s*[/|\\Il1]?\s*['`]?\s*m\s*[VvY]")


def _num(tok: str) -> float | None:
    t = tok.translate(str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "|": "1", "S": "5", ",": "."}))
    try:
        return float(t)
    except ValueError:
        return None


def parse_header(text: str) -> tuple[float | None, float | None]:
    """(speed_mm_s, gain_mm_mv) from OCR text, None where not found."""
    t = " ".join(text.split())
    g = _GAIN.search(t)
    gain = _num(g.group(1)) if g else None
    t2 = t[: g.start()] + " " + t[g.end():] if g else t   # do not let the gain match as speed
    s = _SPEED.search(t2)
    speed = _num(s.group(1)) if s else None
    return speed, gain


def _prep(img, meta, binarize: bool) -> Image.Image:
    l, t, r, b = meta.header_bbox_px
    W, H = img.size
    box = (max(0, int(l) - PAD), max(0, int(t) - PAD), min(W, int(r) + PAD), min(H, int(b) + PAD))
    a = np.asarray(img.convert("RGB").crop(box), dtype=np.float32).max(axis=2)
    if binarize:
        a = np.where(a < 140, 0, 255)
    g = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "L")
    g = g.resize((g.width * SCALE, g.height * SCALE), Image.LANCZOS)
    # white border helps Tesseract's line finder
    canvas = Image.new("L", (g.width + 40, g.height + 40), 255)
    canvas.paste(g, (20, 20))
    return canvas


def ocr_check(img, meta) -> CheckResult:
    import pytesseract

    det = {"expected": [meta.speed_mm_s, meta.gain_mm_mv]}
    passes = (("--psm 7", True), ("--psm 6", False), ("--psm 7", False))
    speed = gain = None
    for cfg, binz in passes:
        try:
            txt = pytesseract.image_to_string(_prep(img, meta, binz), config=cfg)
        except Exception as e:  # tesseract missing / crashed
            det["error"] = f"{type(e).__name__}: {str(e)[:120]}"
            return CheckResult(NAME, False, "ocr_unreadable", det)
        speed, gain = parse_header(txt)
        det.setdefault("passes", []).append({"config": cfg, "binarized": binz, "text": txt.strip()[:80],
                                             "speed": speed, "gain": gain})
        if speed is not None and gain is not None:
            break
    det.update(speed=speed, gain=gain)
    if speed is None or gain is None:
        return CheckResult(NAME, False, "ocr_unreadable", det)
    ok = abs(speed - float(meta.speed_mm_s)) < 1e-6 and abs(gain - float(meta.gain_mm_mv)) < 1e-6
    return CheckResult(NAME, ok, "" if ok else "ocr_mismatch", det)
