"""Static, self-contained HTML report for a Calipers results set.

    build_report(results_dir, tasks_dir, out_html, text_only_csv=None, human_csv=None,
                 embed_images=False)

Inputs: results_dir/responses.csv (required), results_dir/funnel.json and
results_dir/run_config.json (optional), tasks_dir/tasks.jsonl (+ images) and
tasks_dir/manifest.sha256 (optional). Charts are inline SVG built here; CSS is inline;
strip images are linked by relative path (or embedded as base64 with embed_images=True).
The page needs no JavaScript and loads nothing from the network.

CLI: python -m calipers.report.build RESULTS_DIR TASKS_DIR OUT_HTML
        [--text-only CSV] [--human CSV] [--embed]
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import math
import os
import urllib.parse
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape
from markupsafe import Markup

from calipers.certify import audit as audit_mod
from calipers.certify import stats
from calipers.certify.stats import EASY, HARD, NO_DATA, UNSTABLE

TEMPLATES = Path(__file__).parent / "templates"
FAMILY_NAMES = {
    "F1": "Rate", "F2": "PR interval", "F3": "QRS duration", "F4": "QTc (Bazett)",
    "F5": "AV-block rule", "F6": "ST deviation", "F7": "PVC count", "F8": "Calibration trap",
}
LABEL_STYLE = {  # label: (mark class, ink class for text inside the mark)
    HARD: ("mk-hard", "in-light"),
    UNSTABLE: ("mk-unstable", "in-dark"),
    EASY: ("mk-easy", "in-light"),
}
LABEL_NAMES = {HARD: "HARD", UNSTABLE: "UNSTABLE", EASY: "EASY", NO_DATA: "no data"}


# --------------------------------------------------------------------------- formatting

def _nan(x: Any) -> bool:
    return x is None or (isinstance(x, (float, np.floating)) and math.isnan(float(x)))


def pct(x: Any, digits: int = 0) -> str:
    return "–" if _nan(x) else f"{100 * float(x):.{digits}f}%"


def ci(lo: Any, hi: Any) -> str:
    return "–" if _nan(lo) or _nan(hi) else f"{100 * lo:.0f}–{100 * hi:.0f}%"


def num(x: Any, digits: int = 1) -> str:
    if _nan(x):
        return "–"
    if isinstance(x, str):
        return x
    x = float(x)
    if x.is_integer():
        return f"{int(x):,}"
    return f"{x:,.{digits}f}"


def num_sig(x: Any) -> str:
    """Answers and tolerances: enough decimals to show small values (0.23 mV, ± 0.05)."""
    if _nan(x) or isinstance(x, str):
        return num(x)
    x = float(x)
    d = 1 if abs(x) >= 10 or x == 0 else (2 if abs(x) >= 1 else 3)
    return f"{x:.{d}f}".rstrip("0").rstrip(".")


MIN_CERT_RUNS = 5   # below this no Wilson interval can exclude 50 %, so nothing can be HARD or EASY


def answer_text(v: Any, unit: str = "") -> str:
    if _nan(v) or v == "":
        return "no answer"
    s = num_sig(v) if not isinstance(v, str) else v
    return f"{s} {unit}".strip()


def fam_name(f: str) -> str:
    return f"{f} {FAMILY_NAMES[f]}" if f in FAMILY_NAMES else str(f)


def _fam_key(f: str) -> tuple:
    s = str(f)
    return (0, int(s[1:])) if s[:1] == "F" and s[1:].isdigit() else (1, s)


def _esc(s: Any) -> str:
    return html.escape(str(s), quote=True)


def _tw(s: str, size: float = 12.0) -> float:
    """Rough rendered width of system-ui text (px)."""
    return len(str(s)) * size * 0.58


# --------------------------------------------------------------------------- SVG marks

def _hbar_path(x: float, y: float, w: float, h: float, r: float = 4.0) -> str:
    """Horizontal bar: square at the baseline (left), rounded data end (right)."""
    if w <= 0.5:
        return ""
    r = min(r, w, h / 2)
    return (f"M{x:.1f},{y:.1f}h{w - r:.1f}a{r:.1f},{r:.1f} 0 0 1 {r:.1f},{r:.1f}"
            f"v{h - 2 * r:.1f}a{r:.1f},{r:.1f} 0 0 1 {-r:.1f},{r:.1f}h{-(w - r):.1f}z")


def _col_path(x: float, base: float, w: float, h: float, r: float = 4.0) -> str:
    """Vertical column: square at the baseline (bottom), rounded data end (top)."""
    if h <= 0.5:
        return ""
    r = min(r, h, w / 2)
    return (f"M{x:.1f},{base:.1f}v{-(h - r):.1f}a{r:.1f},{r:.1f} 0 0 1 {r:.1f},{-r:.1f}"
            f"h{w - 2 * r:.1f}a{r:.1f},{r:.1f} 0 0 1 {r:.1f},{r:.1f}v{h - r:.1f}z")


FONT_DIR = Path(__file__).resolve().parent / "fonts"


def font_css() -> Markup:
    """Plus Jakarta Sans (SIL OFL), embedded so the report stays one offline file."""
    import base64
    rules = []
    for w in (400, 600, 700, 800):
        f = FONT_DIR / f"plus-jakarta-sans-latin-{w}-normal.woff2"
        if f.exists():
            b64 = base64.b64encode(f.read_bytes()).decode()
            rules.append(f'@font-face {{ font-family: "Plus Jakarta Sans"; font-style: normal; font-weight: {w}; '
                         f'font-display: swap; src: url(data:font/woff2;base64,{b64}) format("woff2"); }}')
    return Markup("\n".join(rules))


def _svg(w: float, h: float, title: str, body: Iterable[str]) -> Markup:
    tid = "t" + hashlib.sha1(f"{title}{w}{h}".encode()).hexdigest()[:8]
    return Markup(
        f'<svg class="chart" viewBox="0 0 {w:.0f} {h:.0f}" width="100%" style="max-width:{w:.0f}px" '
        f'role="img" aria-labelledby="{tid}"><title id="{tid}">{_esc(title)}</title>'
        + "".join(body) + "</svg>")


def _row_label_width(labels: Iterable[str]) -> float:
    return min(260.0, max([_tw(s) for s in labels] + [40.0]) + 14)


def _ticks(vmax: float, fmt=lambda v: pct(v)) -> list[tuple[float, str]]:
    if vmax <= 0:
        return [(0.0, fmt(0.0))]
    raw = vmax / 4
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=raw)
    out, v = [], 0.0
    while True:
        out.append((v, fmt(v)))
        if v >= vmax - 1e-9:
            break
        v += step
    return out


def hbar_chart(rows: list[dict], title: str, vmax: float | None = None, width: int = 760,
               tick_fmt=None, mark: str = "mk-accent") -> Markup:
    """Single-series horizontal bars. rows: {label, value, text, tip}."""
    if not rows:
        return Markup("")
    lw = _row_label_width(r["label"] for r in rows)
    vmax = vmax or max((r["value"] for r in rows), default=1) or 1
    right = max(_tw(r.get("text", "")) for r in rows) + 16
    x0, pw = lw, width - lw - right
    rh, bh, top = 30, 18, 6
    ticks = _ticks(vmax, tick_fmt) if tick_fmt else []
    if ticks:
        vmax = max(vmax, ticks[-1][0])
    h = top + rh * len(rows) + (22 if ticks else 6)
    out = []
    for v, t in ticks:
        x = x0 + pw * v / vmax
        out.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{top - 4}" y2="{top + rh * len(rows)}"/>')
        out.append(f'<text class="tick" x="{x:.1f}" y="{top + rh * len(rows) + 15}" text-anchor="middle">{_esc(t)}</text>')
    for i, r in enumerate(rows):
        y = top + i * rh + (rh - bh) / 2
        w = pw * max(r["value"], 0) / vmax
        out.append(f'<g class="hov"><title>{_esc(r.get("tip", r.get("text", "")))}</title>'
                   f'<rect class="hit" x="0" y="{top + i * rh}" width="{width}" height="{rh}"/>'
                   f'<text class="lbl" x="0" y="{y + bh / 2 + 4:.1f}">{_esc(r["label"])}</text>'
                   f'<path class="mk {mark}" d="{_hbar_path(x0, y, w, bh)}"/>'
                   f'<text class="val" x="{x0 + w + 6:.1f}" y="{y + bh / 2 + 4:.1f}">{_esc(r.get("text", ""))}</text></g>')
    out.append(f'<line class="axis" x1="{x0}" x2="{x0}" y1="{top - 4}" y2="{top + rh * len(rows)}"/>')
    return _svg(width, h, title, out)


def stacked_chart(rows: list[dict], keys: list[str], title: str, width: int = 760) -> Markup:
    """100% stacked horizontal bars. rows: {label, parts: {key: count}, right, tips: {key: str}}."""
    if not rows:
        return Markup("")
    lw = _row_label_width(r["label"] for r in rows)
    right = max(_tw(r.get("right", "")) for r in rows) + 16
    x0, pw = lw, width - lw - right
    rh, bh, top, gap = 32, 22, 6, 2.0
    h = top + rh * len(rows) + 22
    out = []
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        x = x0 + pw * v
        out.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{top - 4}" y2="{top + rh * len(rows)}"/>')
        out.append(f'<text class="tick" x="{x:.1f}" y="{top + rh * len(rows) + 15}" text-anchor="middle">{pct(v)}</text>')
    for i, r in enumerate(rows):
        y = top + i * rh + (rh - bh) / 2
        parts = [(k, r["parts"].get(k, 0)) for k in keys if r["parts"].get(k, 0) > 0]
        total = sum(v for _, v in parts)
        out.append(f'<text class="lbl" x="0" y="{y + bh / 2 + 4:.1f}">{_esc(r["label"])}</text>')
        out.append(f'<text class="val" x="{x0 + pw + 8:.1f}" y="{y + bh / 2 + 4:.1f}">{_esc(r.get("right", ""))}</text>')
        if not total:
            continue
        avail = pw - gap * (len(parts) - 1)
        x = x0
        for j, (k, v) in enumerate(parts):
            w = avail * v / total
            mk, ink = LABEL_STYLE[k]
            last = j == len(parts) - 1
            d = _hbar_path(x, y, w, bh) if last else f"M{x:.1f},{y:.1f}h{w:.1f}v{bh}h{-w:.1f}z"
            tip = r.get("tips", {}).get(k, f"{k}: {v}")
            out.append(f'<g class="hov"><title>{_esc(tip)}</title><path class="mk {mk}" d="{d}"/>')
            txt = str(v)
            if _tw(txt, 12) + 12 <= w:
                out.append(f'<text class="inmark {ink}" x="{x + 6:.1f}" y="{y + bh / 2 + 4:.1f}">{_esc(txt)}</text>')
            out.append("</g>")
            x += w + gap
    out.append(f'<line class="axis" x1="{x0}" x2="{x0}" y1="{top - 4}" y2="{top + rh * len(rows)}"/>')
    return _svg(width, h, title, out)


def dumbbell_chart(rows: list[dict], title: str, width: int = 760) -> Markup:
    """Per row two accuracies on 0..1: a (text-only, muted dot) -> b (with image, accent dot)."""
    if not rows:
        return Markup("")
    lw = _row_label_width(r["label"] for r in rows)
    right = max(_tw(r.get("right", "")) for r in rows) + 18
    x0, pw = lw + 8, width - lw - 8 - right
    rh, top = 30, 8
    h = top + rh * len(rows) + 22
    out = []
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        x = x0 + pw * v
        out.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{top - 4}" y2="{top + rh * len(rows)}"/>')
        out.append(f'<text class="tick" x="{x:.1f}" y="{top + rh * len(rows) + 15}" text-anchor="middle">{pct(v)}</text>')
    for i, r in enumerate(rows):
        cy = top + i * rh + rh / 2
        out.append(f'<text class="lbl" x="0" y="{cy + 4:.1f}">{_esc(r["label"])}</text>')
        a, b = r.get("a"), r.get("b")
        xa = None if _nan(a) else x0 + pw * a
        xb = None if _nan(b) else x0 + pw * b
        out.append(f'<g class="hov"><title>{_esc(r.get("tip", ""))}</title>'
                   f'<rect class="hit" x="0" y="{top + i * rh}" width="{width}" height="{rh}"/>')
        if xa is not None and xb is not None:
            out.append(f'<line class="link" x1="{xa:.1f}" x2="{xb:.1f}" y1="{cy:.1f}" y2="{cy:.1f}"/>')
        if xa is not None:
            out.append(f'<circle class="mk mk-muted dot" cx="{xa:.1f}" cy="{cy:.1f}" r="5"/>')
        if xb is not None:
            out.append(f'<circle class="mk mk-accent dot" cx="{xb:.1f}" cy="{cy:.1f}" r="5"/>')
        out.append("</g>")
        out.append(f'<text class="val" x="{x0 + pw + 12:.1f}" y="{cy + 4:.1f}">{_esc(r.get("right", ""))}</text>')
    return _svg(width, h, title, out)


def flip_curve_chart(curve: list[dict], title: str, width: int = 760) -> Markup:
    """Columns: 3-run flip probability for each k at the default n, with the label band."""
    if not curve:
        return Markup("")
    n = curve[0]["n"]
    left, top, ph = 44, 18, 150
    pw = width - left - 12
    slot = pw / len(curve)
    cw = min(24.0, slot * 0.6)
    vals = [c["p_flip3"] for c in curve if not _nan(c["p_flip3"])]
    vmax = max([0.4] + vals)
    base = top + ph
    out = []
    for v, t in _ticks(vmax):
        y = base - ph * v / vmax
        out.append(f'<line class="grid" x1="{left}" x2="{width - 12}" y1="{y:.1f}" y2="{y:.1f}"/>')
        out.append(f'<text class="tick" x="{left - 6}" y="{y + 4:.1f}" text-anchor="end">{_esc(t)}</text>')
    peak = max(vals) if vals else 0
    for i, c in enumerate(curve):
        cx = left + slot * i + slot / 2
        p = c["p_flip3"]
        lab = c["label"]
        tip = (f"k = {c['k']} of {n}: Wilson {ci(c['lo'], c['hi'])}, {lab}; "
               + ("tie, no majority" if _nan(p) else f"3-run flip probability {pct(p, 1)}"))
        out.append(f'<g class="hov"><title>{_esc(tip)}</title>'
                   f'<rect class="hit" x="{cx - slot / 2:.1f}" y="{top}" width="{slot:.1f}" height="{ph + 40}"/>')
        if not _nan(p):
            hgt = ph * p / vmax
            out.append(f'<path class="mk mk-accent" d="{_col_path(cx - cw / 2, base, cw, hgt)}"/>')
            if p > 0 and abs(p - peak) < 1e-9:
                out.append(f'<text class="val" x="{cx:.1f}" y="{base - hgt - 6:.1f}" text-anchor="middle">{pct(p)}</text>')
        else:
            out.append(f'<text class="tick" x="{cx:.1f}" y="{base - 6:.1f}" text-anchor="middle">tie</text>')
        mk = LABEL_STYLE.get(lab, ("mk-unstable", ""))[0]
        out.append(f'<rect class="mk {mk}" x="{cx - slot / 2 + 1:.1f}" y="{base + 6}" width="{slot - 2:.1f}" height="6" rx="1"/>')
        out.append(f'<text class="tick" x="{cx:.1f}" y="{base + 26}" text-anchor="middle">{c["k"]}</text></g>')
    out.append(f'<line class="axis" x1="{left}" x2="{width - 12}" y1="{base}" y2="{base}"/>')
    out.append(f'<text class="tick" x="{left + pw / 2:.1f}" y="{base + 42}" text-anchor="middle">'
               f'correct runs k out of n = {n}</text>')
    return _svg(width, base + 48, title, out)


def meter_chart(rows: list[dict], title: str, width: int = 760) -> Markup:
    """Meter list: one ratio per row against its own whole. rows: {label, value, text, tip}."""
    if not rows:
        return Markup("")
    lw = _row_label_width(r["label"] for r in rows)
    right = max(_tw(r.get("text", "")) for r in rows) + 16
    x0, pw = lw, width - lw - right
    rh, bh, top = 28, 10, 4
    out = []
    for i, r in enumerate(rows):
        y = top + i * rh + (rh - bh) / 2
        w = pw * max(0.0, min(1.0, r["value"])) if not _nan(r["value"]) else 0
        out.append(f'<g class="hov"><title>{_esc(r.get("tip", ""))}</title>'
                   f'<rect class="hit" x="0" y="{top + i * rh}" width="{width}" height="{rh}"/>'
                   f'<text class="lbl" x="0" y="{y + bh / 2 + 4:.1f}">{_esc(r["label"])}</text>'
                   f'<rect class="track" x="{x0}" y="{y:.1f}" width="{pw:.1f}" height="{bh}" rx="{bh / 2}"/>')
        if w > 0.5:
            out.append(f'<rect class="mk mk-accent" x="{x0}" y="{y:.1f}" width="{max(w, bh):.1f}" height="{bh}" rx="{bh / 2}"/>')
        out.append(f'<text class="val" x="{x0 + pw + 8:.1f}" y="{y + bh / 2 + 4:.1f}">{_esc(r.get("text", ""))}</text></g>')
    return _svg(width, top + rh * len(rows) + 4, title, out)


# --------------------------------------------------------------------------- data helpers

def _read_csv(path: str | Path | None) -> pd.DataFrame | None:
    if not path or not Path(path).exists():
        return None
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _task_acc(cert: pd.DataFrame) -> pd.DataFrame:
    return cert[cert["n"] > 0][["task_id", "model", "family", "acc"]]


def _mean_ci(accs: pd.Series) -> tuple[float, float, float, int]:
    a = accs.dropna()
    nt = int(len(a))
    if not nt:
        return float("nan"), float("nan"), float("nan"), 0
    m = float(a.mean())
    lo, hi = stats.wilson(m * nt, nt)
    return m, lo, hi, nt


def _img_src(tasks_dir: Path, rel: str, out_dir: Path, embed: bool) -> tuple[str | None, str]:
    """(src attribute or None, display path). Never returns a network URL."""
    if not rel:
        return None, ""
    p = (tasks_dir / rel).resolve()
    if not p.exists():
        return None, rel
    if embed:
        mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
        return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode("ascii"), rel
    relpath = Path(os.path.relpath(p, out_dir.resolve())).as_posix()
    return urllib.parse.quote(relpath, safe="/._-~"), rel


def _within(a: Any, b: Any, tol: float) -> bool:
    x, y = stats.to_number(a), stats.to_number(b)
    if x is None or y is None:
        return stats.norm_label(a) is not None and stats.norm_label(a) == stats.norm_label(b)
    return abs(x - y) <= tol + 1e-9


# --------------------------------------------------------------------------- sections

def _headline(funnel: dict | None, resp: pd.DataFrame, cert: pd.DataFrame, audit: dict,
              run_config: dict | None) -> dict:
    n_models = cert["model"].nunique()
    n_tasks = cert["task_id"].nunique()
    n_rows = len(resp)
    n_err = int((resp["status"] == "error").sum())
    tiles = []
    if funnel and "generated" in funnel:
        tiles.append({"l": "Tasks generated", "v": num(funnel["generated"]), "s": "seeded strips with code-computed answers"})
        if "passed_all" in funnel:
            tiles.append({"l": "Passed all three checks", "v": num(funnel["passed_all"]),
                          "s": f"{pct(funnel['passed_all'] / funnel['generated'])} of generated" if funnel["generated"] else ""})
    tiles.append({"l": "Tasks evaluated", "v": num(n_tasks), "s": f"{cert['family'].nunique()} question families"})
    tiles.append({"l": "Models", "v": num(n_models), "s": "free vision-language models"})
    tiles.append({"l": "Model runs", "v": num(n_rows), "s": f"{num(n_err)} transport errors excluded"})
    tiles.append({"l": "Runs per item", "v": f"n = {audit['n_runs_mode']}", "s": "per (task, model), most common"})
    calls = []
    cost = (run_config or {}).get("cost_inr_by_model", {}) if isinstance(run_config, dict) else {}
    for m, g in resp.groupby("model", sort=True):
        st = g["status"].value_counts()
        calls.append({"model": m, "calls": num(len(g)), "ok": num(st.get("ok", 0)),
                      "truncated": num(st.get("truncated", 0)), "unparsed": num(st.get("unparsed", 0)),
                      "error": num(st.get("error", 0)),
                      "cost": (f"₹{cost[m]:g}" if m in cost else None)})
    total_cost = (run_config or {}).get("cost_inr") if isinstance(run_config, dict) else None
    return {"tiles": tiles, "calls": calls, "has_cost": any(c["cost"] for c in calls),
            "total_cost": None if total_cost is None else f"₹{total_cost:g}"}


def _funnel(funnel: dict | None) -> dict:
    if not funnel or not funnel.get("generated"):
        return {"available": False}
    gen = funnel["generated"]
    names = [("generated", "Generated"), ("passed_v1", "V1 NeuroKit2 agrees"),
             ("passed_v2", "V2 pixel trace agrees"), ("passed_v3", "V3 OCR reads calibration"),
             ("passed_all", "Passed all three")]
    rows = [{"label": lab, "value": funnel[k], "text": f"{num(funnel[k])} · {pct(funnel[k] / gen)}",
             "tip": f"{lab}: {funnel[k]} of {gen} generated ({pct(funnel[k] / gen, 1)})"}
            for k, lab in names if k in funnel]
    reasons = sorted((funnel.get("reasons") or {}).items(), key=lambda kv: (-kv[1], kv[0]))
    rrows = [{"label": r, "value": c, "text": num(c), "tip": f"{r}: {c} tasks rejected"} for r, c in reasons]
    by_family = []
    for f, v in sorted((funnel.get("by_family") or {}).items(), key=lambda kv: _fam_key(kv[0])):
        g = v.get("generated", 0)
        by_family.append({"family": fam_name(f), "generated": num(g),
                          "v1": num(v.get("passed_v1", "")), "v2": num(v.get("passed_v2", "")),
                          "v3": num(v.get("passed_v3", "")), "all": num(v.get("passed_all", "")),
                          "rate": pct(v.get("passed_all", 0) / g) if g else "–"})
    return {"available": True,
            "svg": hbar_chart(rows, "Verification funnel: tasks passing each check", vmax=gen),
            "reasons_svg": hbar_chart(rrows, "Rejection reasons") if rrows else Markup(""),
            "n_rejected": num(gen - funnel.get("passed_all", gen)),
            "by_family": by_family}


def _heat_class(acc: float) -> str:
    return "h-na" if _nan(acc) else f"h{min(int(acc * 5), 4)}"


def _heatmap(summary: pd.DataFrame, models: list[str], families: list[str]) -> dict:
    idx = {(r["model"], r["family"]): r for r in summary.to_dict("records")}
    rows = []
    for m in models:
        cells = []
        for f in families + ["ALL"]:
            r = idx.get((m, f))
            if r is None or not r["n_tasks"]:
                cells.append({"cls": "h-na", "v": "–", "ci": "", "tip": f"{m} · {fam_name(f)}: no data"})
                continue
            tip = (f"{m} · {'all families' if f == 'ALL' else fam_name(f)}: {pct(r['acc'])} "
                   f"(95% CI {ci(r['lo'], r['hi'])}), {r['n_tasks']} tasks, {r['n_runs']} runs; "
                   f"{r['n_HARD']} HARD, {r['n_UNSTABLE']} UNSTABLE, {r['n_EASY']} EASY")
            cells.append({"cls": _heat_class(r["acc"]), "v": pct(r["acc"]), "ci": ci(r["lo"], r["hi"]),
                          "tip": tip, "all": f == "ALL"})
        rows.append({"model": m, "cells": cells})
    return {"families": [{"id": f, "name": FAMILY_NAMES.get(f, "")} for f in families], "rows": rows,
            "bins": ["0–20%", "20–40%", "40–60%", "60–80%", "80–100%"]}


def _certificate(cert: pd.DataFrame, summary: pd.DataFrame, models: list[str]) -> dict:
    allrows = summary[summary["family"] == "ALL"].set_index("model")
    rows, table = [], []
    for m in models:
        r = allrows.loc[m]
        parts = {HARD: int(r["n_HARD"]), UNSTABLE: int(r["n_UNSTABLE"]), EASY: int(r["n_EASY"])}
        tot = sum(parts.values())
        tips = {k: f"{m}: {v} of {tot} items {k} ({pct(v / tot if tot else float('nan'))})" for k, v in parts.items()}
        right = f"{tot} items" + (f" + {int(r['n_NO_DATA'])} no data" if r["n_NO_DATA"] else "")
        rows.append({"label": m, "parts": parts, "right": right, "tips": tips})
        table.append({"model": m, "hard": num(parts[HARD]), "unstable": num(parts[UNSTABLE]), "easy": num(parts[EASY]),
                      "no_data": num(int(r["n_NO_DATA"])),
                      "hard_p": pct(parts[HARD] / tot) if tot else "–",
                      "unstable_p": pct(parts[UNSTABLE] / tot) if tot else "–",
                      "easy_p": pct(parts[EASY] / tot) if tot else "–",
                      "agree": pct(r["mean_agreement"]), "full": pct(r["share_full_agreement"]),
                      "wrong": pct(r["mean_wrong_consistency"])})
    return {"svg": stacked_chart(rows, [HARD, UNSTABLE, EASY], "Certificate labels per model"),
            "table": table}


def _flip(audit: dict, models: list[str]) -> dict:
    o = audit["overall"]
    rows, table = [], []
    for m in models:
        a = audit["by_model"].get(m)
        if not a:
            continue
        fs = a["flip_share"]
        rows.append({"label": m, "value": 0.0 if fs is None else fs,
                     "text": f"{pct(fs)} · {num(a['expected_flips'])} of {a['n_scored']}",
                     "tip": f"{m}: expected {num(a['expected_flips'], 2)} flips over {a['n_scored']} items "
                            f"({pct(fs, 1)}); {a['n_ties']} ties"})
        f3 = a.get("first3") or {}
        table.append({"model": m, "items": num(a["n_items"]), "scored": num(a["n_scored"]),
                      "ties": num(a["n_ties"]), "exp": num(a["expected_flips"]), "share": pct(fs, 1),
                      "obs": (f"{f3['flips']} of {f3['n_decided']}" if f3 else "–"),
                      "stumped": num(a["expected_3run_stumped"]),
                      "not_hard": num(a["expected_3run_stumped_not_hard"]),
                      "not_hard_p": pct(a["share_3run_stumped_not_hard"])})
    f3 = o.get("first3") or {}
    tiles = [
        {"l": "Certified UNSTABLE", "v": pct(o["unstable_share"]),
         "s": f"{o['label_counts'][UNSTABLE]} of {o['n_items'] - o['n_no_data']} items: neither hard nor easy at 95%"},
        {"l": "3-run “stumped” calls that are not certified HARD", "v": pct(o["share_3run_stumped_not_hard"]),
         "s": f"expected {num(o['expected_3run_stumped_not_hard'])} of {num(o['expected_3run_stumped'])} stumped calls"},
    ]
    if f3:
        tiles.append({"l": "Flips using each item's first 3 runs", "v": f"{f3['flips']} of {f3['n_decided']}",
                      "s": f"{pct(f3['flip_share'])}; the run order the evaluation actually used"})
    tiles.append({"l": "Wilson upper bound for 0 of 3", "v": pct(audit["wilson_upper_0_of_3"]),
                  "s": "so 3 runs can never certify an item HARD at 95%"})
    vmax = max([r["value"] for r in rows] + [0.05])
    return {
        "hero": pct(o["flip_share"]),
        "n_scored": o["n_scored"], "expected": num(o["expected_flips"]), "ties": o["n_ties"],
        "insufficient": o["n_insufficient"], "n": audit["n_runs_mode"],
        "svg": hbar_chart(rows, "Expected share of items whose 3-run verdict flips, per model",
                          vmax=vmax, tick_fmt=lambda v: pct(v)),
        "curve_svg": flip_curve_chart(audit["reference_curve"],
                                      f"3-run flip probability by number of correct runs (n = {audit['n_runs_mode']})"),
        "tiles": tiles, "table": table,
    }


def _trap(resp: pd.DataFrame, tasks: dict, models: list[str]) -> dict:
    f8 = [t for t, r in tasks.items() if r.get("family") == "F8"]
    d = stats.prepare_responses(resp)
    if not f8:
        f8 = sorted(set(d.loc[d["question_type"] == "F8", "task_id"]))
    if not f8:
        return {"available": False, "note": "No F8 calibration-trap tasks in this set."}
    d = d[d["task_id"].isin(f8) & d["counted"]]
    has_naive = [t for t in f8 if tasks.get(t, {}).get("naive_answer") is not None]
    rows, table = [], []
    for m in models:
        g = d[d["model"] == m]
        if g.empty:
            continue
        n = len(g)
        k = int(g["correct_eff"].sum())
        naive = 0
        if has_naive:
            for _, r in g[~g["correct_eff"]].iterrows():
                t = tasks.get(r["task_id"], {})
                if t.get("naive_answer") is not None and _within(r["parsed"], t["naive_answer"],
                                                                   float(t.get("tolerance_abs") or 0)):
                    naive += 1
        other = n - k - naive
        rows.append({"label": m, "value": naive / n, "text": f"{pct(naive / n)} naive",
                     "tip": f"{m}: {naive} of {n} F8 runs gave the naive answer; {k} correct; {other} other wrong"})
        table.append({"model": m, "runs": num(n), "correct": pct(k / n), "naive": pct(naive / n) if has_naive else "–",
                      "other": pct(other / n) if has_naive else pct((n - k) / n)})
    note = ""
    if not has_naive:
        note = ("tasks.jsonl carries no naive_answer for the F8 tasks, so the share of naive "
                "25 mm/s / 10 mm/mV answers cannot be computed. F8 accuracy is shown instead.")
    elif len(has_naive) < len(f8):
        note = f"naive_answer present for {len(has_naive)} of {len(f8)} F8 tasks; the others count as 'other wrong'."
    return {"available": True, "has_naive": bool(has_naive), "n_tasks": len(f8), "note": note,
            "svg": meter_chart(rows, "Share of F8 runs that equal the naive answer") if has_naive else Markup(""),
            "table": table}


def _text_only(text_df: pd.DataFrame | None, cert: pd.DataFrame, tasks: dict, models: list[str]) -> dict:
    if text_df is None or text_df.empty:
        return {"available": False}
    tcert = stats.certificate(text_df, tasks or None)
    ti = _task_acc(tcert)
    ii = _task_acc(cert)
    tmodels = sorted(set(ti["model"]), key=lambda m: (models.index(m) if m in models else 99, m))
    rows, table = [], []
    for m in tmodels:
        t = ti[ti["model"] == m]
        i = ii[(ii["model"] == m) & ii["task_id"].isin(t["task_id"])]
        ta, tlo, thi, tn = _mean_ci(t["acc"])
        ia, ilo, ihi, inn = _mean_ci(i["acc"])
        gap = "" if _nan(ia) or _nan(ta) else f"{100 * (ia - ta):+.0f} pts"
        rows.append({"label": m, "a": ta, "b": ia, "right": gap,
                     "tip": f"{m} on {tn} tasks: text only {pct(ta)} ({ci(tlo, thi)}), "
                            f"with image {pct(ia)} ({ci(ilo, ihi)})"})
        table.append({"model": m, "tasks": num(tn), "text": pct(ta), "text_ci": ci(tlo, thi),
                      "image": pct(ia), "image_ci": ci(ilo, ihi), "gap": gap or "–"})
    fam_rows = []
    for f in sorted(set(ti["family"]), key=_fam_key):
        t = ti[ti["family"] == f]
        i = ii[ii["family"] == f].merge(t[["task_id", "model"]], on=["task_id", "model"])
        ta, tlo, thi, _ = _mean_ci(t.groupby("task_id")["acc"].mean())
        ia, ilo, ihi, _ = _mean_ci(i.groupby("task_id")["acc"].mean())
        fam_rows.append({"family": fam_name(f), "tasks": num(t["task_id"].nunique()),
                         "text": pct(ta), "text_ci": ci(tlo, thi), "image": pct(ia), "image_ci": ci(ilo, ihi),
                         "chance": "50%" if f == "F5" else ""})
    return {"available": True,
            "svg": dumbbell_chart(rows, "Accuracy without and with the image, same tasks"),
            "table": table, "families": fam_rows}


def _human(human_df: pd.DataFrame | None, cert: pd.DataFrame, tasks: dict, models: list[str]) -> dict:
    if human_df is None or human_df.empty:
        return {"available": False}
    h = human_df.copy()
    h["task_id"] = h["task_id"].astype(str).str.strip()
    h["ok"] = [stats.parse_bool(x) for x in h["correct"]]
    per_task = h.groupby("task_id")["ok"].mean().rename("acc").reset_index()
    fam_of = {t: r.get("family", "") for t, r in tasks.items()}
    fam_of.update({r["task_id"]: r["family"] for r in cert[["task_id", "family"]].drop_duplicates().to_dict("records")})
    per_task["family"] = per_task["task_id"].map(fam_of).fillna("")
    ii = _task_acc(cert)
    fams = sorted(set(per_task["family"]), key=_fam_key) + ["ALL"]
    subs = {f: (per_task if f == "ALL" else per_task[per_task["family"] == f]) for f in fams}
    cols = [{"id": "All" if f == "ALL" else f, "name": "families" if f == "ALL" else FAMILY_NAMES.get(f, ""),
             "tasks": num(subs[f]["task_id"].nunique())} for f in fams]
    hcells = []
    for f in fams:
        ha, hlo, hhi, hn = _mean_ci(subs[f]["acc"])
        hcells.append({"v": pct(ha), "ci": ci(hlo, hhi), "tip": f"Humans: {pct(ha)} ({ci(hlo, hhi)}) on {hn} tasks"})
    mrows = []
    for m in models:
        cells = []
        for f in fams:
            mi = ii[(ii["model"] == m) & ii["task_id"].isin(subs[f]["task_id"])]
            ma, mlo, mhi, mn = _mean_ci(mi["acc"])
            cells.append({"v": pct(ma), "ci": ci(mlo, mhi), "tip": f"{m}: {pct(ma)} ({ci(mlo, mhi)}) on {mn} tasks"})
        mrows.append({"model": m, "cells": cells})
    return {"available": True, "raters": num(h["rater"].nunique()), "n_tasks": num(per_task["task_id"].nunique()),
            "cols": cols, "human": hcells, "rows": mrows}


def _gallery(cert: pd.DataFrame, tasks: dict, models: list[str], tasks_dir: Path, out_dir: Path,
             embed: bool, size: int) -> list[dict]:
    if cert.empty:
        return []
    g = cert.groupby("task_id").agg(
        n_hard=("label", lambda s: int((s == HARD).sum())), n_models=("model", "nunique"),
        mean_acc=("acc", "mean"), max_flip=("p_flip3", "max"), family=("family", "first")).reset_index()
    picked: list[tuple[str, str]] = []

    def take(df: pd.DataFrame, k: int, why) -> None:
        for r in df.itertuples():
            if len(picked) >= size or k <= 0:
                return
            if r.task_id in {p for p, _ in picked}:
                continue
            picked.append((r.task_id, why(r)))
            k -= 1

    stumped = g[g["n_hard"] > 0].sort_values(["n_hard", "mean_acc", "task_id"], ascending=[False, True, True])
    take(stumped, 3, lambda r: f"Certified HARD for {r.n_hard} of {r.n_models} models")
    unstable = g[g["max_flip"].fillna(0) > 0].sort_values(["max_flip", "task_id"], ascending=[False, True])
    take(unstable, 2, lambda r: f"Unstable: a 3-run eval flips its verdict with probability up to {pct(r.max_flip)}")
    traps = g[g["family"] == "F8"].sort_values(["mean_acc", "task_id"])
    take(traps, 1, lambda r: f"Calibration trap: {pct(r.mean_acc)} mean accuracy")
    cards = []
    for tid, why in picked:
        t = tasks.get(tid, {})
        sub = cert[cert["task_id"] == tid].set_index("model")
        unit = t.get("unit", "")
        tol = stats.to_number(t.get("tolerance_abs")) or 0.0
        ref = t.get("answer", sub["ref_answer"].iloc[0] if len(sub) else "")
        naive = t.get("naive_answer")
        src, shown = _img_src(tasks_dir, t.get("image", ""), out_dir, embed)
        mrows = []
        for m in models:
            if m not in sub.index:
                continue
            r = sub.loc[m]
            note = ""
            if naive is not None and r["modal_answer"] is not None and _within(r["modal_answer"], naive, tol):
                note = "naive answer"
            mrows.append({"model": m, "modal": answer_text(r["modal_answer"], unit),
                          "agree": pct(r["agreement"]), "kn": f"{r['k']}/{r['n']}", "label": r["label"],
                          "label_name": LABEL_NAMES.get(r["label"], r["label"]),
                          "label_cls": LABEL_STYLE.get(r["label"], ("mk-nodata", ""))[0],
                          "flip": pct(r["p_flip3"]), "note": note})
        tol_txt = f" (± {num_sig(tol)} {unit})".replace("  ", " ") if tol else " (exact)"
        cards.append({"task_id": tid, "family": fam_name(t.get("family", sub["family"].iloc[0] if len(sub) else "")),
                      "why": why, "question": t.get("question", ""), "src": src, "img_path": shown,
                      "answer": answer_text(ref, unit) + tol_txt,
                      "naive": answer_text(naive, unit) if naive is not None else None,
                      "strip": (f"{num(t['speed_mm_s'])} mm/s, {num(t['gain_mm_mv'])} mm/mV"
                                if "speed_mm_s" in t and "gain_mm_mv" in t else ""),
                      "rows": mrows})
    return cards


# --------------------------------------------------------------------------- main entry


# --------------------------------------------------------------------------- difficulty dial
def dial_chart(entry: dict, models: list[str], title: str, width: int = 760) -> Markup:
    """Accuracy vs dial position per model: bootstrap band, fitted curve, level points with Wilson bars."""
    left, right, top, ph = 46, 150, 14, 200
    pw = width - left - right
    base = top + ph
    X = lambda pos: left + pw * pos
    Y = lambda acc: base - ph * acc
    out = []
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        out.append(f'<line class="grid" x1="{left}" x2="{left + pw}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>')
        out.append(f'<text class="tick" x="{left - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{pct(v)}</text>')
    out.append(f'<line class="thr" x1="{left}" x2="{left + pw}" y1="{Y(0.5):.1f}" y2="{Y(0.5):.1f}"/>')
    levels = entry["levels"]
    for i, v in enumerate(levels):
        x = X(i / (len(levels) - 1))
        out.append(f'<text class="tick" x="{x:.1f}" y="{base + 16}" text-anchor="middle">{v:g}</text>')
    out.append(f'<text class="tick" x="{left + pw / 2:.1f}" y="{base + 34}" text-anchor="middle">'
               f'{_esc(entry["knob"])} ({_esc(entry["unit"])}) · easier → harder</text>')
    out.append(f'<line class="axis" x1="{left}" x2="{left + pw}" y1="{base}" y2="{base}"/>')
    ends = []
    for si, m in enumerate(models):
        d = entry["models"].get(m)
        if not d:
            continue
        k = si % 5 + 1
        cv = d["curve"]
        band = ([f"{X(c['pos']):.1f},{Y(c['hi']):.1f}" for c in cv]
                + [f"{X(c['pos']):.1f},{Y(c['lo']):.1f}" for c in reversed(cv)])
        out.append(f'<polygon class="band f{k}" points="{" ".join(band)}"/>')
        out.append(f'<polyline class="ln s{k}" points="{" ".join(f"{X(c["pos"]):.1f},{Y(c["p"]):.1f}" for c in cv)}"/>')
        for lv in d["levels"]:
            if not lv["n"]:
                continue
            x = X(lv["pos"]) + (si - (len(models) - 1) / 2) * 5
            tip = (f"{m}: {entry['knob']} {lv['value']:g} {entry['unit']} - {lv['k']}/{lv['n']} runs correct "
                   f"({pct(lv['acc'])}, Wilson {ci(lv['lo'], lv['hi'])}), {lv['n_strips']} strips")
            out.append(f'<g class="hov"><title>{_esc(tip)}</title>'
                       f'<rect class="hit" x="{x - 8:.1f}" y="{top}" width="16" height="{ph}"/>'
                       f'<line class="wh s{k}" x1="{x:.1f}" x2="{x:.1f}" y1="{Y(lv["lo"]):.1f}" y2="{Y(lv["hi"]):.1f}"/>'
                       f'<circle class="pt f{k}" cx="{x:.1f}" cy="{Y(lv["acc"]):.1f}" r="4.5"/></g>')
        ends.append([Y(cv[-1]["p"]), m, k])
    ends.sort()
    for i in range(1, len(ends)):                      # keep direct labels 14 px apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 14)
    if len(ends) <= 4:
        for y, m, k in ends:
            out.append(f'<text class="val" x="{left + pw + 10}" y="{y + 4:.1f}">{_esc(m)}</text>')
    return _svg(width, base + 42, title, out)


def _dial(resp: pd.DataFrame, tasks: dict, models: list[str]) -> dict:
    if not any(t.get("dial_axis") for t in tasks.values()):
        return {"available": False}
    from calipers.dial.fit import fit_dial
    fit = fit_dial(resp, tasks, n_boot=200)
    panels = []
    for name, e in fit["axes"].items():
        ms = [m for m in models if m in e["models"]]
        rows = []
        for m in ms:
            d = e["models"][m]
            t30 = d["targets"].get("0.3", {})
            t50 = d["targets"].get("0.5", {})
            fmt = lambda t: (f"{t['value']:.3g} {e['unit']}" + (f" ({t['value_ci'][0]:.3g}–{t['value_ci'][1]:.3g})"
                             if t.get("value_ci") else "")) if t.get("status") == "ok" else t.get("status", "–")
            rows.append({"model": m, "trend": d["trend"], "n": d["n_strips"],
                         "acc0": pct(d["levels"][0]["acc"]), "acc1": pct(d["levels"][-1]["acc"]),
                         "t50": fmt(t50), "t30": fmt(t30)})
        panels.append({"name": name, "family": fam_name(e["family"]), "knob": e["knob"],
                       "description": e["description"],
                       "svg": dial_chart(e, ms, f"Accuracy against {e['knob']}"), "rows": rows,
                       "legend": [{"model": m, "k": i % 5 + 1} for i, m in enumerate(ms)]})
    return {"available": True, "panels": panels}


# --------------------------------------------------------------------------- failure types
def _failures(resp: pd.DataFrame, tasks: dict, models: list[str]) -> dict:
    from calipers.certify import failures as fm
    if not tasks:
        return {"available": False}
    f = fm.classify_runs(resp, tasks)
    if f.empty:
        return {"available": False}
    cats = [c for c in fm.CATEGORIES if c in set(f["category"])]
    tot = f.groupby("model").size()
    order = f["category"].value_counts()
    cats.sort(key=lambda c: -order.get(c, 0))
    rows = []
    for c in cats:
        cells = []
        for m in models:
            n = int(((f["model"] == m) & (f["category"] == c)).sum())
            share = n / tot[m] if m in tot and tot[m] else float("nan")
            cells.append({"n": n, "share": pct(share) if n else "–"})
        ex = f[f["category"] == c].iloc[0]
        rows.append({"cat": c, "desc": fm.CATEGORIES[c], "cells": cells,
                     "example": f"{ex['task_id']} · answer {ex['answer']} · model said {ex['parsed'] or '∅'}"})
    tr = fm.answer_tracking(resp, tasks)
    track = []
    if len(tr):
        for fam_, g in tr.groupby("family"):
            cells = []
            for m in models:
                r = g[g["model"] == m]
                if r.empty:
                    cells.append(None)
                    continue
                r = r.iloc[0]
                cells.append({"rho": "–" if _nan(r["rho"]) else f"{r['rho']:.2f}",
                              "modal": f"{num_sig(r['modal_answer'])} in {pct(r['modal_share'])}",
                              "flat": (not _nan(r["rho"]) and r["rho"] < 0.3) or r["modal_share"] >= 0.5})
            track.append({"family": fam_name(fam_), "cells": cells})
        track.sort(key=lambda t: t["family"])
    return {"available": True, "rows": rows, "models": models,
            "totals": [int(tot.get(m, 0)) for m in models], "tracking": track}


def build_report(results_dir: str | Path, tasks_dir: str | Path, out_html: str | Path,
                 text_only_csv: str | Path | None = None, human_csv: str | Path | None = None,
                 *, embed_images: bool = False, title: str = "Calipers reliability report",
                 gallery_size: int = 6) -> Path:
    """Build the static report and return the output path."""
    results_dir, tasks_dir, out_html = Path(results_dir), Path(tasks_dir), Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    resp = stats.load_responses(results_dir / "responses.csv")
    tasks_path = tasks_dir / "tasks.jsonl"
    tasks = stats.load_tasks(tasks_path) if tasks_path.exists() else {}
    funnel_path = next((p for p in (results_dir / "funnel.json", tasks_dir / "funnel.json") if p.exists()), None)
    funnel = json.loads(funnel_path.read_text()) if funnel_path else None
    run_config = (json.loads((results_dir / "run_config.json").read_text())
                  if (results_dir / "run_config.json").exists() else None)

    prepared = stats.prepare_responses(resp)
    cert = stats.certificate(resp, tasks or None)
    summary = stats.model_family_summary(cert)
    audit = audit_mod.build_audit(cert, resp)
    overall_acc = summary[summary["family"] == "ALL"].set_index("model")["acc"]
    models = sorted(overall_acc.index, key=lambda m: (-(overall_acc[m] if not _nan(overall_acc[m]) else -1), m))
    families = sorted(set(cert["family"]), key=_fam_key)

    manifest = tasks_dir / "manifest.sha256"
    hashes = []
    if manifest.exists():
        hashes.append(("tasks manifest.sha256", _sha256(manifest)))
    elif tasks_path.exists():
        hashes.append(("tasks.jsonl", _sha256(tasks_path)))
    hashes.append(("responses.csv", _sha256(results_dir / "responses.csv")))
    gen_versions = sorted({str(t.get("generator_version")) for t in tasks.values() if t.get("generator_version")})

    o = audit["overall"]
    ctx = {
        "title": title,
        "n_items": o["n_items"],
        "n_tasks": cert["task_id"].nunique(),
        "n_models": len(models),
        "n_runs": audit["n_runs_mode"],
        "pilot": (audit["n_runs_mode"] or 0) < MIN_CERT_RUNS,
        "min_cert_runs": MIN_CERT_RUNS,
        "overall_acc": [{"model": m, "acc": pct(overall_acc[m])} for m in models],
        "flip_pct": pct(o["flip_share"]),
        "unstable_pct": pct(o["unstable_share"]),
        "headline": _headline(funnel, prepared, cert, audit, run_config),
        "funnel": _funnel(funnel),
        "heat": _heatmap(summary, models, families),
        "cert": _certificate(cert, summary, models),
        "flip": _flip(audit, models),
        "trap": _trap(resp, tasks, models),
        "text_only": _text_only(_read_csv(text_only_csv), cert, tasks, models),
        "human": _human(_read_csv(human_csv), cert, tasks, models),
        "dial": _dial(resp, tasks, models),
        "failures": _failures(resp, tasks, models),
        "gallery": _gallery(cert, tasks, models, tasks_dir, out_html.parent, embed_images, gallery_size),
        "hashes": [{"name": n, "short": h[:16], "full": h} for n, h in hashes],
        "gen_versions": ", ".join(gen_versions),
        "z": stats.Z95,
        "label_style": {k: v[0] for k, v in LABEL_STYLE.items()},
    }
    env = Environment(loader=FileSystemLoader(str(TEMPLATES)), autoescape=select_autoescape(["html"]),
                      trim_blocks=True, lstrip_blocks=True)
    ctx["font_css"] = font_css()
    out_html.write_text(env.get_template("report.html").render(**ctx), encoding="utf-8")
    return out_html


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build the Calipers static HTML report.")
    ap.add_argument("results_dir")
    ap.add_argument("tasks_dir")
    ap.add_argument("out_html")
    ap.add_argument("--text-only", dest="text_only")
    ap.add_argument("--human")
    ap.add_argument("--embed", action="store_true", help="embed strip images as base64")
    a = ap.parse_args(argv)
    print(build_report(a.results_dir, a.tasks_dir, a.out_html, a.text_only, a.human, embed_images=a.embed))


if __name__ == "__main__":
    main()
