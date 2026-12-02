"""Shared data contract for every Calipers module.

All times are in SECONDS inside the code and in MILLISECONDS only in Truth / questions.
All amplitudes are in millivolts (mV). Images are PIL images; pixel origin is top-left.
Do not change field names without updating CONTRACT.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Literal, Optional

import numpy as np

BeatKind = Literal["N", "V"]  # N = normal sinus beat, V = premature ventricular beat (PVC)
AnswerType = Literal["number", "integer", "label"]

GENERATOR_VERSION = "0.1.0"


@dataclass
class StripParams:
    """Everything needed to reproduce one strip's signal. Units in the field names."""
    seed: int
    duration_s: float = 6.0          # 6 s at 25 mm/s; 3 s at 50 mm/s
    fs: int = 1000                   # samples per second
    hr_bpm: float = 75.0             # underlying sinus rate (normal-to-normal)
    pr_ms: float = 160.0             # P onset -> QRS onset (normal beats)
    p_dur_ms: float = 100.0          # P onset -> P offset
    qrs_ms: float = 90.0             # QRS onset -> J point
    qt_ms: float = 380.0             # QRS onset -> T end
    p_amp_mv: float = 0.15
    q_amp_mv: float = -0.10
    r_amp_mv: float = 1.20
    s_amp_mv: float = -0.25
    t_amp_mv: float = 0.30
    st_mv: float = 0.0               # ST level at J+60 ms relative to the PR-segment baseline
    pvc_beats: tuple[int, ...] = ()  # 0-based indices of beats that are PVCs
    rr_jitter_ms: float = 0.0        # SD of sinus RR variability (keep 0 for rate questions)
    noise_mv: float = 0.0            # SD of white noise added to the drawn trace
    wander_mv: float = 0.0           # amplitude of sinusoidal baseline wander
    wander_hz: float = 0.25
    first_p_on_s: float = 0.30       # time of the first P onset (first beat)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["pvc_beats"] = list(self.pvc_beats)
        return d


@dataclass
class BeatFiducials:
    """Ground-truth landmarks of one beat, in seconds from strip start.

    For N beats every field is set. For V beats p_on/p_off are None.
    By construction the signal is exactly at baseline (0 mV before ST/wander) outside the
    [p_on, p_off] and [qrs_on, t_end] supports, so these are exact, not estimates.
    """
    kind: BeatKind
    p_on: Optional[float]
    p_off: Optional[float]
    qrs_on: float
    r_peak: float
    j: float
    t_on: float
    t_end: float


@dataclass
class Signal:
    params: StripParams
    t: np.ndarray            # shape (n,), seconds, t[0] = 0
    clean_mv: np.ndarray     # noiseless, no wander: the ground-truth waveform
    mv: np.ndarray           # what is drawn: clean + wander + noise
    wander_mv: np.ndarray    # the wander component alone
    beats: list[BeatFiducials]


@dataclass
class Truth:
    """Measurements computed from the generator's fiducials (never from the image)."""
    rate_bpm: float          # 60 / mean normal-to-normal RR (seconds)
    rr_s: float              # mean normal-to-normal RR
    pr_ms: float             # mean over normal beats
    qrs_ms: float            # mean over normal beats
    qt_ms: float             # mean over normal beats
    qtc_ms: float            # Bazett: qt_ms / sqrt(rr_s)
    st_mv: float             # clean signal at J+60 ms minus mean of PR segment, mean over N beats
    pvc_count: int
    n_beats: int             # beats whose QRS onset lies inside the drawn strip

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RenderMeta:
    """How the strip was drawn. Pixel coordinates refer to the saved PNG."""
    width_px: int
    height_px: int
    px_per_mm: float
    speed_mm_s: float            # 25 or 50
    gain_mm_mv: float            # 5, 10 or 20
    x0_px: float                 # x pixel where trace time = trace_t0_s
    y0_px: float                 # y pixel of 0 mV (signal baseline before wander)
    trace_t0_s: float
    trace_t1_s: float
    cal_pulse_bbox_px: tuple[int, int, int, int]   # (left, top, right, bottom)
    header_text: str             # e.g. "Lead II   25 mm/s   10 mm/mV"
    header_bbox_px: tuple[int, int, int, int]
    style: int                   # 0, 1 or 2
    trace_rgb: tuple[int, int, int] = (0, 0, 0)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["cal_pulse_bbox_px"] = list(self.cal_pulse_bbox_px)
        d["header_bbox_px"] = list(self.header_bbox_px)
        d["trace_rgb"] = list(self.trace_rgb)
        return d

    def t_to_x(self, t_s: float) -> float:
        return self.x0_px + (t_s - self.trace_t0_s) * self.speed_mm_s * self.px_per_mm

    def mv_to_y(self, mv: float) -> float:
        return self.y0_px - mv * self.gain_mm_mv * self.px_per_mm


@dataclass
class Question:
    family: str                  # "F1".."F8"
    text: str                    # question shown to the model (no answer leakage)
    answer: float | int | str
    answer_type: AnswerType
    unit: str                    # "bpm", "ms", "mm", "beats", "" for labels
    tolerance_abs: float         # 0.0 means exact match
    labels: tuple[str, ...] = () # allowed labels for answer_type == "label"


@dataclass
class CheckResult:
    name: str                    # "v1_neurokit", "v2_pixels", "v3_ocr"
    ok: bool
    reason: str = ""             # short machine-readable reason when not ok
    details: dict = field(default_factory=dict)


@dataclass
class ModelReply:
    text: str
    finish_reason: str           # normalised: "stop", "length", "error", "other"
    latency_s: float
    raw: dict = field(default_factory=dict)
    usage: dict = field(default_factory=dict)
    error: str = ""
