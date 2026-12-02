# Calipers module contract

Every module codes against `calipers/types.py`. Read it first. Do not edit it; if you need a
change, say so in your final report and work around it locally.

Conventions
- Times: seconds in code, milliseconds only in `Truth` and in question text/answers.
- Amplitudes: mV. Paper distances: mm. Pixels: top-left origin.
- Randomness: only `numpy.random.default_rng(seed)`. Same inputs must give byte-identical PNGs.
- No network calls outside `calipers/eval/adapters/`.
- Python 3.12+ compatible (workspace runs 3.13). Deps are pinned in `requirements.txt`; do not add new ones without saying so.
- Tests go in `tests/test_<module>.py` and must run offline with `pytest -q`.

## ECG paper geometry (fixed for every strip)
- `px_per_mm = 9.0`
- Layout left to right: 15 mm left margin (holds the calibration pulse), 150 mm of trace, 5 mm right margin.
  Width = 170 mm = 1530 px (must stay <= 1568 px).
- Layout top to bottom: 8 mm header band (text), then a 50 mm grid area that holds the trace.
  Height = 58 mm = 522 px.
- Grid covers the whole image below the header (and may cover the header too, style-dependent):
  1 mm minor lines `#F4B6B0`, 5 mm major lines `#E0605A`, background white or very light pink.
- Speed 25 mm/s -> trace shows 6.0 s; 50 mm/s -> 3.0 s. So `StripParams.duration_s = 150 / speed`.
- Gain 5, 10 or 20 mm/mV. Baseline `y0_px` is chosen so the whole trace fits in the grid area
  (renderer may shift baseline based on the signal's max/min; record it in `RenderMeta.y0_px`).
- Calibration pulse in the left margin: a rectangular step of 1 mV height and 0.2 s width
  (so 10 mm x 5 mm at 10 mm/mV and 25 mm/s), drawn in the trace colour, standing on the baseline.
- Header text exactly: `f"Lead II   {speed:g} mm/s   {gain:g} mm/mV"` (three spaces between fields),
  drawn in the header band, dark grey/black, legible to Tesseract at this resolution.
- Trace: black (or near-black per style), anti-aliased, ~2 px thick.
- `style` 0, 1, 2: small cosmetic variants only (e.g. background tint, line thickness 1.8-2.4 px,
  font). Must never change scale, speed, gain or the geometry above.

## gen/signal.py
```python
def generate(params: StripParams) -> Signal
def compute_truth(sig: Signal) -> Truth
```
- Beats are placed from `first_p_on_s` with RR = 60/hr_bpm (+ optional jitter). A beat index listed in
  `pvc_beats` is a PVC: it fires early at coupling 0.55-0.70 x RR (seeded), has no P wave, wide QRS
  (130-160 ms), discordant T, and is followed by a full compensatory pause (next sinus beat on the
  original sinus schedule).
- Exact fiducials: every wave has compact support or is truncated so it is exactly 0 outside
  [onset, offset]. `BeatFiducials` holds those onsets/offsets. No wave may overlap another wave of the
  same beat or the next beat (constraints: T end < next P onset - 40 ms; T onset >= J + 80 ms).
- `st_mv` is a level shift of the ST segment from J to T onset (and blended into T), so that the clean
  signal at J+60 ms minus the PR-segment baseline equals `st_mv` exactly.
- Beats whose waves would run past the strip end are dropped or fully contained; `n_beats` counts beats
  whose QRS onset lies inside [0, duration_s].
- `Truth` is computed from fiducials only: PR, QRS, QT averaged over N beats; rate and RR over
  consecutive N-N intervals that have no PVC between them.

## gen/render.py
```python
def render(sig: Signal, speed_mm_s: float = 25, gain_mm_mv: float = 10, style: int = 0
           ) -> tuple["PIL.Image.Image", RenderMeta]
def save_png(img, path) -> None   # deterministic bytes: no timestamps / metadata chunks
```

## gen/families.py
```python
FAMILIES = ("F1","F2","F3","F4","F5","F6","F7","F8")
@dataclass class TaskSpec: family: str; seed: int; params: StripParams; speed_mm_s: float; gain_mm_mv: float; style: int; difficulty: int
def sample_spec(family: str, seed: int, difficulty: int = 1) -> TaskSpec
def make_question(spec: TaskSpec, truth: Truth) -> Question | None   # None = this seed violates a fairness rule, skip it
def is_correct(question: Question, parsed) -> bool
```

## validate/
```python
def nk_check(sig: Signal, truth: Truth, question: Question) -> CheckResult          # nk_check.py
def pixel_check(img, meta: RenderMeta, sig: Signal, truth: Truth, question: Question) -> CheckResult   # pixel_check.py
def ocr_check(img, meta: RenderMeta) -> CheckResult                               # ocr_check.py
def validate_task(sig, truth, question, img, meta) -> list[CheckResult]            # run.py
```

## eval/
```python
class Adapter(Protocol):
    name: str               # e.g. "gemini-3.8-flash"
    def call(self, image_png: bytes | None, prompt: str) -> ModelReply
def build_prompt(question: Question, with_image: bool = True) -> str     # prompt.py
def parse_answer(text: str, question: Question) -> float | int | str | None   # parse.py
```

## Task record (one line of tasks/<set>/tasks.jsonl)
`task_id, seed, family, difficulty, image (relative path), question, answer, answer_type, unit,
tolerance_abs, labels, speed_mm_s, gain_mm_mv, style, params, truth, checks, generator_version`
