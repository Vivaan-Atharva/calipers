# Validation (V1-V3)

`run.validate_task` runs all three checks; a crash becomes `ok=False, reason="error:<Type>"`. The checked quantity comes from `measure` (rate, pr, qrs,
qtc, pr_rule, st, pvc, r_amp), else `question.sub`, else the family, else the F8 unit and text.

## V1 `v1_neurokit` (signal)
NeuroKit2 re-measures `sig.mv`. The strip is tiled 3x (outer copies ramped) and only middle-copy
beats count. Delineation tries dwt, then cwt, then peak. P/T waves under 0.025 mV (or 4 noise SD)
are discarded, because dwt picks the flat PR segment when PR > ~250 ms. Medians over normal beats.
Pass: |NK - answer| <= tolerance, widened on the bias side by the dwt bias (cap 1.5x tolerance).
Bias on 120 stub strips, median (p05..p95):

| interval | bias ms | allowed |
|---|---|---|
| PR  | -10.0 (-19.5..-3.2) | -30..+20 |
| QRS | -8.0 (-19.5..+13.1) | -28..+20 |
| QT  | -23.5 (-38.1..-10.2) | QTc -52.5..+35 |

P onset is found about 12 ms late, T end about 20 ms early. Reasons: `nk_failed`,
`disagree:<measure>`.

## V2 `v2_pixels` (image)
Ink is max(R,G,B) < 215, which drops every grid colour. Each column gives an ink-weighted
centroid; mm convert to mV and s through RenderMeta.
- a. Centroid-to-curve distance over the stroke width, after a <= 1 px shift: RMS <= 0.25 mm,
  correlation >= 0.98, no empty or edge columns, trace inside the grid.
- b. Calipers within tolerance. QRS = steep, sharp deflections. Baseline from the flattest
  40 ms before each QRS. Edges at max(0.18 mm, 3 noise SD), extrapolated to zero. Stub medians:
  PR -5, QRS -9, QTc -16 ms.
- c. Calibration pulse: gain +-0.3 mm tall, 0.2 s x speed +-0.3 mm wide.
- d. P (PR) and T (QT) at least 0.5 mm tall.

Reasons: `trace_missing_or_clipped`, `reconstruction_mismatch`, `cal_pulse_mismatch`,
`disagree:<m>`, `not_visible:<wave>`.

## V3 `v3_ocr` (header)
The padded header crop goes to max-channel grey (grid vanishes), is binarised, upscaled 3x and
read by Tesseract `--psm 7` (with fallbacks). A tolerant regex parses speed and gain. Reasons:
`ocr_unreadable`, `ocr_mismatch`.

## Known failure modes
- A tall T plus ST beside a low, wide QRS (R < 2x T) can be counted as a beat (F7, QTc).
- Q/S waves under 0.5 mm make visible QRS edges 10-20 ms short.
- QTc carries the largest bias. A long, shallow T tail fails.
- Broad stub sweep: 7% of correct tasks fail. Real generator (48 tasks): 2%.
