# Mutation testing

Reproduce with one command: `calipers mutate --set final`. Results go to `results/mutation/`.

## Layer 1: wrong answers vs the three-way verification

For each of the 112 tasks in `tasks/final`, the stored answer was replaced by a plausible
wrong answer, and the task was verified again. Each task got 2–7 mutants, depending on its type:

| Mutant | What it simulates | Mutants | Rejected by V1 | Rejected by V2 | Killed |
|---|---|---|---|---|---|
| plus_2tol / minus_2tol | measurement slightly outside tolerance | 168 | 166 | 168 | 168 |
| double / half | scale slip (wrong box size or speed) | 156 | 156 | 156 | 156 |
| sign_flip | elevation vs depression | 82 | 82 | 82 | 82 |
| naive_calibration | answer key assumes 25 mm/s and 10 mm/mV | 14 | 14 | 14 | 14 |
| raw_qt | QT where QTc was asked | 14 | 13 | 14 | 14 |
| plus_one / minus_one | PVC miscount | 24 | 24 | 24 | 24 |
| flipped_label | wrong yes/no for the PR > 200 ms rule | 14 | 14 | 14 | 14 |
| **Total** | | **472** | **469 (99.4 %)** | **472 (100 %)** | **472 (100 %)** |

**Why it matters:** two independent checks each catch almost every wrong answer key. One re-derives
the answer from the signal with NeuroKit2; the other re-measures it from the image pixels. A wrong
answer would have to fool both.

**Caveat:** these are tasks that already passed V1–V3 with their true answers. The rate at which the
checks wrongly reject correct tasks is the funnel's rejection rate: 16 of 128 generated (12.5 %),
mostly QTc tasks where NeuroKit2's T-wave end disagrees.

## Layer 2: planted bugs vs the test suite

Each mutant is one exact edit that plants a realistic bug. Each is applied to a scratch copy of
the repository, and the full test suite is run against it.

| ID | Planted bug | Result |
|---|---|---|
| M01 | Truth: Bazett without the square root | killed |
| M02 | Truth: QT measured from the J point | killed |
| M03 | Truth: wrong rate constant | killed |
| M04 | Families: rate tolerance loses its 8 % term | killed |
| M05 | Families: AV-block rule inverted | killed |
| M06 | Grading: tolerance doubled | killed |
| M07 | Families: naive ST reading inverted | killed |
| M08 | Fairness: QTc questions where raw QT would pass no longer excluded | killed |
| M09 | Render: header always prints the standard setting | killed |
| M10 | Geometry: time axis ignores paper speed | killed |
| M11 | Geometry: voltage axis ignores gain | **survived at first**; killed after adding `test_voltage_axis_follows_gain` |
| M12 | Parser: takes the first ANSWER line instead of the last | killed |
| M13 | Parser: "depression" no longer makes the value negative | killed |
| M14 | Certificate: HARD threshold moved to 0.6 | killed |
| M15 | Flip audit: off-by-one in the hypergeometric tail | killed |
| M16 | V1: NeuroKit2 window 10x too lenient | killed |
| M17 | V2: pixel re-measurement always agrees | killed |
| M18 | V3: OCR mismatch ignored | killed |
| M19 | Failure analysis: calibration-trap category never assigned | killed |

**Score:** 19/19 after one fix. The first run scored 18/19.

**What the survivor taught us:** every render test used 10 mm/mV, and the renderer draws through
`RenderMeta.mv_to_y`. So a gain bug would have changed the picture and the expected positions
together, with no test noticing. The new test computes the expected pixel height independently
(y0 − mV × gain × px/mm) at 5, 10 and 20 mm/mV.

`tests/test_mutation.py` is excluded from mutant runs. It checks that every mutant pattern still
matches the source, so it would "kill" every mutant for the wrong reason.
