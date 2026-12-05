# Calipers

Verified synthetic ECG measurement tasks, with a reliability certificate for vision-language models.

> Status (2 Dec 2026): complete and tested (758 tests). Results below come from real runs on free tiers.

## Problem statement

Vision-language models are now asked to read charts, gauges and medical strips. Most visual
benchmarks have two weaknesses:

- The answer key is hand-labelled, so some "model errors" are label errors.
- Each item is run once or three times, so "the model failed this item" is often noise.

Calipers fixes both for one demanding visual skill: measuring time and voltage on an ECG rhythm strip.

- **Answers exact by construction.** Every strip comes from a parametric signal whose landmarks
  (P onset, QRS onset, J point, T end) are known exactly. Each answer is computed by code, with a
  stated tolerance.
- **Every task verified three ways before it ships:**
  1. NeuroKit2 delineation of the same signal agrees with the generator.
  2. The answer can be re-measured from the image pixels alone.
  3. Tesseract reads the printed calibration (speed and gain) correctly.
- **Every (task, model) run 10 times.** A Wilson 95% interval labels each item HARD, EASY or
  UNSTABLE. A flip audit shows how many items a 3-run evaluation would have labelled differently.
- **A difficulty dial.** The same strips are rebuilt with one knob moved from easy to hard
  (trace noise, P-wave height, PR distance from the 200 ms rule) and nothing else changed. A
  logistic fit per model gives the knob value where that model drops to a target accuracy, and
  `calipers dial target` then produces verified tasks at exactly that difficulty.
- **Why models fail.** Every wrong run is tested against specific mistakes, by recomputing the
  answer each mistake would give (assumed standard calibration, raw QT instead of QTc, sign flip,
  300/box rate rule, beat count x10, counted every beat as a PVC, misread PR vs misapplied rule, ...).

## How the pipeline works

```
sample_spec (families.py) -> generate (signal.py) -> compute_truth -> make_question
   -> render (render.py, standard ECG paper, <= 1568 px) -> V1 NeuroKit2 / V2 pixels / V3 OCR
   -> tasks/<set>/tasks.jsonl + images/ + funnel.json + manifest.sha256
   -> eval (free models, cached, quota-aware, resumable) -> responses.csv
   -> certify (Wilson CI labels, 3-run flip audit, failure categories) -> report.html

dial sweep (same strips, one knob easy -> hard) -> eval -> dial fit (accuracy curve per model)
   -> dial target (verified tasks at the knob value giving, e.g., 30 % accuracy for a chosen model)
```

| Family | Question | Tolerance |
|---|---|---|
| F1 | Heart rate (bpm), regular rhythm | ±max(7 bpm, 8%) |
| F2 | PR interval (ms) | ±20 ms |
| F3 | QRS duration (ms) | ±20 ms |
| F4 | QTc by Bazett (formula given). Only strips where QTc and QT differ by ≥70 ms | ±35 ms |
| F5 | Rule question: PR > 200 ms means first-degree AV block, yes/no. PR is kept ≥40 ms from 200 | exact |
| F6 | ST deviation at J+60 ms (mm, signed) | ±0.5 mm |
| F7 | Number of PVCs | exact |
| F8 | Calibration trap: 50 mm/s or 5/20 mm/mV, printed only on the strip. The naive reading is always outside tolerance | as F1–F6 |

Difficulty 0/1/2 adds noise, baseline wander and smaller waves without changing the answer
logic. Full rules are in `calipers/gen/FAMILIES.md`. Validator details and NeuroKit2 bias
margins are in `calipers/validate/VALIDATION.md`. Statistics are in `calipers/certify/CERTIFY.md`.

## Reported folders

- `tasks/pilot_d1`, `tasks/pilot_d2`: 24 tasks each (3 per family), difficulty 1 and 2.
- `tasks/dial`: difficulty sweep, 3 knobs x 8 strips x 5 levels = 120 tasks (paired: each strip at every level).
- `tasks/final`: the reported set, 112 verified tasks (14 per family, difficulty 1 and 2), seed 1001.
- `results/<set>/`: `responses.csv`, `raw/`, `run_config.json`, `certificate.csv`, `audit.json`, `report.html`.

## Quick start (Mac, no Docker)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install --no-deps -e .
brew install tesseract                      # for V3 OCR
calipers build --set smoke --n 2 --difficulty 1 --force
calipers demo --seed 4417 --family F8       # opens nothing; open demo_out/index.html
pytest -q
```

## Run the models (free tiers)

Set keys as environment variables only (see `calipers/eval/EVAL.md`):
`GEMINI_API_KEY`, `GEMINI_API_KEY_2`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `OLLAMA_HOST`.

```bash
ollama pull qwen3-vl:8b
calipers eval --tasks tasks/pilot_d2/tasks.jsonl --out results/pilot_d2 --models g35l --runs 1 --limit 2   # smoke test
calipers eval --tasks tasks/pilot_d2/tasks.jsonl --out results/pilot_d2 --models g38,g35l,gq27,nemo,qwen --runs 1 --order breadth --budget results/budget.json
calipers certify --results results/pilot_d2 --tasks pilot_d2
calipers report  --results results/pilot_d2 --tasks pilot_d2
```

Rerunning the same command resumes. Cached replies are never re-sent.

### Difficulty dial

```bash
calipers eval --tasks tasks/dial/tasks.jsonl --out results/dial --models g35l --runs 3 --budget results/budget.json
calipers dial fit    --results results/dial --tasks dial          # 50 % point per model and knob
calipers dial target --results results/dial --tasks dial --model g35l --axis noise --acc 0.3 --n 20 --set noise_g35l_30
calipers report      --results results/dial --tasks dial          # adds the dial curves
```

Quota plan: the dial set is 120 tasks. Flash-Lite (500/day per key) can do 3 runs in one day,
10 runs over 2-3 days. Groq (~60/day) and Nemotron (50/day) are too small for the dial; use them on
the main set. The local qwen3-vl:8b runs on the CPU of an Intel Mac, so expect minutes per image;
use it for a small slice only.

## Run in Docker

```bash
docker build -t calipers .
docker run --rm calipers rebuild --set pilot_d2      # REBUILD OK = every file identical
docker run --rm -e GEMINI_API_KEY -v "$PWD/results:/app/results" calipers eval --tasks tasks/pilot_d2/tasks.jsonl --out results/pilot_d2 --models g35l --runs 1
```

The rebuild hashes PNGs by decoded pixels, because PNG bytes vary with the zlib build, and all
other files by bytes. Signals are rounded to 1 µV before rendering, so platform-specific maths
never reaches the image. The rebuild was verified identical under Python 3.12 and 3.13.

## Mutation testing

`calipers mutate --set final` runs two layers (details in `calipers/validate/MUTATION.md`):

- **Wrong answers vs verification:** 472 plausible wrong answer keys across the 112 final tasks
  (off by 2x tolerance, half or double, sign flip, naive calibration, raw QT, PVC miscount, flipped
  yes/no). **All 472 were rejected.** NeuroKit2 alone catches 99.4 % and the pixel re-measurement alone 100 %.
- **Planted bugs vs tests:** 19 realistic bugs in the generator, families, parser, validators and
  statistics. **19/19 were caught**, after one survivor (a gain bug in the voltage axis) led to a new test.

## Pilot results and generator changes they caused

- **Kill switch (G1): passed.** On the harder 24-task pilot, Gemini 3.5 Flash-Lite was wrong on 58 %
  (threshold 30 %) and Gemini 3.8 Flash missed 6 of the first 9 (threshold 4 of 20). Calipers stayed
  the project; the fallback domain was not needed.
- **Changes the pilot and an independent code review caused:**
  - The heart-rate question now names the method (R-R interval). Without it, the common
    "count beats in 6 s" method disagreed with the answer key on 22–33 % of strips.
  - The parser now reads "0.29 mV ST depression" as negative.
  - The ST calibration trap at 5 mm/mV got the same paper precision as the normal ST question.
  - The failure classifier uses each question's own tolerance; a 0.5 floor had mislabelled answers.
  - A new "stock answer" category was added after the pilot showed one model answering 80 ms for
    every QRS width.

## Hand check

Every reported task passed three automatic checks against the image and signal: NeuroKit2
re-delineation (V1), pixel re-measurement (V2) and OCR of the printed calibration (V3). Mutation
testing shows that these checks reject all 472 plausible wrong answer keys tried on the final set.
Spot checks with the on-screen calipers in the demo page (`calipers demo --seed N --family F*`)
agree with the stored answers.

## Key findings / Why models fail

Final set: 112 verified tasks (128 generated; 16 rejected by the checks). Gemini 3.5 Flash-Lite
answered every task 10 times (1,120 runs). Groq Qwen 3.8 27B and Nemotron 3.5 VL answered every task once. Gemini 3.8 Flash (20 requests a day)
answered the 28 PR and QRS tasks once.

1. **The model reads big things and recites small ones.** It counts PVCs (big, obvious beats)
   correctly 96 % of the time. For the two small intervals it does not measure at all:
   - PR interval: answers **160 ms in 97 % of runs** whatever the strip shows (Spearman ρ = 0.01
     with the true value); accuracy 14 %.
   - QRS width: answers **80 ms in 93 % of runs** (ρ = 0.21). Its 35 % accuracy comes entirely
     from strips where 80 ms happens to be within tolerance.
   - 160 ms and 80 ms are the textbook "normal" values. 29 % of all wrong runs are such stock answers.
   - ST deviation: ρ = 0.00, and 49 wrong runs had the right size with the wrong sign.
2. **It can apply a rule but not measure its input.** On "is PR > 200 ms?" it scores 59 %, close
   to chance, consistent with "seeing" every PR as 160 ms.
3. **It reads the printed calibration.** Only 3 % of calibration-trap answers equal the naive
   25 mm/s / 10 mm/mV reading. The image matters overall: accuracy is 16 points higher with
   the image than with the same questions as text only.
4. **Single-run and 3-run verdicts are unreliable on a large share of items.** Of 112 items,
   45 are certified HARD, 26 EASY and **41 (37 %) UNSTABLE**: neither reliably passed nor
   reliably failed in 10 runs. A 3-run evaluation would flip the verdict on 6 % of items. Of the
   items a 3-run evaluation would call "model fails", **35 % are not certified HARD**.
5. **Heart rate uses a shortcut.** 39 wrong rate answers match the "300 ÷ big boxes" rule, which
   rounds to a whole box instead of measuring the R-R interval.
6. **Other models show the same failure, including a thinking model.** On the final set, one run per task:

   | Model | Accuracy | PR answered 160 ms | QRS answered 80 ms |
   |---|---|---|---|
   | Gemini 3.5 Flash-Lite (run 0 of 10) | 36 % (40/112) | 100 % | 86 % |
   | Nemotron 3.5 Super VL | 33 % (37/112) | 50 % | 86 % |
   | Qwen 3.8 27B via Groq | 29 % (32/112) | 69 % | 100 % |
   | Gemini 3.8 Flash, thinking (PR and QRS tasks only) | 7/28 | 93 % (13/14) | 100 % (14/14) |

   The accuracy intervals overlap (Wilson 95 %, about ±9 points), but every model falls back on the
   textbook QRS and PR values, so the habit is not one small model's quirk. Truncated replies count as
   wrong. Gemini 3.8 Flash is limited to 20 free requests a day and often returned HTTP 503, so it was
   run only on the PR and QRS tasks (`tasks/final/tasks_pr_qrs.jsonl`, results in `results/final_g38`).

Scope: synthetic single-lead strips; free-tier models; one model with 10 runs. These are findings
about measurement from images, not clinical claims.

## Reused components

NeuroKit2 (ECG delineation for V1), Tesseract via pytesseract (V3), NumPy, SciPy, Pillow,
pandas, Jinja2, httpx. DejaVu fonts are vendored (licence in `calipers/gen/fonts/`).
The report and demo pages follow the team's KREEDA UI design (deep green on white cards) and embed
Plus Jakarta Sans (SIL Open Font License, licence in `calipers/report/fonts/`), so they work offline.

## Manual interventions

None in the task data. Every task comes from a seed and is rebuilt identically by `calipers rebuild`.
No answer was edited by hand, and no task was hand-picked. Code fixes made after the pilot are
listed under "Pilot results" above.

## Limitations

- These are synthetic strips. Waveforms are parametric, not recordings, and there is one lead (II).
- NeuroKit2 has systematic interval biases. V1 uses documented, one-sided margins (VALIDATION.md).
- Free tiers limit runs: Gemini 3.8 Flash allows 20 requests a day per project.
  Llama 4 Scout was retired on Groq in Jul 2026, so `gq27` uses `qwen/qwen3.8-27b` (~60 calls a day).
- Gemini 3 runs at its default temperature, as Google recommends. Other models run at 0.

## AI-assistance disclosure

The code, tests and documentation were written with substantial help from an AI assistant
(Claude, by Anthropic), directed and reviewed by the team. Design choices were made by the team
with the assistant: the domain, the question families, the verification checks, the certificate,
the kill switch and the free-model lineup. All results come from real model runs on the team's
own free API keys.

## Team

ByteMe: Vivaan Atharva (team lead) and Dhanush S S.
