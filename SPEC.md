# SPEC.md — Calipers

Innodata AI Hackathon 2026 · Track 2: Visual Task Factory · Team of 2 · Budget ₹0

## 1. Goal

Calipers generates fresh ECG rhythm-strip tasks whose measurements are known exactly, checks every task three independent ways, evaluates multimodal models on them, and certifies which model failures are real rather than re-roll noise.

Two deliverables matter most:

1. **The factory**: seed → ECG signal (all wave timings known) → strip image on standard ECG paper → question → answer computed by code → three-way validation → task package.
2. **The certificate**: each (task, model) pair is answered n = 10 times; every task gets a reliability label (HARD / UNSTABLE / EASY) with a confidence interval; a "3-run flip audit" shows how often the common 3-rollout rule mislabels tasks.

Non-goals: no diagnosis or clinical claims (this is an evaluation tool); no 12-lead layout in round one; no paid APIs; no hosted backend.

## 2. Demo journey (must work end to end)

| # | Step | Real / cached | Fallback |
|---|---|---|---|
| 1 | `calipers demo --seed 4417` builds a new task (< 1 s) and opens `demo/index.html` | Real | Pre-built seed |
| 2 | The three checks show green: generator = NeuroKit2 = pixels; OCR reads the calibration text | Real (< 3 s) | Cached check results |
| 3 | A judge measures with the on-screen ruler (HTML/JS overlay, 1 mm grid) | Real | — |
| 4 | One model answers live (Gemini 3.5 Flash-Lite or Groq Scout; 30 s timeout) | Real call | Cached response for that seed |
| 5 | Certificate card for a task: dot plot of 10 runs per model, Wilson CI bar, label stamp | Cached batch results | Static PNG |
| 6 | Flip-audit chart: share of tasks whose 3-run "stumped" label flips | Cached batch results | Slide |

## 3. Stack (use only these; ask before adding a library)

Python 3.12 · numpy · scipy · matplotlib · Pillow · opencv-python-headless · neurokit2 · pytesseract (+ tesseract binary) · httpx · pydantic · typer · jinja2 · pytest. Docker. Pin exact versions in `requirements.txt` on day 1.

## 4. Repository layout

```
calipers/
  cli.py                  # typer app: build, check, eval, certify, report, rebuild, demo
  gen/
    signal.py             # parametric ECG signal + fiducials (ground truth)
    render.py             # strip renderer on mm grid
    families.py           # question families, tolerances, exclusion margins  [WRITE BY HAND]
    task.py               # task assembly, seeds, generator version, metadata
  validate/
    nk_check.py           # V1: NeuroKit2 re-delineation on the signal
    pixel_check.py        # V2: trace extracted from pixels vs signal
    ocr_check.py          # V3: Tesseract reads calibration text
    run.py                # runs all checks, writes check results, rejects with reasons
  eval/
    adapters/gemini.py groq.py ollama.py openrouter.py
    prompt.py             # prompt templates (image + text; text-only baseline)
    parse.py              # strict ANSWER: line parser   [WRITE BY HAND]
    scheduler.py          # per-model daily budgets, queue, resume, backoff
    run.py
  certify/
    stats.py              # Wilson CI, labels, hypergeometric flip probability  [WRITE BY HAND]
    audit.py              # 3-run flip audit, agreement rates, wrong-answer consistency
  report/
    build.py, templates/  # static HTML report
  demo/                   # index.html + ruler.js
tasks/final/              # tasks.jsonl, images/, manifest.sha256
results/final/            # responses.csv, raw/*.json, run_config.json, certificate.csv, audit.json
tests/
Dockerfile  requirements.txt  README.md  SPEC.md
```

## 5. Generator (gen/signal.py)

**Signal model.** Sampling rate 1000 Hz. Each beat is a sum of Gaussians: P, Q, R, S, and an asymmetric T (two half-Gaussians, σ_rise and σ_fall). Baseline = 0 mV plus optional wander (≤ 0.05 mV, < 0.5 Hz) and white noise (≤ 0.02 mV).

**Fiducials by construction** (a wave's visible extent is μ ± 3σ):

- P onset = μ_P − 3σ_P
- QRS onset = μ_Q − 3σ_Q
- J point = μ_S + 3σ_S
- T end = μ_T + 3σ_T,fall

**Ground truth.** PR = QRS onset − P onset. QRS = J − QRS onset. QT = T end − QRS onset. RR = distance between successive R peaks. Rate = 60 / mean RR (s). QTc (Bazett) = QT / √RR(s).

**Sampling.** Sample the target intervals first, then place the Gaussians so the fiducials land exactly on the targets. Physiological ranges: rate 45–140 bpm, PR 100–320 ms, QRS 70–160 ms, QT 280–560 ms.

**Constraints** (reject and resample if any fails):

- T end < next P onset − 40 ms
- T onset > J + 80 ms (so J + 60 ms lies on the ST plateau)
- the trace never clips the drawing area

**ST deviation.** A smooth plateau of height `st_mv` between J and T onset. Truth = signal(J + 60 ms) − mean baseline over the PR segment, computed from the clean signal.

**Premature beats (PVC).** Coupling interval 0.55–0.7 × RR, QRS 130–160 ms, no P wave, T wave opposite in polarity to the QRS, full compensatory pause.

**Reproducibility.** Every random draw comes from `numpy.random.default_rng(seed)`. Store `seed`, `generator_version` and the full parameter dict with each task.

## 6. Renderer (gen/render.py)

- **Paper.** Standard ECG paper: 1 mm minor grid (#F4B6B0) and 5 mm major grid (#E0605A). Black trace. A calibration pulse at the left: 1 mV tall by 0.2 s wide, drawn at the strip's gain and speed. Header text, e.g. `Lead II   25 mm/s   10 mm/mV`.
- **Size.** Default strip: 6 s at 25 mm/s (150 mm of trace). 50 mm/s strips show 3 s. About 9 px/mm, so the long edge is **≤ 1568 px** (Claude downscales anything above that; never let a provider resize).
- **Styles.** Three visual styles (line weight, grid tint, font), varied by seed and recorded with the task.
- **Leakage guards.** Never print measurements on the strip. Strip PNG metadata. Random task IDs.

## 7. Question families (gen/families.py) — write by hand

The initial tolerances below are calibrated with the human pilot (Task T12) and then frozen.

| ID | Question type | Answer | Initial tolerance | Fairness rule |
|---|---|---|---|---|
| F1 | Ventricular rate | bpm | ±7 bpm or ±8 %, whichever is larger | Regular rhythm only |
| F2 | PR interval | ms | ±20 ms | P waves clearly visible |
| F3 | QRS duration | ms | ±20 ms | — |
| F4 | QTc by Bazett (formula stated in the prompt) | ms | ±35 ms | Only rates where \|QTc − QT\| ≥ 2 × tolerance, so the uncorrected-QT mistake falls outside |
| F5 | Rule: "PR > 200 ms means first-degree AV block. Present?" | yes/no | exact | Exclude \|PR − 200\| < 40 ms |
| F6 | ST deviation at J + 60 ms | mm, signed | ±0.5 mm | \|st\| ∈ {0, 1, 1.5, 2, 3} mm only |
| F7 | Premature beats in the strip | integer | exact | PVC morphology clearly distinct |
| F8 | Calibration trap: F1, F2 or F4 on a 50 mm/s or 5/20 mm/mV strip (stated only on the strip, never in the question) | as base family | as base family | Calibration text must pass OCR |

**Difficulty settings** (each recorded per task): noise, wander, gain, speed, style, borderline distance (always outside the exclusion margin), PVC count.

**Answer types** follow the New York task format: `number`, `integer` or `label`; `tolerance_abs` is in the answer's unit.

## 8. Validation (validate/) — a task ships only if every check passes

- **V1 (NeuroKit2).** Run `nk.ecg_delineate` on the clean signal. P onset, QRS onset, J and T end must agree with the generator's fiducials within half the family tolerance. If they disagree, reject with reason `v1_disagree:<wave>`.
- **V2 (pixels).** Extract the black trace from the PNG (column-wise median of dark pixels), convert px to mV and ms using the calibration pulse found in the image, then:
  - correlation with the resampled signal ≥ 0.98;
  - RR from pixel R peaks within ±1 px;
  - calibration pulse 10.0 ± 0.2 mm at 10 mm/mV.
- **V3 (OCR).** Tesseract reads the speed and gain text exactly.
- **V4 (needs the image).** Recorded in evaluation: text-only baseline accuracy is reported and must be near chance (§9).

**Funnel.** Log every rejection with its reason to `results/final/funnel.json`.

**Hand check.** Both teammates review each reported task and write one line per task in the README.

## 9. Evaluation (eval/)

**Models (free).** Daily limits must be confirmed in each console on day 1.

| Key | Model | Provider | Budget |
|---|---|---|---|
| g38 | gemini-3.8-flash | Gemini API, two keys (one per teammate's project) | 20 RPD per project; schedule after 13:30 IST, when the quota resets at midnight Pacific |
| g35l | gemini-3.5-flash-lite | Gemini API | 500 RPD |
| scout | meta-llama/llama-4-scout-17b-16e-instruct | Groq | 30 RPM, ~1,000 RPD |
| qwen | qwen3-vl:8b | Ollama on the Mac (`host.docker.internal:11434` from Docker) | unlimited, slow (run overnight) |
| nemo | Nemotron 3.5 Super VL (free) | OpenRouter | 50 RPD |
| (opt) | anthropic/claude-haiku-5.5, openai/gpt-6-luna | OpenRouter | only if the organisers provide credits |

**Prompt.** Image first, then:

> This is a lead II ECG rhythm strip. Paper speed and gain are printed on the strip. {question} Explain briefly, then end with one final line exactly: ANSWER: <value>

For yes/no questions the final line is `ANSWER: yes` or `ANSWER: no`.

**Text-only baseline.** The same question without the image, with "You cannot see the image; give your best estimate."

**Settings** (record actual values in `run_config.json`):

- temperature 0 where the API accepts it; otherwise record "not settable";
- highest free reasoning level (Gemini thinking `high`; Qwen default thinking; Scout has no reasoning);
- max_tokens 8192.

**Robustness.**

- Retry 429 / 5xx / timeouts with exponential backoff.
- Require `finish_reason == stop`; on truncation, raise max_tokens and re-run every task for that model.
- Log every raw response. Never pick a best-of.

**Scheduler.**

- Per-model queue with a daily budget.
- Cache keyed by sha256(task_id, model, run_idx, prompt_version, settings).
- Kill-safe and resumable; a cache hit never re-calls the API.

**Outputs.** `responses.csv` columns: model, task_id, run_idx, status, parsed, question_type, response, ref_answer, correct, finish_reason, error.

## 10. Certificate (certify/) — write by hand

For each (task, model) with k correct out of n runs (default n = 10):

- **Wilson 95 % CI** for p = k / n.
- **Label.** HARD if CI upper < 0.5; EASY if CI lower > 0.5; otherwise UNSTABLE.
- **3-run flip probability.** Under the New York rule, a task is "stumped" if the model fails ≥ 2 of 3 runs. With X ~ Hypergeometric(N = n, K = k, draws = 3), the probability that a random 3-run subset says "stumped" is P(X ≤ 1). The flip probability is the chance that this 3-run label differs from the n-run majority label (stumped if k < n/2). Exact computation; no extra API calls.
- **Agreement.** Share of tasks where all n runs give the same parsed answer.
- **Wrong-answer consistency.** For failing runs, is the wrong value consistent (spread within the tolerance) or scattered? This separates a systematic misreading from noise.
- **Optional stretch.** A difficulty model across all five models (logistic regression with item and model effects).

**Outputs.** `certificate.csv` (task × model: k, n, CI, label, flip probability) and `audit.json` (headline numbers).

## 11. Report (report/)

A static `report/index.html`, also published to GitHub Pages, containing:

- the funnel and validator agreement;
- accuracy per family × model with CIs;
- certificate label distribution per model;
- the flip-audit headline;
- humans vs models vs text-only;
- a gallery of 3 stumped tasks (image, question, reference answer, each model's answers);
- calls used per model and cost (₹0);
- the reproducibility hash.

Design: ECG-paper visual language; monospaced numbers; no gradients or emoji headings.

## 12. Docker and CLI

- **Dockerfile** at the repo root: python:3.12-slim plus tesseract-ocr. Keys enter only as environment variables (GEMINI_API_KEY, GEMINI_API_KEY_2, GROQ_API_KEY, OPENROUTER_API_KEY). Never copy `.env` into the image.
- **Commands.** `calipers build --n 200 --seed 1`, `check`, `eval --models g35l,scout --runs 10`, `certify`, `report`, `rebuild --set final`, `demo --seed N`.
- **Rebuild.** `docker run --rm -v $PWD/out:/out calipers rebuild --set final` must reproduce `tasks/final` byte-identically (compare against `manifest.sha256`).

## 13. Checks per component — "done" means the command passes

| Component | Check |
|---|---|
| Signal | `pytest tests/test_signal.py`: intervals from fiducials equal targets ±1 ms; 500 random seeds produce no constraint violations |
| Render | `pytest tests/test_render.py`: long edge ≤ 1568 px; px/mm within 0.5 % of nominal; calibration pulse detected at 10.0 ± 0.2 mm |
| V1 | `pytest tests/test_nk_check.py`: ≥ 95 % of 200 generated tasks agree; disagreeing tasks rejected with reasons |
| V2 | `pytest tests/test_pixel_check.py`: correlation ≥ 0.98 on all accepted tasks; one deliberately corrupted image is rejected |
| V3 | `pytest tests/test_ocr_check.py`: calibration text read exactly on 100 % of tasks |
| Parser | `pytest tests/test_parse.py`: 30 hand-written reply strings, including messy ones |
| Adapters | `calipers eval --models <m> --limit 2`: parsed answers present, finish_reason = stop, raw replies logged |
| Scheduler | Kill the process mid-run, restart, confirm zero duplicate API calls (count cache hits) |
| Stats | `pytest tests/test_stats.py`: hand-computed Wilson CIs and flip probabilities for 6 synthetic k/n cases |
| Rebuild | Docker rebuild hash equals `manifest.sha256` on the other teammate's laptop |
| Report | Opens; screenshot reviewed by both teammates |

## 14. README sections (format from New York's Track 2 brief; also check the India dashboard template)

- Problem statement
- How the pipeline works
- Reported folders (exact paths)
- Pilot results and the generator changes they caused
- Run in Docker
- Hand check (one line per reported task)
- Key findings
- Why models fail
- Reused components (NeuroKit2, matplotlib, OpenCV, Tesseract; ECG-Image-Kit only if used)
- Manual interventions
- Limitations
- AI-assistance disclosure
- Each member's contribution

## 15. Write by hand vs AI-assisted

- **Write by hand**, then have the AI write the tests: `families.py` (tolerances and fairness rules), `parse.py`, `certify/stats.py`. Judges will ask how these work; both of you must be able to explain them.
- **AI-assisted is fine** for the renderer, adapters, scheduler, report HTML, demo page, Dockerfile and CLI glue.
