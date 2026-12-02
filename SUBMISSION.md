# Calipers: submission kit

Everything to paste into the hack2skill form and the PPT template. All numbers come from
`results/final` (Gemini 3.5 Flash-Lite, 112 tasks × 10 runs) and the pilot.

## Form fields

**Challenges:** Track 2: Visual Problem & Model Evaluation

**Prototype Brief** (997 of 1024 characters):

Calipers is a verified task factory for a visual skill that matters: measuring an ECG strip. Code draws each strip from a parametric signal, so every answer (rate, PR, QRS, QTc, ST shift, PVC count, calibration traps) is exact by construction. Each task ships only if three independent checks agree: NeuroKit2 re-delineation, re-measurement from the image pixels, and OCR of the printed calibration. Of 128 tasks, 112 passed, and the checks rejected all 472 wrong answer keys in mutation testing. Every model answers each task 10 times, and Wilson intervals certify items HARD, EASY or UNSTABLE. Finding: Gemini 3.5 Flash-Lite counts PVCs (96%) but does not measure small intervals. It answers PR = 160 ms in 97% of runs and QRS = 80 ms in 93%, the textbook normals, whatever the strip shows. 37% of items are UNSTABLE, and 35% of the items a 3-run eval would call failures are not reliably failed. A difficulty dial generates verified tasks at a chosen failure rate. Fully reproducible in Docker.

**Technology Stack being used** (982 of 1024 characters):

Python 3.12. NumPy and SciPy for the parametric ECG generator (compact-support waves, exact fiducials, 1 µV quantisation for cross-platform identical images). Pillow for rendering standard ECG paper (25/50 mm/s, 5/10/20 mm/mV). NeuroKit2 for independent delineation (check V1), NumPy pixel-trace re-measurement (V2), and Tesseract via pytesseract for OCR of printed calibration (V3). httpx adapters for free vision-language models: Gemini 3.5 Flash-Lite and 3.8 Flash (Google AI Studio), Qwen 3.8 27B (Groq), Nemotron 3.5 Super VL (OpenRouter), Qwen3-VL 8B (Ollama, local). Quota-aware scheduler with a sha256 response cache and resume. pandas and SciPy for Wilson intervals, the hypergeometric 3-run flip audit, and logistic fits for the difficulty dial. Jinja2 for a static HTML report and a self-contained demo page with on-screen calipers. pytest (758 tests) plus a mutation-testing harness. Docker (python:3.12-slim) with a rebuild check that reproduces every task identically.

**GitHub Public Repository Link:** https://github.com/Vivaan-Atharva/calipers (after you push it; see below)

## Slide content (one block per slide; fit it into the template)

1. **Title.** Calipers: can vision-language models measure an ECG? Team ByteMe, Track 2.
2. **Problem.** Models are now asked to read medical strips, charts and gauges. Benchmarks have
   hand-labelled answers (some "model errors" are label errors) and run each item once or 3 times
   (some "failures" are noise).
3. **What we built.** A task factory: parametric ECG signal → standard ECG paper image → question
   with an exact code-computed answer and tolerance. 8 question types: rate, PR, QRS, QTc,
   AV-block rule, ST shift, PVC count, and calibration traps (non-standard speed or gain printed
   only on the strip).
4. **Verification.** Three independent checks per task: NeuroKit2, pixel re-measurement, OCR.
   128 generated → 112 shipped (88 %). Mutation testing: 472/472 wrong answer keys rejected;
   19/19 planted code bugs caught. Docker rebuild reproduces every task identically.
5. **Reliability certificate.** 10 runs per item, Wilson 95 % interval: HARD 45, EASY 26,
   UNSTABLE 41 (37 %). A 3-run eval flips 6 % of verdicts. 35 % of 3-run "failures" are not
   certified HARD.
6. **Headline finding.** The model reads big things and recites small ones:
   - PVC count 96 % correct.
   - PR: says 160 ms in 97 % of runs (ρ = 0.01).
   - QRS: says 80 ms in 93 % (ρ = 0.21).

   These are the textbook normals; 29 % of all wrong answers are such stock answers. Use the
   report's "Does the answer follow the strip?" table and one F2 example strip as visuals.
7. **More failure modes.** "300 ÷ big boxes" rate shortcut (39 runs); ST sign flips (49 runs);
   PR > 200 ms rule at 59 % (it can apply the rule but cannot measure its input). It does read the
   printed calibration: only 3 % naive answers on traps. Image vs text-only: +16 points.
8. **Difficulty dial.** Same strips, one knob easy → hard (noise, P-wave height, PR margin). A
   logistic fit per model gives the setting for a target failure rate, and `calipers dial target`
   generates verified tasks there. Verification stops at noise ≥ 0.06 mV, and the factory refuses
   to ship beyond that.
9. **Reproduce it.** `docker build -t calipers .` → `docker run --rm calipers rebuild --set final`
   → REBUILD OK. One command each for eval, certify, report, demo and mutate. ₹0 budget, free tiers only.
10. **Limits and next.** Synthetic single-lead strips; free-tier models; one model with 10 runs.
    Next: more models with 10 runs, a 12-lead layout, and a human baseline with clinicians.

## Demo video script (about 3½ minutes)

1. **0:00–0:20.** "Can AI read an ECG? We built a factory that answers that with exact answers and
   verified tasks." Show the title slide.
2. **0:20–1:00.** Terminal: `calipers build --set demo --n 1 --difficulty 1 --force`. Show the funnel
   line, then open one PNG. Say: every answer is computed from the signal, not labelled by hand.
3. **1:00–1:40.** `calipers demo --seed 4417 --family F8`, then open `demo_out/index.html`. Drag the
   calipers across one R-R interval; reveal the answer; point at the three green checks.
4. **1:40–2:30.** Open `results/final/report.html`. Show the certificate bar (37 % UNSTABLE), the
   flip audit, then the "Does the answer follow the strip?" table: 160 ms in 97 % of runs.
   Scroll to the F2 example where the true PR is 256 ms and the model says 160.
5. **2:30–3:00.** `calipers mutate --layer code` (pre-recorded is fine; it takes about 5 minutes):
   19/19 killed. Mention 472/472 wrong answers rejected.
6. **3:00–3:30.** `docker run --rm calipers rebuild --set final` → REBUILD OK. Close: "Verified tasks,
   certified results, and a finding: today's models recite textbook values instead of measuring."

## Push the repo to GitHub (your account)

```bash
cd ~/calipers
git init -b main
git add .
git status --short | grep -E "\.env|keys" && echo "STOP: a secret file is staged"
git commit -m "Calipers: verified ECG measurement tasks with a reliability certificate"
```
Create an empty public repo named `calipers` at github.com/new (no README), then:
```bash
git remote add origin https://github.com/Vivaan-Atharva/calipers.git
git push -u origin main
```
`.env`, `keys.sh`, `results/*/raw/` and budget files are git-ignored. Results CSVs and reports
are included, because they are the sample outputs judges ask for.
