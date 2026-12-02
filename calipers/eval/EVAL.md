# Calipers evaluation

## Keys (environment only; never commit `.env`)

```
export GEMINI_API_KEY=...        # teammate 1's free project
export GEMINI_API_KEY_2=...      # teammate 2's project (fallback)
export GROQ_API_KEY=...
export OPENROUTER_API_KEY=...
export OLLAMA_HOST=http://localhost:11434   # in Docker: http://host.docker.internal:11434
ollama pull qwen3-vl:8b
```

## Models (`models.yaml`, checked 27 Nov 2026)

| key | model | free limit |
|---|---|---|
| g38 | gemini-3.8-flash, thinking high | 5 RPM, 20 RPD per project |
| g35l | gemini-3.5-flash-lite, thinking high | 10 RPM, 500 RPD per project |
| gq27 (alias `scout`) | qwen/qwen3.8-27b on Groq (Llama 4 Scout was shut down 17 Jul 2026) | 8K TPM / 200K TPD bind, ~60/day |
| qwen | qwen3-vl:8b via Ollama | unlimited, serial |
| nemo | nvidia/nemotron-3.5-super-vl:free on OpenRouter | 20 RPM, 50 RPD |

Gemini temperature is not sent (Google recommends default 1.0); others use 0. Gemini RPD resets at midnight Pacific (13:30 IST); the others reset on the UTC day.

## Run

```
python -m calipers.eval.run --tasks tasks/final/tasks.jsonl --out results/final \
    --models g35l,gq27 --runs 10 --dry-run        # plan + quota estimate, no calls
python -m calipers.eval.run --tasks tasks/final/tasks.jsonl --out results/final \
    --models g38,g35l,gq27,nemo,qwen --runs 10 --budget results/budget.json
```

- `--order depth` (default): all runs of a task first, so partial runs leave complete
  (task, model) groups for the certificate. `--order breadth`: run 0 of every task first (pilot).
- `--limit N` uses only the first N tasks. `--text-only` sends no image; give it its own `--out`.
- Use one `--budget` file for every run on the same machine, so quotas are not counted twice.

## Resume

Rerun the same command. Results are cached in `raw/<sha256>.json`, keyed by provider, model,
settings, prompt, image hash and run index; a cached non-error reply is never re-sent. When
every key slot of a model is exhausted, that model stops and reports how many items remain;
the others carry on. Rerun after the reset. Changing a setting (e.g. after truncation) gives
new keys, so those items run again.

## Outputs

- `responses.csv` is rebuilt from `raw/` on every run.
- `status` is one of:
  - `ok`
  - `unparsed`: no usable ANSWER line; counts as wrong.
  - `truncated`: hit the output limit; not graded.
  - `error`: not graded; retried on the next run.
- `run_config.json`: settings sent, docs URLs, per-run summaries, identical-run share.
- `budget.json`: request/token counts per model, key slot, quota day.
