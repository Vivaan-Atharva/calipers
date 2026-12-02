"""Evaluation driver: plan -> (cached) calls -> responses.csv + raw/ + run_config.json.

responses.csv is rebuilt from raw/*.json for the current plan on every invocation, so it is
always consistent with the cache. Items not attempted yet (quota) have no row.
status: ok (parsed) | unparsed (no usable ANSWER line; correct=0) |
        truncated (finish_reason=length; parsed/correct blank) | error (parsed/correct blank).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import threading
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from calipers.types import Question

from .adapters import load_registry, make_adapter, resolve_models
from .parse import parse_answer
from .prompt import PROMPT_VERSION, build_prompt
from .scheduler import (Budget, RawStore, WorkItem, cache_key, plan_items, quota_day,
                        run_model_queue, sha256_bytes, utcnow)

CSV_COLUMNS = ["model", "task_id", "run_idx", "status", "parsed", "question_type", "response",
               "ref_answer", "correct", "finish_reason", "error"]
EVAL_VERSION = "0.1.0"


# -- grading -------------------------------------------------------------------------------
def fallback_is_correct(question: Question, parsed) -> bool:
    """Used only if calipers.gen.families cannot be imported."""
    if parsed is None:
        return False
    try:
        if question.answer_type == "number":
            return abs(float(parsed) - float(question.answer)) <= question.tolerance_abs + 1e-9
        if question.answer_type == "integer":
            return int(parsed) == int(question.answer) and float(parsed) == int(parsed)
        return str(parsed).strip().lower() == str(question.answer).strip().lower()
    except (TypeError, ValueError):
        return False


def load_grader() -> Callable:
    try:
        from calipers.gen.families import is_correct  # lazy: written by another module owner
        return is_correct
    except ImportError:
        return fallback_is_correct


# -- tasks ---------------------------------------------------------------------------------
def load_tasks(tasks_jsonl: str | Path) -> list[dict]:
    p = Path(tasks_jsonl)
    out = []
    for line in p.read_text().splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def question_of(rec: dict) -> Question:
    return Question(family=rec["family"], text=rec["question"], answer=rec["answer"],
                    answer_type=rec["answer_type"], unit=rec.get("unit", ""),
                    tolerance_abs=float(rec.get("tolerance_abs", 0.0)),
                    labels=tuple(rec.get("labels") or ()))


def image_path_of(rec: dict, tasks_jsonl: Path) -> Path:
    p = Path(rec["image"])
    if p.is_absolute():
        return p
    near = tasks_jsonl.parent / p
    return near if near.exists() or not p.exists() else p


def _fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        return format(v, ".10g")
    return str(v)


# -- main entry ----------------------------------------------------------------------------
def run_eval(tasks_jsonl, out_dir, models: list[str], n_runs: int, text_only: bool = False,
             dry_run: bool = False, *, order: str = "depth", limit: int | None = None,
             budget_path=None, registry_path=None, client=None, env=None,
             sleep=None, now=None, parallel: bool = True, log=None) -> dict:
    import time as _time
    log = log or (lambda s: print(s, file=sys.stderr, flush=True))
    sleep = sleep or _time.sleep
    now = now or utcnow
    tasks_jsonl = Path(tasks_jsonl)
    out = Path(out_dir)
    registry = load_registry(registry_path)
    cfgs = resolve_models(models, registry, log=log)
    records = load_tasks(tasks_jsonl)
    if limit:
        records = records[:limit]
    by_id = {r["task_id"]: r for r in records}
    order_pairs = plan_items(list(by_id), n_runs, order)

    adapters = {c.key: make_adapter(c, client=client, env=env) for c in cfgs}
    img_sha: dict[str, str] = {}
    img_path: dict[str, Path] = {}
    if not text_only:
        for tid, rec in by_id.items():
            img_path[tid] = image_path_of(rec, tasks_jsonl)
            img_sha[tid] = sha256_bytes(img_path[tid].read_bytes())
    prompts = {tid: build_prompt(question_of(r), with_image=not text_only)
               for tid, r in by_id.items()}

    plan: dict[str, list[WorkItem]] = {}
    for c in cfgs:
        ad = adapters[c.key]
        settings = ad.effective_settings()
        plan[c.key] = [WorkItem(c.key, tid, r,
                                cache_key(c.provider, c.model_id, settings, prompts[tid],
                                          img_sha.get(tid), r),
                                prompts[tid], img_path.get(tid), img_sha.get(tid))
                       for tid, r in order_pairs]

    store = RawStore(out / "raw") if not dry_run else None
    budget = Budget(Path(budget_path) if budget_path else out / "budget.json", now=now)

    if dry_run:
        text = describe_plan(cfgs, adapters, plan, out, budget, now(), n_runs, order, text_only)
        print(text)
        return {"dry_run": True, "plan": {c.name: len(plan[c.key]) for c in cfgs}}

    out.mkdir(parents=True, exist_ok=True)
    cfg_path = out / "run_config.json"
    prev = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    if prev and bool(prev.get("text_only")) != bool(text_only):
        raise ValueError(f"{out} holds text_only={prev.get('text_only')} results; "
                         "use a separate --out for the text-only baseline")

    started = now().isoformat()
    summaries = {}
    stop = threading.Event()

    def work(c):
        ad = adapters[c.key]
        meta = {"model": c.name, "model_key": c.key, "provider": c.provider,
                "model_id": c.model_id, "settings": ad.effective_settings(),
                "prompt_version": PROMPT_VERSION, "text_only": text_only}
        summaries[c.key] = run_model_queue(ad, plan[c.key], store, budget, meta=meta,
                                           stop=stop, sleep=sleep, now=now, log=log)

    try:
        if parallel and len(cfgs) > 1:
            threads = [threading.Thread(target=work, args=(c,), daemon=True) for c in cfgs]
            for t in threads:
                t.start()
            try:
                for t in threads:
                    while t.is_alive():
                        t.join(0.5)
            except KeyboardInterrupt:
                stop.set()
                log("stopping after in-flight requests (Ctrl-C again to abort)")
                for t in threads:
                    t.join()
        else:
            for c in cfgs:
                work(c)
    finally:
        rows = write_responses(out / "responses.csv", cfgs, plan, store, by_id)
        det = determinism(rows)
        write_run_config(cfg_path, prev, cfgs, adapters, summaries, det, started, now(),
                         tasks_jsonl, len(by_id), n_runs, order, text_only, limit)
    for c in cfgs:
        s = summaries.get(c.key)
        if s:
            log(f"{c.name}: planned={s.planned} cached={s.cached} called={s.called} "
                f"errors={s.errors} truncated={s.truncated} remaining={s.remaining}"
                + (f" stopped: {s.stopped_reason}" if s.stopped_reason else ""))
    return {"summaries": {c.name: vars(summaries[c.key]) for c in cfgs if c.key in summaries},
            "rows": len(rows)}


def write_responses(path: Path, cfgs, plan, store: RawStore, by_id) -> list[dict]:
    grade = load_grader()
    rows = []
    for c in cfgs:
        for it in plan[c.key]:
            rec = store.load(it.cache_key)
            if rec is None:
                continue
            q = question_of(by_id[it.task_id])
            rep = rec.get("reply", {})
            fr = rep.get("finish_reason", "error")
            parsed, correct = None, ""
            if fr == "error":
                status = "error"
            elif fr == "length":
                status = "truncated"
            else:
                parsed = parse_answer(rep.get("text", ""), q)
                status = "ok" if parsed is not None else "unparsed"
                correct = int(bool(grade(q, parsed))) if parsed is not None else 0
            rows.append({"model": c.name, "task_id": it.task_id, "run_idx": it.run_idx,
                         "status": status, "parsed": _fmt(parsed), "question_type": q.family,
                         "response": rep.get("text", ""), "ref_answer": _fmt(q.answer),
                         "correct": correct, "finish_reason": fr, "error": rep.get("error", "")})
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)
    return rows


def determinism(rows: list[dict]) -> dict:
    """Share of complete (task, model) groups whose runs all gave identical text / parsed."""
    groups = defaultdict(list)
    for r in rows:
        if r["status"] != "error":
            groups[(r["model"], r["task_id"])].append(r)
    out = {}
    for model in sorted({m for m, _ in groups}):
        gs = [g for (m, _), g in groups.items() if m == model and len(g) > 1]
        if not gs:
            continue
        out[model] = {
            "groups_with_2plus_runs": len(gs),
            "identical_text_share": round(sum(len({r["response"] for r in g}) == 1
                                              for g in gs) / len(gs), 4),
            "identical_parsed_share": round(sum(len({r["parsed"] for r in g}) == 1
                                                for g in gs) / len(gs), 4)}
    return out


def write_run_config(path, prev, cfgs, adapters, summaries, det, started, finished,
                     tasks_jsonl, n_tasks, n_runs, order, text_only, limit):
    models = dict(prev.get("models", {}))
    for c in cfgs:
        ad = adapters[c.key]
        models[c.name] = {
            "key": c.key, "provider": c.provider, "model_id": c.model_id,
            "endpoint": ad.endpoint(), "settings": ad.effective_settings(),
            "key_slots": c.key_envs, "rpm": c.rpm, "rpd": c.rpd, "tpd": c.tpd,
            "quota_tz": c.quota_tz, "replaces": c.replaces or None, "docs": c.docs}
    try:
        tasks_sha = __import__("hashlib").sha256(Path(tasks_jsonl).read_bytes()).hexdigest()
    except OSError:
        tasks_sha = None
    cfg = {
        "eval_version": EVAL_VERSION, "prompt_version": PROMPT_VERSION,
        "tasks_jsonl": str(tasks_jsonl), "tasks_sha256": tasks_sha, "n_tasks": n_tasks,
        "n_runs": n_runs, "order": order, "text_only": text_only, "limit": limit,
        "run_idx_note": "run_idx enters only the cache key; the prompt is identical across "
                        "runs and no randomness is added. Temperature-0 providers may return "
                        "identical replies (see determinism).",
        "models": models, "determinism": det,
        "invocations": prev.get("invocations", []) + [{
            "started_utc": started, "finished_utc": finished.isoformat(),
            "models": [c.name for c in cfgs],
            "summary": {c.name: vars(summaries[c.key]) for c in cfgs if c.key in summaries}}],
    }
    path.write_text(json.dumps(cfg, indent=1, default=str))


def describe_plan(cfgs, adapters, plan, out: Path, budget: Budget, now: datetime, n_runs,
                  order, text_only) -> str:
    store_dir = out / "raw"
    lines = [f"Calipers eval plan: {len(next(iter(plan.values()), [])) // max(n_runs, 1)} tasks"
             f" x {n_runs} runs, order={order}, text_only={text_only}",
             f"{'model':<24}{'items':>7}{'cached':>8}{'to_call':>9}  {'keys set':<10}"
             f"{'left today':>11}{'est days':>9}{'est tokens':>12}"]
    for c in cfgs:
        ad = adapters[c.key]
        items = plan[c.key]
        cached = sum(1 for it in items if (store_dir / f"{it.cache_key}.json").exists()
                     and RawStore(store_dir).has_ok(it.cache_key))
        to_call = len(items) - cached
        slots = ad.key_slots()
        n_set = len(slots) if c.key_envs else 1
        n_all = len(c.key_envs) or 1
        day = quota_day(now, c.quota_tz)
        if c.rpd:
            left = sum(max(0, c.rpd - budget.get(f"{c.provider}:{c.model_id}", s[0], day)["used"])
                       for s in slots)
            per_day = c.rpd * max(n_set, 1)
            if c.tpd:
                per_day = min(per_day, max(1, c.tpd // c.est_tokens_per_request) * max(n_set, 1))
            days = math.ceil(to_call / per_day) if to_call else 0
            left_s, days_s = str(left), str(days)
        else:
            left_s, days_s = "unlimited", "-"
        lines.append(f"{c.name:<24}{len(items):>7}{cached:>8}{to_call:>9}  "
                     f"{f'{n_set}/{n_all}':<10}{left_s:>11}{days_s:>9}"
                     f"{to_call * c.est_tokens_per_request:>12}")
        missing = [e for e in c.key_envs if not (ad.env.get(e) or "").strip()]
        if missing:
            lines.append(f"    missing env: {', '.join(missing)}")
        if c.rpm and to_call:
            lines.append(f"    rpm={c.rpm:g}: >= {to_call / c.rpm:.0f} min of calls; "
                         f"quota day {day} ({c.quota_tz})")
    lines.append("dry run: no API calls made")
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="calipers eval", description="Evaluate models on tasks.")
    p.add_argument("--tasks", required=True, help="tasks/<set>/tasks.jsonl")
    p.add_argument("--out", required=True, help="results dir, e.g. results/final")
    p.add_argument("--models", required=True, help="comma list of registry keys, e.g. g35l,gq27")
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--text-only", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--order", choices=["depth", "breadth"], default="depth")
    p.add_argument("--limit", type=int, default=None, help="use only the first N tasks")
    p.add_argument("--budget", default=None, help="shared budget.json (default <out>/budget.json)")
    p.add_argument("--registry", default=None, help="alternative models.yaml")
    a = p.parse_args(argv)
    run_eval(a.tasks, a.out, [m for m in a.models.split(",") if m.strip()], a.runs,
             text_only=a.text_only, dry_run=a.dry_run, order=a.order, limit=a.limit,
             budget_path=a.budget, registry_path=a.registry)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
