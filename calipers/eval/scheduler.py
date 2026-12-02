"""Quota-aware scheduling: cache keys, raw store, RPM token bucket, persisted daily budgets,
key rotation, retry with exponential backoff + jitter.

Ordering (`plan_items`):
- "depth" (default): task by task, all n runs of a task before the next task. A partial run
  leaves complete (task, model) groups, which is what the reliability certificate needs.
- "breadth": run 0 for every task, then run 1, ... A partial run covers many tasks with few
  runs each; use it for the kill-switch pilot.
Every model gets the same item order, so partial runs cover the same tasks across models.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import numpy as np

from calipers.types import ModelReply

from .adapters.base import (AUTH, DAILY, FATAL, OK, RATE, TRANSIENT, UNAVAILABLE, AuthError,
                            BaseAdapter, ProviderUnavailable, QuotaExhausted)

MAX_RETRY_WAIT_S = 900.0     # a Retry-After longer than this is treated as quota exhaustion
MAX_QUOTA_WAIT_S = 180.0     # wait this long for a slot that frees soon (Groq rolling limits)
FATAL_STOP_AFTER = 3         # consecutive fatal errors stop a model (protects tiny budgets)


# -- cache ---------------------------------------------------------------------------------
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def cache_key(provider: str, model_id: str, settings: dict, prompt: str,
              image_sha: str | None, run_idx: int) -> str:
    blob = json.dumps([provider, model_id, json.dumps(settings, sort_keys=True, default=str),
                       prompt, image_sha or "noimage", int(run_idx)],
                      ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str))
    os.replace(tmp, path)


class RawStore:
    def __init__(self, raw_dir: str | Path):
        self.dir = Path(raw_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, key: str) -> Path:
        return self.dir / f"{key}.json"

    def load(self, key: str) -> dict | None:
        p = self.path(key)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text())
        except (OSError, ValueError):
            return None

    def has_ok(self, key: str) -> bool:
        rec = self.load(key)
        return bool(rec) and rec.get("reply", {}).get("finish_reason") != "error"

    def save(self, key: str, record: dict) -> None:
        _atomic_write_json(self.path(key), record)


# -- rate limiting -------------------------------------------------------------------------
class TokenBucket:
    """`rate_per_min` requests per minute, burst `burst`. acquire() sleeps as needed."""

    def __init__(self, rate_per_min: float, burst: int = 1,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        self.rate = rate_per_min / 60.0
        self.burst = float(burst)
        self.clock, self.sleep = clock, sleep
        self.tokens = float(burst)
        self.t = clock()
        self.lock = threading.Lock()

    def acquire(self) -> float:
        with self.lock:
            now = self.clock()
            self.tokens = min(self.burst, self.tokens + max(0.0, now - self.t) * self.rate)
            self.t = now
            if self.tokens >= 1.0:
                self.tokens -= 1.0
                return 0.0
            wait = (1.0 - self.tokens) / self.rate
            self.sleep(wait)
            self.tokens = 0.0
            self.t = now + wait
            return wait


# -- daily budgets -------------------------------------------------------------------------
def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def quota_day(now_utc: datetime, tz: str) -> str:
    return now_utc.astimezone(ZoneInfo(tz)).date().isoformat()


def next_quota_reset(now_utc: datetime, tz: str) -> datetime:
    local = now_utc.astimezone(ZoneInfo(tz))
    nxt = datetime.combine(local.date() + timedelta(days=1), datetime.min.time(), ZoneInfo(tz))
    return nxt.astimezone(timezone.utc)


class Budget:
    """budget.json: {"entries": {"<provider:model_id>|<slot>|<quota day>": {...}}}.
    Slots are env-var names plus a key fingerprint; keys themselves are never stored."""

    def __init__(self, path: str | Path, now: Callable[[], datetime] = utcnow):
        self.path = Path(path)
        self.now = now
        self.lock = threading.Lock()
        self.data = {"version": 1, "entries": {}}
        if self.path.exists():
            try:
                self.data = json.loads(self.path.read_text())
                self.data.setdefault("entries", {})
            except ValueError:
                pass

    @staticmethod
    def k(model: str, slot: str, day: str) -> str:
        return f"{model}|{slot}|{day}"

    def _entry(self, model, slot, day) -> dict:
        return self.data["entries"].setdefault(self.k(model, slot, day), {
            "used": 0, "tokens": 0, "exhausted": False, "exhausted_until": None})

    def get(self, model, slot, day) -> dict:
        with self.lock:
            return dict(self._entry(model, slot, day))

    def _save(self):
        _atomic_write_json(self.path, self.data)

    def reserve(self, model, slot, day):
        with self.lock:
            e = self._entry(model, slot, day)
            e["used"] += 1
            e["updated"] = self.now().isoformat()
            self._save()

    def release(self, model, slot, day):
        with self.lock:
            e = self._entry(model, slot, day)
            e["used"] = max(0, e["used"] - 1)
            self._save()

    def add_tokens(self, model, slot, day, n: int):
        if n:
            with self.lock:
                self._entry(model, slot, day)["tokens"] += int(n)
                self._save()

    def mark_exhausted(self, model, slot, day, until: float | None):
        with self.lock:
            e = self._entry(model, slot, day)
            e["exhausted"] = True
            e["exhausted_until"] = until
            self._save()

    def available(self, model, slot, day, rpd, tpd, est_tokens) -> tuple[bool, str, float | None]:
        e = self.get(model, slot, day)
        now = self.now().timestamp()
        if e["exhausted"]:
            until = e.get("exhausted_until")
            if until is None or now < until:
                return False, "provider reported quota exhausted", until
        if rpd is not None and e["used"] >= rpd:
            return False, f"local RPD guard {e['used']}/{rpd}", None
        if tpd is not None and e["tokens"] + est_tokens > tpd:
            return False, f"local TPD guard {e['tokens']}/{tpd}", None
        return True, "", None


# -- retry loop ----------------------------------------------------------------------------
_rng = np.random.default_rng()


def backoff_delay(attempt: int, retry_after: float | None, rng=None,
                  base: float = 2.0, cap: float = 60.0) -> float:
    rng = rng or _rng
    exp = min(cap, base * 2 ** (attempt - 1))
    d = exp / 2 + float(rng.uniform(0, exp / 2))          # "equal jitter"
    if retry_after is not None:
        d = max(d, retry_after + float(rng.uniform(0, 1.0)))
    return d


def call_with_retry(adapter: BaseAdapter, image_png: bytes | None, prompt: str,
                    api_key: str | None, *, limiter: TokenBucket | None = None,
                    before_attempt: Callable[[], None] | None = None,
                    after_attempt: Callable[[Any, Any], None] | None = None,
                    max_tries: int | None = None, sleep: Callable[[float], None] = time.sleep,
                    rng=None) -> tuple[ModelReply, int]:
    """Up to max_tries attempts. Retries RATE/TRANSIENT honouring Retry-After. Raises
    QuotaExhausted (daily quota), AuthError, ProviderUnavailable. Returns (reply, attempts)."""
    tries = max_tries or adapter.cfg.max_tries or 5
    for attempt in range(1, tries + 1):
        if limiter is not None:
            limiter.acquire()
        if before_attempt is not None:
            before_attempt()
        res = adapter.send(image_png, prompt, api_key)
        cls = adapter.classify(res)
        if after_attempt is not None:
            after_attempt(res, cls)
        if cls.kind == OK:
            reply = adapter.parse_success(res)
            return reply, attempt
        if cls.kind == DAILY:
            raise QuotaExhausted(cls.message, reset_at=cls.reset_at)
        if cls.kind == AUTH:
            raise AuthError(cls.message)
        if cls.kind == UNAVAILABLE:
            raise ProviderUnavailable(cls.message)
        if cls.kind in (RATE, TRANSIENT) and attempt < tries:
            if cls.retry_after_s is not None and cls.retry_after_s > MAX_RETRY_WAIT_S:
                raise QuotaExhausted(f"retry-after {cls.retry_after_s:.0f}s: {cls.message}",
                                     reset_at=time.time() + cls.retry_after_s)
            sleep(backoff_delay(attempt, cls.retry_after_s, rng))
            continue
        return adapter.error_reply(res, cls, attempt), attempt
    raise AssertionError("unreachable")


# -- plan + per-model worker ---------------------------------------------------------------
@dataclass
class WorkItem:
    model_key: str
    task_id: str
    run_idx: int
    cache_key: str
    prompt: str
    image_path: Path | None
    image_sha: str | None


def plan_items(task_ids: list[str], n_runs: int, order: str = "depth") -> list[tuple[str, int]]:
    if order == "depth":
        return [(t, r) for t in task_ids for r in range(n_runs)]
    if order == "breadth":
        return [(t, r) for r in range(n_runs) for t in task_ids]
    raise ValueError("order must be 'depth' or 'breadth'")


@dataclass
class ModelSummary:
    model: str
    planned: int = 0
    cached: int = 0
    called: int = 0
    ok: int = 0
    truncated: int = 0
    errors: int = 0
    attempts: int = 0
    remaining: int = 0
    stopped_reason: str = ""
    notes: list[str] = field(default_factory=list)


def run_model_queue(adapter: BaseAdapter, items: list[WorkItem], store: RawStore,
                    budget: Budget, *, meta: dict, stop: threading.Event | None = None,
                    sleep: Callable[[float], None] = time.sleep,
                    now: Callable[[], datetime] = utcnow, log: Callable[[str], None] = print,
                    clock: Callable[[], float] = time.monotonic) -> ModelSummary:
    cfg = adapter.cfg
    bmodel = f"{cfg.provider}:{cfg.model_id}"
    summ = ModelSummary(cfg.name, planned=len(items))
    todo = [it for it in items if not store.has_ok(it.cache_key)]
    summ.cached = len(items) - len(todo)
    slots = adapter.key_slots()
    if not slots and todo:
        summ.remaining = len(todo)
        summ.stopped_reason = f"no API key: set one of {', '.join(cfg.key_envs)}"
        return summ
    dead: set[str] = set()
    limiters = {s[0]: TokenBucket(cfg.rpm, clock=clock, sleep=sleep) for s in slots} \
        if cfg.rpm else {}
    fatal_run = 0
    done = 0

    def pick_slot():
        day = quota_day(now(), cfg.quota_tz)
        soonest = None
        for slot_id, env_name, key in slots:
            if slot_id in dead:
                continue
            ok, _, until = budget.available(bmodel, slot_id, day, cfg.rpd, cfg.tpd,
                                            cfg.est_tokens_per_request)
            if ok:
                return (slot_id, env_name, key, day), None
            if until is not None:
                soonest = until if soonest is None else min(soonest, until)
        return None, soonest

    for it in todo:
        if stop is not None and stop.is_set():
            summ.stopped_reason = summ.stopped_reason or "interrupted"
            break
        reply = None
        while reply is None:
            chosen, soonest = pick_slot()
            if chosen is None:
                wait = (soonest - now().timestamp()) if soonest is not None else None
                if wait is not None and 0 < wait <= MAX_QUOTA_WAIT_S:
                    log(f"[{cfg.name}] all key slots limited; waiting {wait:.0f}s")
                    sleep(wait + 1)
                    continue
                live = [s for s in slots if s[0] not in dead]
                summ.stopped_reason = ("all key slots invalid" if not live else
                                       "daily budget exhausted for all key slots")
                break
            slot_id, env_name, key, day = chosen

            def before():
                d = quota_day(now(), cfg.quota_tz)
                ok, why, until = budget.available(bmodel, slot_id, d, cfg.rpd, cfg.tpd,
                                                  cfg.est_tokens_per_request)
                if not ok:
                    raise QuotaExhausted(why, reset_at=until)
                budget.reserve(bmodel, slot_id, d)
                before.day = d

            def after(res, cls):
                if res.status == 429:  # rejected requests do not consume RPD
                    budget.release(bmodel, slot_id, before.day)
                budget.add_tokens(bmodel, slot_id, before.day, adapter.total_tokens(res))

            image = it.image_path.read_bytes() if it.image_path is not None else None
            try:
                reply, attempts = call_with_retry(
                    adapter, image, it.prompt, key, limiter=limiters.get(slot_id),
                    before_attempt=before, after_attempt=after, sleep=sleep)
            except QuotaExhausted as e:
                until = e.reset_at
                if until is None:
                    until = next_quota_reset(now(), cfg.quota_tz).timestamp()
                budget.mark_exhausted(bmodel, slot_id, quota_day(now(), cfg.quota_tz), until)
                log(f"[{cfg.name}] slot {env_name} exhausted: {str(e)[:160]}")
                continue
            except AuthError as e:
                dead.add(slot_id)
                log(f"[{cfg.name}] slot {env_name} rejected (auth): {str(e)[:160]}")
                continue
            except ProviderUnavailable as e:
                summ.stopped_reason = str(e)
                break
            summ.attempts += attempts
            summ.called += 1
            record = {**meta, "key": it.cache_key, "task_id": it.task_id, "run_idx": it.run_idx,
                      "prompt": it.prompt, "image_sha256": it.image_sha or "noimage",
                      "key_slot": env_name, "attempts": attempts,
                      "created_utc": now().isoformat(),
                      "reply": {"text": reply.text, "finish_reason": reply.finish_reason,
                                "latency_s": round(reply.latency_s, 3), "usage": reply.usage,
                                "error": reply.error, "raw": reply.raw}}
            store.save(it.cache_key, record)
            done += 1
            if reply.finish_reason == "error":
                summ.errors += 1
                fatal_run = fatal_run + 1 if reply.error.startswith(FATAL) else 0
            else:
                fatal_run = 0
                summ.ok += 1
                summ.truncated += reply.finish_reason == "length"
            log(f"[{cfg.name}] {summ.cached + done}/{len(items)} task={it.task_id} "
                f"run={it.run_idx} finish={reply.finish_reason} {reply.latency_s:.1f}s"
                + (f" err={reply.error[:120]}" if reply.error else ""))
        if summ.stopped_reason and reply is None:
            break
        if fatal_run >= FATAL_STOP_AFTER:
            summ.stopped_reason = f"{fatal_run} consecutive fatal errors: {reply.error[:200]}"
            break
    summ.remaining = sum(1 for it in todo if not store.has_ok(it.cache_key))
    if summ.truncated:
        summ.notes.append("truncated replies present: raise the output cap and re-run the model")
    return summ
