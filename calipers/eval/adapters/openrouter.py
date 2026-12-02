"""OpenRouter adapter (OpenAI-compatible chat completions).

Model: nvidia/nemotron-3.5-super-vl:free (https://openrouter.ai/nvidia/nemotron-3.5-super-vl:free),
reasoning on by default. Free-model limits (https://openrouter.ai/docs/api/reference/limits):
20 RPM; 50 RPD with < 10 credits purchased (1,000 with >= 10); UTC day.
Errors can arrive inside an HTTP 200 body (https://openrouter.ai/docs/api/reference/errors-and-debugging).
Reasoning object and its tokens counting toward max_tokens:
https://openrouter.ai/docs/guides/best-practices/reasoning-tokens
"""
from __future__ import annotations

import time

from .base import (DAILY, FATAL, OK, RATE, TRANSIENT, AUTH, Classified, HTTPResult,
                   OpenAIChatAdapter, classify_common, parse_retry_after)


class OpenRouterAdapter(OpenAIChatAdapter):
    provider = "openrouter"
    default_base_url = "https://openrouter.ai/api/v1"
    max_tokens_field = "max_tokens"

    def extra_params(self):
        p = super().extra_params()
        if self.cfg.settings.get("reasoning") is not None:
            p["reasoning"] = dict(self.cfg.settings["reasoning"])
        return p

    def _daily(self, res: HTTPResult, msg: str) -> Classified | None:
        low = msg.lower()
        reset = res.headers.get("x-ratelimit-reset")
        reset_at = None
        if reset:
            try:
                v = float(reset)
                reset_at = v / 1000.0 if v > 1e11 else v  # header is epoch ms
            except ValueError:
                pass
        far = reset_at is not None and reset_at - time.time() > 3600 \
            and res.headers.get("x-ratelimit-remaining") == "0"
        if "per-day" in low or "per day" in low or far:
            return Classified(DAILY, None, msg, reset_at=reset_at)
        return None

    def classify(self, res):
        body = res.body if isinstance(res.body, dict) else {}
        err = body.get("error") if isinstance(body.get("error"), dict) else None
        if res.status == 200 and err and not body.get("choices"):
            code = int(err.get("code") or 0)
            msg = str(err.get("message", ""))
            meta = err.get("metadata") or {}
            msg_full = f"{msg} {meta.get('raw', '')}".strip()
            if code == 429:
                return self._daily(res, msg_full) or Classified(RATE, None, msg_full)
            if code in (401, 403) and "moderation" not in msg_full.lower():
                return Classified(AUTH, None, msg_full)
            if code in (408, 500, 502, 503, 0):
                return Classified(TRANSIENT, None, msg_full)
            return Classified(FATAL, None, msg_full)
        if res.status == 200:
            ch = (body.get("choices") or [{}])[0]
            if ch.get("finish_reason") == "error":
                return Classified(TRANSIENT, None, str((ch.get("error") or {}).get("message", "")))
            return Classified(OK)
        cls = classify_common(res)
        if res.status == 429:
            d = self._daily(res, cls.message)
            if d:
                return d
            return Classified(RATE, parse_retry_after(res.headers.get("retry-after")), cls.message)
        if res.status == 402:
            return Classified(FATAL, None, cls.message)
        return cls
