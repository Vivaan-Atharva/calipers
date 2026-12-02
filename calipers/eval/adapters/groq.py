"""Groq adapter (OpenAI-compatible chat completions).

meta-llama/llama-4-scout-17b-16e-instruct was shut down on Groq on 2026-07-17
(https://console.groq.com/docs/deprecations). The registry now points at qwen/qwen3.8-27b, the
only generally available Groq vision model (https://console.groq.com/docs/vision): images as
data URLs, max 3 images, each image = 2048 input tokens, max output 16,384.
Free plan (https://console.groq.com/docs/rate-limits): 30 RPM, 1K RPD, 8K TPM, 200K TPD, per org.
"""
from __future__ import annotations

import re
import time

from .base import DAILY, FATAL, Classified, OpenAIChatAdapter, classify_common, parse_duration

DAILY_RE = re.compile(r"per day|\((?:RPD|TPD)\)", re.IGNORECASE)


class GroqAdapter(OpenAIChatAdapter):
    provider = "groq"
    default_base_url = "https://api.groq.com/openai/v1"
    max_tokens_field = "max_completion_tokens"

    def extra_params(self):
        p = super().extra_params()
        s = self.cfg.settings
        if s.get("max_completion_tokens") is not None:
            p["max_completion_tokens"] = int(s["max_completion_tokens"])
        effort = s.get("reasoning_effort")
        if effort is not None:
            p["reasoning_effort"] = effort
            if effort != "none" and s.get("reasoning_format"):
                p["reasoning_format"] = s["reasoning_format"]
        return p

    def classify(self, res):
        cls = classify_common(res)
        if res.status == 429 and DAILY_RE.search(cls.message or ""):
            m = re.search(r"try again in ([\dhms.]+)", cls.message)
            wait = cls.retry_after_s or (parse_duration(m.group(1)) if m else None)
            return Classified(DAILY, wait, cls.message,
                              reset_at=(time.time() + wait) if wait else None)
        if res.status == 413:
            return Classified(FATAL, None, cls.message + " [lower max_completion_tokens in "
                              "models.yaml: free-tier TPM may count the output cap]")
        return cls
