"""Google Gemini API adapter (REST generateContent, v1beta, key in x-goog-api-key).

Docs (checked 2026-11-27):
- https://ai.google.dev/gemini-api/docs/generate-content/whats-new-gemini-3.8  (thinkingLevel
  low/medium/high; `minimal` errors on 3.8 Flash; remove deprecated sampling params)
- https://ai.google.dev/gemini-api/docs/generate-content/gemini-3  ("strongly recommend keeping
  the temperature parameter at its default value of 1.0")
- https://aistudio.google.com/docs/media-resolution  (per-part media_resolution, v1beta)
- https://ai.google.dev/api/generate-content  (FinishReason enum, usageMetadata)
- https://ai.google.dev/gemini-api/docs/rate-limits  (per project; RPD resets midnight Pacific)
"""
from __future__ import annotations

from calipers.types import ModelReply

from .base import (DAILY, RATE, AUTH, OK, BaseAdapter, Classified, HTTPResult, b64,
                   classify_common, error_message, parse_duration)

DEFAULT_BASE = "https://generativelanguage.googleapis.com"


def norm_gemini_finish(fr: str | None) -> str:
    if fr == "STOP":
        return "stop"
    if fr == "MAX_TOKENS":
        return "length"
    return "other"  # SAFETY, RECITATION, PROHIBITED_CONTENT, OTHER, MALFORMED_*, unspecified...


class GeminiAdapter(BaseAdapter):
    provider = "gemini"

    def endpoint(self):
        base = (self.cfg.base_url or DEFAULT_BASE).rstrip("/")
        return f"{base}/v1beta/models/{self.model_id}:generateContent"

    def request_headers(self, api_key):
        return {"x-goog-api-key": api_key or "", "Content-Type": "application/json"}

    def build_payload(self, image_png, prompt):
        s = self.cfg.settings
        parts: list[dict] = []
        if image_png is not None:
            part: dict = {"inline_data": {"mime_type": "image/png", "data": b64(image_png)}}
            if s.get("media_resolution"):
                part["media_resolution"] = {"level": s["media_resolution"]}
            parts.append(part)
        parts.append({"text": prompt})
        gen: dict = {}
        if s.get("max_output_tokens"):
            gen["maxOutputTokens"] = int(s["max_output_tokens"])
        if s.get("thinking_level"):
            gen["thinkingConfig"] = {"thinkingLevel": s["thinking_level"]}
        if s.get("temperature") is not None:
            gen["temperature"] = s["temperature"]
        return {"contents": [{"role": "user", "parts": parts}], "generationConfig": gen}

    def effective_settings(self):
        d = dict(self.cfg.settings)
        if d.get("temperature") is None:
            d["temperature"] = "not sent (API default 1.0; Google recommends keeping it for Gemini 3)"
        d["api"] = "generateContent v1beta"
        return d

    def parse_success(self, res: HTTPResult) -> ModelReply:
        body = res.body if isinstance(res.body, dict) else {}
        usage = body.get("usageMetadata") or {}
        cands = body.get("candidates") or []
        if not cands:
            block = (body.get("promptFeedback") or {}).get("blockReason", "no candidates")
            return ModelReply("", "other", res.latency_s, raw=body, usage=usage,
                              error=f"blocked: {block}")
        c = cands[0]
        parts = (c.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        return ModelReply(text.strip(), norm_gemini_finish(c.get("finishReason")), res.latency_s,
                          raw=body, usage=usage)

    def classify(self, res: HTTPResult) -> Classified:
        base = classify_common(res)
        msg = error_message(res)
        if res.status == 400 and ("API_KEY_INVALID" in res.text or "API key not valid" in msg):
            return Classified(AUTH, None, msg)
        if res.status != 429:
            return base
        retry, daily = None, False
        err = (res.body or {}).get("error", {}) if isinstance(res.body, dict) else {}
        for d in err.get("details", []) or []:
            t = d.get("@type", "")
            if t.endswith("google.rpc.RetryInfo"):
                retry = parse_duration(d.get("retryDelay"))
            if t.endswith("google.rpc.QuotaFailure"):
                for v in d.get("violations", []) or []:
                    ident = f"{v.get('quotaId', '')} {v.get('quotaMetric', '')}"
                    if "PerDay" in ident or "per_day" in ident.lower():
                        daily = True
        if not daily and "per day" in msg.lower():
            daily = True
        if daily:  # reset_at None -> scheduler uses next midnight America/Los_Angeles
            return Classified(DAILY, retry, msg)
        return Classified(RATE, retry if retry is not None else base.retry_after_s, msg)

    def total_tokens(self, res):
        u = (res.body or {}).get("usageMetadata") if isinstance(res.body, dict) else None
        return int((u or {}).get("totalTokenCount") or 0)


__all__ = ["GeminiAdapter", "norm_gemini_finish", "OK"]
