"""Ollama local adapter: POST {OLLAMA_HOST}/api/chat (https://docs.ollama.com/api/chat).

Images are raw base64 strings in message.images. `think` is only sent if configured (the
qwen3-vl:8b tag may not advertise the thinking capability; sending it then is a 400).
`message.thinking` (when present) and inline <think> blocks are kept out of the visible text.
No quota; one request at a time.
"""
from __future__ import annotations

from calipers.types import ModelReply

from .base import (FATAL, TRANSIENT, UNAVAILABLE, BaseAdapter, Classified, HTTPResult, b64,
                   classify_common, split_think)

DEFAULT_HOST = "http://localhost:11434"


def normalise_host(host: str | None) -> str:
    h = (host or DEFAULT_HOST).strip().rstrip("/")
    if "://" not in h:
        h = "http://" + h
    scheme, rest = h.split("://", 1)
    if rest.startswith("0.0.0.0"):
        rest = "localhost" + rest[len("0.0.0.0"):]
    if ":" not in rest.split("/", 1)[0]:
        rest = rest.split("/", 1)[0] + ":11434"
    return f"{scheme}://{rest}"


class OllamaAdapter(BaseAdapter):
    provider = "ollama"

    def host(self) -> str:
        env_name = self.cfg.host_env or "OLLAMA_HOST"
        return normalise_host(self.env.get(env_name) or self.cfg.base_url)

    def endpoint(self):
        return f"{self.host()}/api/chat"

    def build_payload(self, image_png, prompt):
        s = self.cfg.settings
        msg: dict = {"role": "user", "content": prompt}
        if image_png is not None:
            msg["images"] = [b64(image_png)]
        options = {}
        if s.get("temperature") is not None:
            options["temperature"] = s["temperature"]
        if s.get("num_predict") is not None:
            options["num_predict"] = int(s["num_predict"])
        if s.get("num_ctx") is not None:
            options["num_ctx"] = int(s["num_ctx"])
        payload = {"model": self.model_id, "messages": [msg], "stream": False, "options": options}
        if s.get("think") is not None:
            payload["think"] = s["think"]
        if s.get("keep_alive"):
            payload["keep_alive"] = s["keep_alive"]
        return payload

    def effective_settings(self):
        d = {k: v for k, v in self.cfg.settings.items() if k != "keep_alive"}
        return d

    def parse_success(self, res: HTTPResult) -> ModelReply:
        body = res.body if isinstance(res.body, dict) else {}
        msg = body.get("message") or {}
        visible, _ = split_think(msg.get("content") or "")
        dr = body.get("done_reason")
        fr = "stop" if dr == "stop" else "length" if dr == "length" else "other"
        usage = {k: body.get(k) for k in ("prompt_eval_count", "eval_count", "total_duration")
                 if k in body}
        return ModelReply(visible, fr, res.latency_s, raw=body, usage=usage)

    def classify(self, res):
        if res.status == 0 and res.transport_error.startswith("connect"):
            return Classified(UNAVAILABLE, None,
                              f"Ollama not reachable at {self.host()} (start `ollama serve`; "
                              "from Docker set OLLAMA_HOST=http://host.docker.internal:11434)")
        if res.status == 404:
            return Classified(FATAL, None, f"{classify_common(res).message} "
                              f"[run `ollama pull {self.model_id}`]")
        if res.status == 200:
            return Classified("ok")
        cls = classify_common(res)
        if res.status >= 500:
            return Classified(TRANSIENT, None, cls.message)
        return cls

    def total_tokens(self, res):
        b = res.body if isinstance(res.body, dict) else {}
        return int(b.get("prompt_eval_count") or 0) + int(b.get("eval_count") or 0)
