"""Adapter plumbing: model registry, one-attempt HTTP send, error classification.

Adapters do ONE HTTP attempt (`send`) and classify the result (`classify`); retries, backoff,
key rotation and budgets live in `calipers.eval.scheduler`. `call()` satisfies the contract's
Adapter protocol by running the scheduler's retry loop with the first configured key.
"""
from __future__ import annotations

import base64
import email.utils
import hashlib
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import httpx
import yaml

from calipers.types import ModelReply

REGISTRY_PATH = Path(__file__).resolve().parent.parent / "models.yaml"

# Classification kinds
OK = "ok"
DAILY = "daily_quota"      # stop using this key slot until the quota day rolls over
RATE = "rate_limit"        # short-term limit: back off and retry
TRANSIENT = "transient"    # 5xx / timeout / network: back off and retry
AUTH = "auth"              # bad key: drop this slot
UNAVAILABLE = "unavailable"  # provider not reachable at all (e.g. Ollama not running)
FATAL = "fatal"            # 4xx request problem: do not retry

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class QuotaExhausted(Exception):
    def __init__(self, message: str, reset_at: float | None = None):
        super().__init__(message)
        self.reset_at = reset_at  # epoch seconds when the slot frees, if the provider said


class AuthError(Exception):
    pass


class ProviderUnavailable(Exception):
    pass


@dataclass
class HTTPResult:
    status: int                      # 0 = no HTTP response (transport error)
    headers: dict[str, str]
    body: Any                        # parsed JSON or None
    text: str
    latency_s: float
    transport_error: str = ""        # "timeout: ..." / "connect: ..." / "other: ..."


@dataclass
class Classified:
    kind: str
    retry_after_s: float | None = None
    message: str = ""
    reset_at: float | None = None


@dataclass
class ModelConfig:
    key: str
    name: str
    provider: str
    model_id: str
    enabled: bool = True
    key_envs: list[str] = field(default_factory=list)
    base_url: str | None = None
    host_env: str | None = None
    rpm: float | None = None
    rpd: int | None = None
    tpd: int | None = None
    est_tokens_per_request: int = 3000
    quota_tz: str = "UTC"
    timeout_s: float = 300.0
    max_tries: int = 5
    settings: dict = field(default_factory=dict)
    aliases: list[str] = field(default_factory=list)
    replaces: str = ""
    notes: str = ""
    docs: list[str] = field(default_factory=list)


def load_registry(path: str | Path | None = None) -> dict[str, ModelConfig]:
    data = yaml.safe_load(Path(path or REGISTRY_PATH).read_text())
    defaults = data.get("defaults", {}) or {}
    out: dict[str, ModelConfig] = {}
    for key, spec in (data.get("models") or {}).items():
        merged = {**defaults, **spec}
        out[key] = ModelConfig(key=key, **merged)
    return out


def resolve_models(names: list[str], registry: Mapping[str, ModelConfig],
                   log=print) -> list[ModelConfig]:
    """Accept registry keys, display names or aliases. Disabled entries raise."""
    out = []
    for raw in names:
        n = raw.strip()
        if not n:
            continue
        hit = registry.get(n)
        if hit is None:
            for cfg in registry.values():
                if n == cfg.name or n in cfg.aliases:
                    hit = cfg
                    if n in cfg.aliases and cfg.replaces:
                        log(f"note: '{n}' -> {cfg.key} ({cfg.model_id}); replaces {cfg.replaces}")
                    break
        if hit is None:
            raise ValueError(f"unknown model '{n}'; known: {', '.join(registry)}")
        if not hit.enabled:
            raise ValueError(f"model '{n}' is a disabled placeholder ({hit.notes or 'no adapter'})")
        if hit not in out:
            out.append(hit)
    return out


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def parse_retry_after(value: str | None, now: float | None = None) -> float | None:
    """Retry-After as seconds (number or HTTP date)."""
    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(value)
        return max(0.0, dt.timestamp() - (now or time.time()))
    except (TypeError, ValueError):
        return None


def parse_duration(value: str | None) -> float | None:
    """'23s', '1.5s', '1m26.4s', '7m12s', '250ms' -> seconds."""
    if not value:
        return None
    total, found = 0.0, False
    for num, unit in re.findall(r"([\d.]+)\s*(ms|h|m|s)", value):
        found = True
        total += float(num) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[unit]
    return total if found else None


def error_message(res: HTTPResult) -> str:
    body = res.body
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])[:1000]
        if isinstance(err, str):
            return err[:1000]
    if res.transport_error:
        return res.transport_error
    return (res.text or "")[:1000]


def classify_common(res: HTTPResult) -> Classified:
    msg = error_message(res)
    if res.status == 0:
        return Classified(TRANSIENT, None, msg)
    if 200 <= res.status < 300:
        return Classified(OK)
    if res.status in (401, 403):
        return Classified(AUTH, None, msg)
    if res.status == 429:
        return Classified(RATE, parse_retry_after(res.headers.get("retry-after")), msg)
    if res.status in (408, 500, 502, 503, 504, 529):
        return Classified(TRANSIENT, parse_retry_after(res.headers.get("retry-after")), msg)
    return Classified(FATAL, None, msg)


def split_think(text: str) -> tuple[str, str]:
    """Remove <think>...</think> blocks from visible text; return (visible, thinking)."""
    thinking = "\n".join(m.group(0)[7:-8] for m in THINK_RE.finditer(text or ""))
    visible = THINK_RE.sub("", text or "")
    # an unterminated <think> (truncated reasoning) hides everything after it
    if "<think>" in visible.lower():
        i = visible.lower().index("<think>")
        thinking += visible[i + 7:]
        visible = visible[:i]
    return visible.strip(), thinking


class BaseAdapter:
    provider = "base"

    def __init__(self, cfg: ModelConfig, client: httpx.Client | None = None,
                 env: Mapping[str, str] | None = None):
        self.cfg = cfg
        self.name = cfg.name
        self.model_id = cfg.model_id
        self.env = os.environ if env is None else env
        self._client = client
        self.api_key: str | None = None

    # -- plumbing --------------------------------------------------------------------------
    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=httpx.Timeout(self.cfg.timeout_s, connect=15.0))
        return self._client

    def key_slots(self) -> list[tuple[str, str, str | None]]:
        """[(slot_id, env_name, key)] for env vars that are set. slot_id = env name + short key
        fingerprint, so swapping the key in an env var starts a fresh budget."""
        if not self.cfg.key_envs:
            return [("local", "", None)]
        out = []
        for env_name in self.cfg.key_envs:
            k = (self.env.get(env_name) or "").strip()
            if k:
                fp = hashlib.sha256(k.encode()).hexdigest()[:8]
                out.append((f"{env_name}#{fp}", env_name, k))
        return out

    def send(self, image_png: bytes | None, prompt: str, api_key: str | None) -> HTTPResult:
        payload = self.build_payload(image_png, prompt)
        t0 = time.monotonic()
        try:
            r = self.client.post(self.endpoint(), headers=self.request_headers(api_key), json=payload)
        except httpx.TimeoutException as e:
            return HTTPResult(0, {}, None, "", time.monotonic() - t0, f"timeout: {e!r}")
        except httpx.ConnectError as e:
            return HTTPResult(0, {}, None, "", time.monotonic() - t0, f"connect: {e!r}")
        except httpx.TransportError as e:
            return HTTPResult(0, {}, None, "", time.monotonic() - t0, f"other: {e!r}")
        try:
            body = r.json()
        except ValueError:
            body = None
        return HTTPResult(r.status_code, {k.lower(): v for k, v in r.headers.items()}, body,
                          r.text[:20000], time.monotonic() - t0)

    def call(self, image_png: bytes | None, prompt: str) -> ModelReply:
        from calipers.eval.scheduler import call_with_retry
        key = self.api_key
        if key is None:
            slots = self.key_slots()
            if not slots:
                raise AuthError(f"{self.cfg.key}: none of {self.cfg.key_envs} is set")
            key = slots[0][2]
        reply, _ = call_with_retry(self, image_png, prompt, key)
        return reply

    def error_reply(self, res: HTTPResult, cls: Classified, attempts: int) -> ModelReply:
        return ModelReply(text="", finish_reason="error", latency_s=res.latency_s,
                          raw={"status": res.status, "body": res.body if res.body is not None
                               else res.text[:2000]},
                          error=f"{cls.kind}: HTTP {res.status}: {cls.message}"[:1500]
                          + f" (after {attempts} attempt(s))")

    # -- provider hooks --------------------------------------------------------------------
    def endpoint(self) -> str:
        raise NotImplementedError

    def request_headers(self, api_key: str | None) -> dict:
        return {"Content-Type": "application/json"}

    def build_payload(self, image_png: bytes | None, prompt: str) -> dict:
        raise NotImplementedError

    def effective_settings(self) -> dict:
        """Settings that shape the output; part of the cache key and run_config.json."""
        return dict(self.cfg.settings)

    def parse_success(self, res: HTTPResult) -> ModelReply:
        raise NotImplementedError

    def classify(self, res: HTTPResult) -> Classified:
        return classify_common(res)

    def total_tokens(self, res: HTTPResult) -> int:
        return 0


def norm_openai_finish(fr: str | None) -> str:
    if fr == "stop":
        return "stop"
    if fr in ("length", "max_tokens"):
        return "length"
    if fr == "error":
        return "error"
    return "other"


class OpenAIChatAdapter(BaseAdapter):
    """Shared logic for OpenAI-compatible chat completions (Groq, OpenRouter)."""
    default_base_url = ""
    max_tokens_field = "max_tokens"

    def endpoint(self) -> str:
        return (self.cfg.base_url or self.default_base_url).rstrip("/") + "/chat/completions"

    def request_headers(self, api_key):
        return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    def extra_params(self) -> dict:
        s = self.cfg.settings
        p: dict = {}
        if s.get("temperature") is not None:
            p["temperature"] = s["temperature"]
        if s.get("max_tokens") is not None:
            p[self.max_tokens_field] = int(s["max_tokens"])
        return p

    def build_payload(self, image_png, prompt):
        content: list[dict] = []
        if image_png is not None:  # image first (SPEC §9)
            content.append({"type": "image_url",
                            "image_url": {"url": "data:image/png;base64," + b64(image_png)}})
        content.append({"type": "text", "text": prompt})
        payload = {"model": self.model_id,
                   "messages": [{"role": "user", "content": content}],
                   "stream": False}
        payload.update(self.extra_params())
        return payload

    def parse_success(self, res):
        body = res.body if isinstance(res.body, dict) else {}
        choices = body.get("choices") or []
        if not choices:
            return ModelReply("", "error", res.latency_s, raw=body, error="no choices in response")
        ch = choices[0]
        msg = ch.get("message") or {}
        content = msg.get("content") or ""
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        visible, _ = split_think(content)
        fr = norm_openai_finish(ch.get("finish_reason"))
        err = ""
        if fr == "error":
            err = str((ch.get("error") or {}).get("message", "finish_reason=error"))
        return ModelReply(visible, fr, res.latency_s, raw=body, usage=body.get("usage") or {},
                          error=err)

    def total_tokens(self, res):
        u = (res.body or {}).get("usage") if isinstance(res.body, dict) else None
        return int((u or {}).get("total_tokens") or 0)


class PlaceholderAdapter(BaseAdapter):
    """Disabled registry entries (organiser credits may arrive). Not implemented."""
    provider = "placeholder"

    def build_payload(self, image_png, prompt):
        raise NotImplementedError(f"{self.cfg.key}: placeholder adapter, not implemented")

    def call(self, image_png, prompt):
        raise NotImplementedError(f"{self.cfg.key}: placeholder adapter, not implemented")
