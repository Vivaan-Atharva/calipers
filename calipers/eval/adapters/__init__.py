"""Provider adapters. `make_adapter(cfg)` picks the class for a registry entry."""
from __future__ import annotations

from .base import (BaseAdapter, ModelConfig, PlaceholderAdapter, load_registry,
                   resolve_models)
from .gemini import GeminiAdapter
from .groq import GroqAdapter
from .ollama import OllamaAdapter
from .openrouter import OpenRouterAdapter

ADAPTERS: dict[str, type[BaseAdapter]] = {
    "gemini": GeminiAdapter,
    "groq": GroqAdapter,
    "ollama": OllamaAdapter,
    "openrouter": OpenRouterAdapter,
    "anthropic": PlaceholderAdapter,
    "openai": PlaceholderAdapter,
}


def make_adapter(cfg: ModelConfig, client=None, env=None) -> BaseAdapter:
    try:
        cls = ADAPTERS[cfg.provider]
    except KeyError:
        raise ValueError(f"no adapter for provider '{cfg.provider}'") from None
    return cls(cfg, client=client, env=env)


def get_adapter(name: str, env=None) -> BaseAdapter:
    """Adapter for a registry key or alias (e.g. "g35l", "scout"), used by the live demo."""
    cfgs = resolve_models([name], load_registry())
    return make_adapter(cfgs[0], env=env)


__all__ = ["ADAPTERS", "get_adapter", "make_adapter", "load_registry", "resolve_models", "ModelConfig",
           "BaseAdapter"]
