"""Agent Plane Abstract Factory registry: Anthropic (Claude), OpenAI, Google (ADK), and AWS (Strands).

Provider SDKs are optional extras (`pip install "openagi-healthcare-semantics-lab[openai]"`, ...). Nothing here
imports a vendor SDK until that provider is actually requested, so the semantics layer works without any of them.
"""
from __future__ import annotations

import importlib
import os
from typing import Callable

from ..display import load_dotenv

# provider -> (module, class, aliases, pip extra, API key env used for auto-detection (None: never auto-detected))
_PROVIDERS: dict[str, tuple[str, str, tuple[str, ...], str, str | None]] = {
    "anthropic": ("claude_agent", "ClaudeAgentFactory", ("anthropic", "claude"), "anthropic", "ANTHROPIC_API_KEY"),
    "openai": ("openai_agent", "OpenAIAgentFactory", ("openai",), "openai", "OPENAI_API_KEY"),
    "google": ("google_agent", "GoogleAdkAgentFactory", ("google", "gemini", "adk", "google-adk"), "google", "GEMINI_API_KEY"),
    "aws": ("aws_agent", "AwsStrandsAgentFactory", ("aws", "strands", "aws-strands"), "aws", None),
}
_CLASS_TO_PROVIDER = {cls: prov for prov, (_, cls, *_rest) in _PROVIDERS.items()}

PROVIDERS: tuple[str, ...] = tuple(_PROVIDERS)
PROVIDER_ALIASES: tuple[str, ...] = tuple(a for v in _PROVIDERS.values() for a in v[2])
_ALIAS_TO_PROVIDER = {a: prov for prov, v in _PROVIDERS.items() for a in v[2]}


def _load_class(provider: str):
    module, cls, _aliases, extra, _env = _PROVIDERS[provider]
    try:
        return getattr(importlib.import_module(f"{__name__}.{module}"), cls)
    except ImportError as exc:
        raise ImportError(
            f"The {provider!r} agent needs its SDK, which is not installed ({exc.name}). "
            f"Install it with: pip install 'openagi-healthcare-semantics-lab[{extra}]'") from exc


def get_agent_factory(provider: str | None = None):
    """Resolve and instantiate the concrete AgentProviderFactory for Anthropic, OpenAI, Google, or AWS."""
    load_dotenv()
    raw = (provider or os.getenv("AGENT_PROVIDER") or "").strip().lower()
    if raw:
        name = _ALIAS_TO_PROVIDER.get(raw)
        if name is None:
            raise ValueError(f"Unsupported agent provider {raw!r}; expected one of {PROVIDER_ALIASES}")
        return _load_class(name)()

    # Auto-detect among the native key-bearing providers (excluding AWS Strands which reuses those keys).
    # Only the provider whose key is set is imported, so a missing SDK for an unused provider never matters.
    configured = [name for name, v in _PROVIDERS.items() if v[4] and _native_configured(name)]
    if len(configured) == 1:
        return _load_class(configured[0])()
    return _load_class("anthropic")()


def _native_configured(provider: str) -> bool:
    try:
        return _load_class(provider)().has_credentials()
    except ImportError:
        return False


def resolve_provider(provider: str | None = None) -> str:
    """Return the canonical provider name ('anthropic', 'openai', 'google', or 'aws')."""
    return get_agent_factory(provider).provider


def resolve_model(provider: str | None = None, model: str | None = None) -> str | None:
    """Resolve the model name from an explicit arg or the provider's model env variable."""
    load_dotenv()
    return get_agent_factory(provider).resolve_model(model)


def get_agent_runners(provider: str | None = None) -> tuple[str, Callable, Callable]:
    """Return (canonical_provider, run_agent, run_conversation) from the resolved concrete factory."""
    factory = get_agent_factory(provider)
    return factory.provider, factory.run_agent, factory.run_conversation


def __getattr__(name: str):
    """Lazy access to the factory classes and shared types: `from openagi_lab.agent import OpenAIAgentFactory`."""
    if name in _CLASS_TO_PROVIDER:
        return _load_class(_CLASS_TO_PROVIDER[name])
    if name == "FACTORY_CLASSES":
        return tuple(_load_class(p) for p in _PROVIDERS)
    if name in ("AgentProviderFactory", "AgentRun", "SYSTEM_PROMPT", "finalize_run"):
        from . import base
        return getattr(base, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AgentProviderFactory",
    "AgentRun",
    "AwsStrandsAgentFactory",
    "ClaudeAgentFactory",
    "FACTORY_CLASSES",
    "GoogleAdkAgentFactory",
    "OpenAIAgentFactory",
    "PROVIDERS",
    "PROVIDER_ALIASES",
    "SYSTEM_PROMPT",
    "finalize_run",
    "get_agent_factory",
    "get_agent_runners",
    "resolve_model",
    "resolve_provider",
]
