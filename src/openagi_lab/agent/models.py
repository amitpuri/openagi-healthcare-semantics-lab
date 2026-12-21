"""One place that says which model each provider uses when none is pinned.

Resolution order, always: explicit argument -> environment variable -> the default below.
The defaults mirror `.env.example`, and every scorecard prints the resolved id and where it came from,
so two runs can never be compared without knowing which models they used. No vendor SDK is imported here.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

# provider family -> default model id (keep in step with .env.example; a test enforces it)
DEFAULT_MODELS: dict[str, str] = {
    "anthropic": "claude-sonnet-5-5",
    "openai": "gpt-6-luna",
    "google": "gemini-3.5-flash-lite",
}
# provider family -> environment variables, in priority order (the first is the one documented in .env.example)
MODEL_ENV: dict[str, tuple[str, ...]] = {
    "anthropic": ("CLAUDE_MODEL",),
    "openai": ("OPENAI_MODEL", "OPENAI_DEFAULT_MODEL"),
    "google": ("GEMINI_MODEL", "GOOGLE_MODEL"),
}
STRANDS_ENV: tuple[str, ...] = ("STRANDS_MODEL", "AWS_MODEL")
# Strands backend name -> provider family whose env var and default it reuses
BACKEND_FAMILY: dict[str, str] = {"openai": "openai", "anthropic": "anthropic", "gemini": "google"}


@dataclass(frozen=True)
class ModelChoice:
    model_id: str | None
    source: str                    # "argument" | "env:NAME" | "default" | "unset"
    provider: str
    backend: str | None = None     # only for the Strands harness: which vendor it is driving

    def describe(self) -> str:
        what = self.model_id or "(provider default)"
        via = f" via the {self.backend} backend" if self.backend else ""
        return f"{what}{via} [{self.source}]"


def resolve_model_choice(family: str | None, override: Any = None, *, extra_env: tuple[str, ...] = (),
                         provider: str | None = None, backend: str | None = None) -> ModelChoice:
    """Argument, then env (extra_env first, then the family's own), then the table default."""
    provider = provider or family or "unknown"
    if override is not None:
        model_id = override if isinstance(override, str) else type(override).__name__
        return ModelChoice(model_id, "argument", provider, backend)
    for name in (*extra_env, *MODEL_ENV.get(family or "", ())):
        value = os.getenv(name)
        if value and value.strip():
            return ModelChoice(value.strip(), f"env:{name}", provider, backend)
    default = DEFAULT_MODELS.get(family or "")
    if default:
        return ModelChoice(default, "default", provider, backend)
    return ModelChoice(None, "unset", provider, backend)
