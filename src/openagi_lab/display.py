"""Tiny console helpers for the examples."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def load_dotenv(path: str | Path = ".env") -> None:
    """Populate os.environ from a .env file without overriding already-set variables."""
    env_path = Path(path)
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            os.environ.setdefault(key, val)


def banner(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def sub(title: str) -> None:
    print(f"\n--- {title}")


def require_api_key(provider: str = "claude") -> None:
    from .agent import get_agent_factory

    load_dotenv()
    factory = get_agent_factory(provider)
    if not factory.has_credentials():
        sys.exit(
            f"{factory.api_key_env} is not set. The {factory.sdk_name} examples call the live API.\n"
            "Copy .env.example to .env, add your key, and run:  export $(cat .env | xargs)\n"
            "Examples 01-05 and the pytest suite work offline without a key."
        )


def parse_agent_example(argv: list[str] | None = None):
    """Parse optional --provider / --model flags for examples 06-10 and validate credentials."""
    from .agent import PROVIDER_ALIASES, get_agent_factory

    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--provider", choices=PROVIDER_ALIASES, default=None,
                    help="agent SDK provider (default: AGENT_PROVIDER env, single configured key, or anthropic)")
    ap.add_argument("--model", default=None,
                    help="override model (default: provider model env var)")
    args = ap.parse_args(argv)
    factory = get_agent_factory(args.provider)
    require_api_key(factory.provider)
    print(f"Using {factory.provider} model: {factory.resolve_model_choice(args.model).describe()}")
    # Return the raw override (None unless --model was given): every adapter resolves None through the shared
    # table, and scorecards can then report whether the id came from an argument, an env var or the default.
    return factory.provider, factory.run_agent, factory.run_conversation, args.model


def print_run(run) -> None:
    print(f"\nQ: {run.question}")
    print("Tools called:", [n.split("__")[-1] for n, _ in run.tool_calls] or "none")
    print(f"A: {run.answer}")
    g = run.grounding
    tail = ""
    if run.cost_usd:
        tail = f" | cost=${run.cost_usd:.4f}"
    elif getattr(run, "total_tokens", None):
        tail = f" | tokens={run.total_tokens}"
    print(f"Citation check: {g.label if g.ok else 'VIOLATIONS ' + str(g.violations)} | cited={g.cited}{tail}")
