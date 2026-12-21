"""R17: one defaults table, aligned with .env.example, and visible in every scorecard."""
import re
from pathlib import Path

import pytest

from openagi_lab.agent.models import DEFAULT_MODELS, MODEL_ENV, resolve_model_choice

ROOT = Path(__file__).resolve().parents[1]
ALL_ENV = [v for vs in MODEL_ENV.values() for v in vs] + ["STRANDS_MODEL", "AWS_MODEL"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in ALL_ENV + ["STRANDS_MODEL_PROVIDER", "AWS_STRANDS_BACKEND", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
                          "GEMINI_API_KEY", "GOOGLE_API_KEY"]:
        monkeypatch.delenv(var, raising=False)


def test_defaults_table_matches_env_example():
    example = (ROOT / ".env.example").read_text()
    pinned = dict(re.findall(r"^#\s*([A-Z_]+_MODEL)=(\S+)", example, re.M))
    for family, env_names in MODEL_ENV.items():
        assert pinned[env_names[0]] == DEFAULT_MODELS[family], f"{env_names[0]} in .env.example disagrees with the table"


def test_resolution_order_is_argument_then_env_then_default(monkeypatch):
    assert resolve_model_choice("openai").source == "default"
    assert resolve_model_choice("openai").model_id == DEFAULT_MODELS["openai"]
    monkeypatch.setenv("OPENAI_MODEL", "from-env")
    c = resolve_model_choice("openai")
    assert (c.model_id, c.source) == ("from-env", "env:OPENAI_MODEL")
    c = resolve_model_choice("openai", "from-arg")
    assert (c.model_id, c.source) == ("from-arg", "argument")


def test_secondary_env_names_still_work(monkeypatch):
    monkeypatch.setenv("GOOGLE_MODEL", "g-old")
    assert resolve_model_choice("google").source == "env:GOOGLE_MODEL"


def test_an_unknown_family_is_unset_not_guessed():
    c = resolve_model_choice(None)
    assert c.model_id is None and c.source == "unset" and "provider default" in c.describe()


def test_describe_names_the_source():
    assert resolve_model_choice("anthropic").describe() == f"{DEFAULT_MODELS['anthropic']} [default]"


def test_no_hard_coded_model_ids_outside_the_table():
    """Model ids live in models.py only; adapters must not carry their own fallbacks (they drifted before)."""
    ids = set(DEFAULT_MODELS.values())
    offenders = []
    for path in (ROOT / "src" / "openagi_lab").rglob("*.py"):
        if path.name == "models.py":
            continue
        text = path.read_text()
        offenders += [f"{path.name}: {m}" for m in re.findall(r"""["'](gpt-[\w.\-]+|claude-[\w.\-]+|gemini-[\w.\-]+)["']""", text)]
        offenders += [f"{path.name}: {i}" for i in ids if i in text]
    assert not offenders, offenders


def test_scorecard_header_names_the_model(monkeypatch, capsys):
    import asyncio

    from openagi_lab import scenarios
    monkeypatch.setattr(scenarios, "SCENARIOS", [])
    pytest.importorskip("claude_agent_sdk")
    scenarios.run_scenario_suite(lambda *a, **k: None, provider="anthropic")
    out = capsys.readouterr().out
    assert f"Model: {DEFAULT_MODELS['anthropic']} [default]" in out and "model=" in out
    assert asyncio  # keep import used
