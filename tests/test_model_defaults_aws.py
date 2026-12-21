"""R17 for the Strands harness: its model is the backing vendor's model, and the scorecard says so."""
import pytest

pytest.importorskip("strands")

from openagi_lab.agent.aws_agent import AwsStrandsAgentFactory, build_strands_model  # noqa: E402
from openagi_lab.agent.models import DEFAULT_MODELS  # noqa: E402


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in ("STRANDS_MODEL", "AWS_MODEL", "STRANDS_MODEL_PROVIDER", "AWS_STRANDS_BACKEND", "OPENAI_API_KEY",
                "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_MODEL", "CLAUDE_MODEL", "GEMINI_MODEL"):
        monkeypatch.delenv(var, raising=False)


@pytest.mark.parametrize("key,backend,family", [
    ("OPENAI_API_KEY", "openai", "openai"),
    ("ANTHROPIC_API_KEY", "anthropic", "anthropic"),
    ("GEMINI_API_KEY", "gemini", "google"),
])
def test_strands_uses_the_shared_defaults_and_reports_its_backend(monkeypatch, key, backend, family):
    monkeypatch.setenv(key, "k")
    choice = AwsStrandsAgentFactory().resolve_model_choice()
    assert (choice.model_id, choice.source, choice.backend) == (DEFAULT_MODELS[family], "default", backend)
    assert build_strands_model().get_config()["model_id"] == DEFAULT_MODELS[family]
    assert f"via the {backend} backend" in choice.describe()


def test_strands_specific_override_wins_over_the_vendor_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("OPENAI_MODEL", "vendor")
    monkeypatch.setenv("STRANDS_MODEL", "harness")
    c = AwsStrandsAgentFactory().resolve_model_choice()
    assert (c.model_id, c.source) == ("harness", "env:STRANDS_MODEL")


def test_bedrock_has_no_default_and_says_so():
    c = AwsStrandsAgentFactory().resolve_model_choice()
    assert c.backend == "bedrock" and c.model_id is None and c.source == "unset"
