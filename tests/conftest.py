import importlib.util

import pytest

from openagi_lab.runtime import Runtime


def _have(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:          # parent package (e.g. "google") is not installed
        return False


# Provider SDKs are optional extras. Tests that exercise an adapter are skipped when its SDK is absent,
# so the core suite runs on `pip install -e ".[dev]"` alone.
_SDK_TESTS = {
    "test_openai_agent.py": ("agents", "openai"),
    "test_google_agent.py": ("google.adk", "google.genai"),
    "test_aws_agent.py": ("strands", "claude_agent_sdk", "agents", "google.adk"),
    "test_live_agent.py": ("claude_agent_sdk", "agents", "google.adk", "strands"),
}
collect_ignore = [name for name, mods in _SDK_TESTS.items() if not all(_have(m) for m in mods)]


@pytest.fixture
def rt():
    """Fresh runtime per test: ingestion, audit log and backlog are mutable state."""
    return Runtime.build()


@pytest.fixture
def who(rt):
    return rt.policy.principal
