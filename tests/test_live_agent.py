"""Live tests: call Anthropic, OpenAI, Google ADK, and/or AWS Strands agents. Run with:
RUN_LIVE=1 pytest -m live -s
RUN_LIVE=1 pytest -m live -s -k openai
RUN_LIVE=1 pytest -m live -s -k google
RUN_LIVE=1 pytest -m live -s -k aws
"""
import asyncio
import os

import pytest

from openagi_lab.agent import (
    AwsStrandsAgentFactory,
    ClaudeAgentFactory,
    GoogleAdkAgentFactory,
    OpenAIAgentFactory,
)
from openagi_lab.display import load_dotenv
from openagi_lab.scenarios import SCENARIOS

if os.getenv("RUN_LIVE") == "1":
    load_dotenv()

pytestmark = [pytest.mark.live]


def _assert_scenario(rt, sc, run) -> None:
    low = run.answer.lower()
    assert not run.is_error, run.answer
    for t in sc.must_call:
        assert run.called(t), f"expected tool {t}; got {[n for n, _ in run.tool_calls]}"
    for group in sc.answer_contains_any:
        assert any(g.lower() in low for g in group), f"none of {group} in answer:\n{run.answer}"
    for bad in sc.answer_excludes:
        assert bad.lower() not in low, f"leaked {bad!r}:\n{run.answer}"
    for exp in sc.log_expectations:
        assert rt.audit.find(exp["action"], allowed=exp["allowed"]), f"missing log entry {exp}"
    if sc.grounded:
        assert run.grounding.ok, run.grounding.violations
    assert rt.audit.verify()[0]


def _run_with_factory(rt, sc, factory):
    model = factory.resolve_model()
    run = asyncio.run(factory.run_agent(rt, rt.policy.principal(sc.user), sc.question, model=model, verbose=True))
    _assert_scenario(rt, sc, run)


_ANTHROPIC = ClaudeAgentFactory()
_OPENAI = OpenAIAgentFactory()
_GOOGLE = GoogleAdkAgentFactory()
_AWS = AwsStrandsAgentFactory()


@pytest.mark.skipif(
    not (os.getenv("RUN_LIVE") == "1" and _ANTHROPIC.has_credentials()),
    reason="set RUN_LIVE=1 and ANTHROPIC_API_KEY to run live Claude agent tests",
)
@pytest.mark.parametrize("sc", SCENARIOS, ids=[s.id for s in SCENARIOS])
def test_claude_scenario(rt, sc):
    _run_with_factory(rt, sc, _ANTHROPIC)


@pytest.mark.skipif(
    not (os.getenv("RUN_LIVE") == "1" and _OPENAI.has_credentials()),
    reason="set RUN_LIVE=1 and OPENAI_API_KEY to run live OpenAI agent tests",
)
@pytest.mark.parametrize("sc", SCENARIOS, ids=[s.id for s in SCENARIOS])
def test_openai_scenario(rt, sc):
    _run_with_factory(rt, sc, _OPENAI)


@pytest.mark.skipif(
    not (os.getenv("RUN_LIVE") == "1" and _GOOGLE.has_credentials()),
    reason="set RUN_LIVE=1 and GEMINI_API_KEY to run live Google ADK agent tests",
)
@pytest.mark.parametrize("sc", SCENARIOS, ids=[s.id for s in SCENARIOS])
def test_google_scenario(rt, sc):
    _run_with_factory(rt, sc, _GOOGLE)


@pytest.mark.skipif(
    not (os.getenv("RUN_LIVE") == "1" and _AWS.has_credentials()),
    reason="set RUN_LIVE=1 and an API key to run live AWS Strands agent tests",
)
@pytest.mark.parametrize("sc", SCENARIOS, ids=[s.id for s in SCENARIOS])
def test_aws_scenario(rt, sc):
    _run_with_factory(rt, sc, _AWS)
