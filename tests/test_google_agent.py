import asyncio
from collections.abc import AsyncGenerator
from typing import Any

import pytest
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from pydantic import PrivateAttr

from openagi_lab.agent import (
    AgentProviderFactory,
    ClaudeAgentFactory,
    GoogleAdkAgentFactory,
    OpenAIAgentFactory,
    get_agent_factory,
)
from openagi_lab.agent.google_agent import build_google_agent, build_google_tools, run_agent, run_conversation
from openagi_lab.agent.tools import TOOL_NAMES, AgentSession


class _FakeToolContext:
    """Minimal ToolContext stub for direct FunctionTool.run_async unit tests."""
    tool_confirmation = None


def call_tool(rt, user, name, args):
    pr = rt.policy.principal(user)
    session = AgentSession(pr)
    tools = {t.name: t for t in build_google_tools(rt, pr, session)}
    res = asyncio.run(tools[name].run_async(args=args, tool_context=_FakeToolContext()))
    return res, session


class _ScriptedAdkLlm(BaseLlm):
    """Deterministic fake BaseLlm for testing the real Google ADK InMemoryRunner loop offline."""

    model: str = "gemini-test"
    _steps: list[Any] = PrivateAttr(default_factory=list)
    _seen_requests: list[LlmRequest] = PrivateAttr(default_factory=list)

    def __init__(self, steps, **kwargs):
        super().__init__(**kwargs)
        self._steps = list(steps)
        self._seen_requests = []

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        self._seen_requests.append(llm_request)
        step = self._steps.pop(0)
        parts = step(llm_request) if callable(step) else step
        yield LlmResponse(
            content=types.Content(role="model", parts=parts),
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=12,
                candidates_token_count=6,
                total_token_count=18,
            ),
            turn_complete=True,
        )


def _fc(name: str, args: dict[str, Any]) -> types.Part:
    return types.Part.from_function_call(name=name, args=args)


def _text(text: str) -> types.Part:
    return types.Part(text=text)


# ---------------------------------------------------------------- Abstract Factory
def test_abstract_factory_contract_and_aliases():
    for alias, cls in (
        ("anthropic", ClaudeAgentFactory),
        ("claude", ClaudeAgentFactory),
        ("openai", OpenAIAgentFactory),
        ("google", GoogleAdkAgentFactory),
        ("gemini", GoogleAdkAgentFactory),
        ("adk", GoogleAdkAgentFactory),
        ("google-adk", GoogleAdkAgentFactory),
    ):
        factory = get_agent_factory(alias)
        assert isinstance(factory, AgentProviderFactory)
        assert isinstance(factory, cls)

    with pytest.raises(ValueError, match="Unsupported agent provider"):
        get_agent_factory("unknown-sdk")


# ---------------------------------------------------------------- ADK FunctionTools
def test_google_tools_register_all_and_build_agent(rt):
    pr = rt.policy.principal("dr_rao")
    session = AgentSession(pr)
    tools = {t.name: t for t in build_google_tools(rt, pr, session)}
    assert set(tools) == set(TOOL_NAMES)

    agent = build_google_agent(rt, pr, session, model="gemini-3.5-flash-lite")
    assert agent.model == "gemini-3.5-flash-lite"
    assert len(agent.tools) == len(TOOL_NAMES)


def test_google_grounded_context_and_clarification(rt):
    res, session = call_tool(rt, "dr_rao", "get_grounded_context", {"query": "HbA1c target type 2 diabetes"})
    assert "C-001" in session.evidence_ids and "<grounded_context" in res["result"]

    res_amb, sess_amb = call_tool(rt, "dr_rao", "get_grounded_context", {"query": "first-line therapy for MS"})
    assert "<clarifications_needed>" in res_amb["result"] and sess_amb.clarifications_asked

    res_clar, _ = call_tool(
        rt,
        "dr_rao",
        "get_grounded_context",
        {"query": "first-line therapy for MS", "clarifications": {"ms": "hc:MultipleSclerosis"}},
    )
    assert "C-012" in res_clar["result"] and "<clarifications_needed>" not in res_clar["result"]


def test_google_principal_bound_and_policy_enforced(rt):
    denied, _ = call_tool(rt, "nurse_kim", "get_patient_summary", {"patient_id": "P0002"})
    assert "error" in denied and "care relationship" in denied["error"]

    redacted, session = call_tool(rt, "nurse_kim", "get_patient_summary", {"patient_id": "P0003"})
    assert "Asthma" in redacted["result"]
    assert "Sertraline" not in redacted["result"]
    assert "F-P0003" in session.evidence_ids

    bad_sparql, _ = call_tool(rt, "res_lee", "run_sparql", {"query": "SELECT ?n WHERE { ?p hc:name ?n }"})
    assert "error" in bad_sparql and "Access denied:" in bad_sparql["error"]

    order_res, _ = call_tool(rt, "dr_rao", "propose_lab_order", {"patient_id": "P0002", "lab_test": "hc:HbA1c"})
    assert "ORD-0001" in order_res["result"]
    assert rt.audit.verify()[0]


# ---------------------------------------------------------------- InMemoryRunner loop (offline)
def test_google_runner_executes_tool_and_verifies_grounding(rt, capsys):
    llm = _ScriptedAdkLlm([
        [_fc("get_grounded_context", {"query": "HbA1c target in T2DM"})],
        [_text("Target HbA1c is below 7% for many nonpregnant adults [C-001].")],
    ])
    run = asyncio.run(
        run_agent(rt, rt.policy.principal("dr_rao"), "HbA1c target in T2DM?", model=llm, verbose=True)
    )
    captured = capsys.readouterr().out
    assert "[tool] get_grounded_context(" in captured
    assert run.provider == "google"
    assert run.called("get_grounded_context")
    assert run.turns == 2
    assert run.total_tokens == 36
    assert run.grounding.ok
    assert "C-001" in run.grounding.cited


def test_google_runner_logs_grounding_violation(rt):
    llm = _ScriptedAdkLlm([
        [_fc("get_grounded_context", {"query": "HbA1c target in T2DM"})],
        [_text("Take hc:Fakeomycin [C-999].")],
    ])
    run = asyncio.run(run_agent(rt, rt.policy.principal("dr_rao"), "HbA1c target?", model=llm))
    assert not run.grounding.ok
    assert len(run.grounding.violations) == 2
    assert rt.backlog.items("grounding_failure")


def test_google_conversation_keeps_context_across_turns(rt):
    llm = _ScriptedAdkLlm([
        [_fc("get_grounded_context", {"query": "first-line management for MS"})],
        [_text("Did you mean multiple sclerosis, mitral stenosis, or morphine sulfate?")],
        [_fc("get_grounded_context", {
            "query": "first-line management for MS",
            "clarifications": {"ms": "hc:MultipleSclerosis"},
        })],
        [_text("For multiple sclerosis, disease-modifying therapy is used [C-012].")],
    ])
    runs = asyncio.run(
        run_conversation(
            rt,
            rt.policy.principal("dr_rao"),
            ["What is the first-line management for MS?", "I meant multiple sclerosis."],
            model=llm,
        )
    )
    assert len(runs) == 2
    assert runs[0].grounding.ok and runs[0].session.clarifications_asked
    assert [n for n, _ in runs[0].tool_calls] == ["get_grounded_context"]
    assert [n for n, _ in runs[1].tool_calls] == ["get_grounded_context"]
    assert runs[1].grounding.ok and "C-012" in runs[1].grounding.cited
    # Turn 2 received Turn 1 contents in the ADK session
    assert len(llm._seen_requests[2].contents) > len(llm._seen_requests[0].contents)


def test_google_runner_handles_max_turns_exceeded(rt):
    llm = _ScriptedAdkLlm([
        [_fc("resolve_concepts", {"text": "T2DM"})],
        [_fc("resolve_concepts", {"text": "T2DM"})],
    ])
    run = asyncio.run(run_agent(rt, rt.policy.principal("dr_rao"), "T2DM?", model=llm, max_turns=1))
    assert run.is_error
    assert "Max LLM calls" in run.answer or "limit" in run.answer.lower()
