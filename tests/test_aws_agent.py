import asyncio
import json

from strands.models.anthropic import AnthropicModel
from strands.models.gemini import GeminiModel
from strands.models.model import Model
from strands.models.openai import OpenAIModel

from openagi_lab.agent import AgentProviderFactory, AwsStrandsAgentFactory, get_agent_factory
from openagi_lab.agent.aws_agent import (
    build_strands_agent,
    build_strands_model,
    build_strands_tools,
    run_agent,
    run_conversation,
)
from openagi_lab.agent.tools import TOOL_NAMES, AgentSession


def call_tool(rt, user, name, args):
    pr = rt.policy.principal(user)
    session = AgentSession(pr)
    tools = {t.tool_name: t for t in build_strands_tools(rt, pr, session)}
    res = tools[name]._tool_func(**args)
    return res, session


class _ScriptedStrandsModel(Model):
    """Deterministic fake Strands Model for testing the real Strands Agent loop offline."""

    def __init__(self, turns):
        self._turns = list(turns)
        self.seen_messages = []

    def update_config(self, **kwargs):
        pass

    def get_config(self):
        return {"model_id": "strands-fake"}

    def structured_output(self, *args, **kwargs):
        raise NotImplementedError

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        self.seen_messages.append(list(messages))
        turn = self._turns.pop(0)
        events = turn(messages) if callable(turn) else turn
        for ev in events:
            yield ev


def _tool_turn(call_id: str, name: str, args: dict):
    return [
        {"messageStart": {"role": "assistant"}},
        {"contentBlockStart": {"start": {"toolUse": {"toolUseId": call_id, "name": name}}}},
        {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(args)}}}},
        {"contentBlockStop": {}},
        {"messageStop": {"stopReason": "tool_use"}},
        {"metadata": {"usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15}, "metrics": {"latencyMs": 1}}},
    ]


def _text_turn(text: str):
    return [
        {"messageStart": {"role": "assistant"}},
        {"contentBlockStart": {"start": {}}},
        {"contentBlockDelta": {"delta": {"text": text}}},
        {"contentBlockStop": {}},
        {"messageStop": {"stopReason": "end_turn"}},
        {"metadata": {"usage": {"inputTokens": 12, "outputTokens": 6, "totalTokens": 18}, "metrics": {"latencyMs": 1}}},
    ]


# ---------------------------------------------------------------- Factory & model resolution
def test_aws_factory_aliases_and_existing_key_model_reuse(monkeypatch):
    for alias in ("aws", "strands", "aws-strands"):
        factory = get_agent_factory(alias)
        assert isinstance(factory, AgentProviderFactory)
        assert isinstance(factory, AwsStrandsAgentFactory)

    for var in (
        "OPENAI_API_KEY", "OPENAI_MODEL", "ANTHROPIC_API_KEY", "CLAUDE_MODEL",
        "GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_MODEL",
        "STRANDS_MODEL_PROVIDER", "AWS_STRANDS_BACKEND", "STRANDS_MODEL", "AWS_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-6-luna")
    m_openai = build_strands_model()
    assert isinstance(m_openai, OpenAIModel)
    assert m_openai.get_config()["model_id"] == "gpt-6-luna"

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("CLAUDE_MODEL", "claude-sonnet-5-5")
    monkeypatch.setenv("STRANDS_MODEL_PROVIDER", "anthropic")
    m_ant = build_strands_model()
    assert isinstance(m_ant, AnthropicModel)
    assert m_ant.get_config()["model_id"] == "claude-sonnet-5-5"

    monkeypatch.setenv("GEMINI_API_KEY", "AIza-test")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("STRANDS_MODEL_PROVIDER", "google")
    m_gem = build_strands_model()
    assert isinstance(m_gem, GeminiModel)
    assert m_gem.get_config()["model_id"] == "gemini-3.5-flash-lite"


# ---------------------------------------------------------------- Strands @tool endpoints
def test_aws_tools_register_all_and_enforce_policy(rt):
    pr = rt.policy.principal("dr_rao")
    session = AgentSession(pr)
    tools = {t.tool_name: t for t in build_strands_tools(rt, pr, session)}
    assert set(tools) == set(TOOL_NAMES)

    agent = build_strands_agent(rt, pr, session, model=_ScriptedStrandsModel([]))
    assert agent.model is not None

    ctx_res, ctx_sess = call_tool(rt, "dr_rao", "get_grounded_context", {"query": "HbA1c target type 2 diabetes"})
    assert "C-001" in ctx_sess.evidence_ids and "<grounded_context" in ctx_res

    denied, _ = call_tool(rt, "nurse_kim", "get_patient_summary", {"patient_id": "P0002"})
    assert isinstance(denied, dict) and denied["status"] == "error"
    assert "care relationship" in denied["content"][0]["text"]

    redacted, red_sess = call_tool(rt, "nurse_kim", "get_patient_summary", {"patient_id": "P0003"})
    assert "Asthma" in redacted and "Sertraline" not in redacted
    assert "F-P0003" in red_sess.evidence_ids

    order_res, _ = call_tool(rt, "dr_rao", "propose_lab_order", {"patient_id": "P0002", "lab_test": "hc:HbA1c"})
    assert "ORD-0001" in order_res
    assert rt.audit.verify()[0]


# ---------------------------------------------------------------- Strands Agent loop (offline)
def test_aws_runner_executes_tool_and_verifies_grounding(rt, capsys):
    model = _ScriptedStrandsModel([
        _tool_turn("t1", "get_grounded_context", {"query": "HbA1c target in T2DM"}),
        _text_turn("Target HbA1c is below 7% for many nonpregnant adults [C-001]."),
    ])
    run = asyncio.run(
        run_agent(rt, rt.policy.principal("dr_rao"), "HbA1c target in T2DM?", model=model, verbose=True)
    )
    captured = capsys.readouterr().out
    assert "[tool] get_grounded_context(" in captured
    assert run.provider == "aws"
    assert run.called("get_grounded_context")
    assert run.turns == 2
    assert run.total_tokens == 33
    assert run.grounding.ok
    assert "C-001" in run.grounding.cited


def test_aws_runner_logs_grounding_violation(rt):
    model = _ScriptedStrandsModel([
        _tool_turn("t1", "get_grounded_context", {"query": "HbA1c target in T2DM"}),
        _text_turn("Take hc:Fakeomycin [C-999]."),
    ])
    run = asyncio.run(run_agent(rt, rt.policy.principal("dr_rao"), "HbA1c target?", model=model))
    assert not run.grounding.ok
    assert len(run.grounding.violations) == 2
    assert rt.backlog.items("grounding_failure")


def test_aws_conversation_keeps_context_across_turns(rt):
    model = _ScriptedStrandsModel([
        _tool_turn("t1", "get_grounded_context", {"query": "first-line management for MS"}),
        _text_turn("Did you mean multiple sclerosis, mitral stenosis, or morphine sulfate?"),
        _tool_turn("t2", "get_grounded_context", {
            "query": "first-line management for MS",
            "clarifications": {"ms": "hc:MultipleSclerosis"},
        }),
        _text_turn("For multiple sclerosis, disease-modifying therapy is used [C-012]."),
    ])
    runs = asyncio.run(
        run_conversation(
            rt,
            rt.policy.principal("dr_rao"),
            ["What is the first-line management for MS?", "I meant multiple sclerosis."],
            model=model,
        )
    )
    assert len(runs) == 2
    assert runs[0].grounding.ok and runs[0].session.clarifications_asked
    assert [n for n, _ in runs[0].tool_calls] == ["get_grounded_context"]
    assert [n for n, _ in runs[1].tool_calls] == ["get_grounded_context"]
    assert runs[1].grounding.ok and "C-012" in runs[1].grounding.cited
    assert len(model.seen_messages[2]) > len(model.seen_messages[0])


def test_aws_runner_handles_limit_turns(rt):
    model = _ScriptedStrandsModel([
        _tool_turn("t1", "resolve_concepts", {"text": "T2DM"}),
        _text_turn("unreachable"),
    ])
    run = asyncio.run(run_agent(rt, rt.policy.principal("dr_rao"), "T2DM?", model=model, max_turns=1))
    assert run.is_error
    assert "limit_turns" in run.answer
