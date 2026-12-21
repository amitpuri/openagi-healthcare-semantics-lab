import asyncio
import json

from agents import Usage
from agents.items import ModelResponse
from agents.models.interface import Model
from agents.tool_context import ToolContext
from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText

from openagi_lab.agent.openai_agent import build_openai_agent, build_openai_tools, run_agent, run_conversation
from openagi_lab.agent.tools import TOOL_NAMES, AgentSession


def call_tool(rt, user, name, args):
    pr = rt.policy.principal(user)
    session = AgentSession(pr)
    tools = {t.name: t for t in build_openai_tools(rt, pr, session)}
    tool = tools[name]
    ctx = ToolContext(
        context=None,
        tool_name=name,
        tool_call_id="call_test",
        tool_arguments=json.dumps(args),
    )
    res = asyncio.run(tool.on_invoke_tool(ctx, json.dumps(args)))
    return res, session


class _ScriptedModel(Model):
    """Deterministic fake Model for testing the real OpenAI Runner loop offline."""

    def __init__(self, steps):
        self._steps = list(steps)
        self.seen_inputs = []

    async def get_response(
        self,
        system_instructions,
        input,
        model_settings,
        tools,
        output_schema,
        handoffs,
        tracing,
        *,
        previous_response_id,
        conversation_id,
        prompt,
    ) -> ModelResponse:
        self.seen_inputs.append(input)
        step = self._steps.pop(0)
        out = step(input) if callable(step) else step
        return ModelResponse(
            output=out,
            usage=Usage(requests=1, input_tokens=10, output_tokens=5, total_tokens=15),
            response_id=f"resp_{len(self.seen_inputs)}",
        )

    def stream_response(self, *args, **kwargs):
        raise NotImplementedError


def _tool_call(call_id: str, name: str, args: dict) -> ResponseFunctionToolCall:
    return ResponseFunctionToolCall(
        id=f"fc_{call_id}",
        call_id=call_id,
        name=name,
        arguments=json.dumps(args),
        type="function_call",
    )


def _message(msg_id: str, text: str) -> ResponseOutputMessage:
    return ResponseOutputMessage(
        id=msg_id,
        role="assistant",
        status="completed",
        type="message",
        content=[ResponseOutputText(text=text, type="output_text", annotations=[])],
    )


# ---------------------------------------------------------------- FunctionTools
def test_openai_tools_register_all_and_schema_modes(rt):
    pr = rt.policy.principal("dr_rao")
    tools = {t.name: t for t in build_openai_tools(rt, pr, AgentSession(pr))}
    assert set(tools) == set(TOOL_NAMES)
    assert tools["get_grounded_context"].strict_json_schema is False
    assert tools["validate_plan"].strict_json_schema is False
    assert tools["get_patient_summary"].strict_json_schema is True
    assert tools["propose_lab_order"].strict_json_schema is True

    agent = build_openai_agent(rt, pr, AgentSession(pr), model="gpt-5.4")
    assert agent.model == "gpt-5.4"
    assert len(agent.tools) == len(TOOL_NAMES)


def test_openai_grounded_context_and_clarification(rt):
    res, session = call_tool(rt, "dr_rao", "get_grounded_context", {"query": "HbA1c target type 2 diabetes"})
    assert "C-001" in session.evidence_ids and "<grounded_context" in res

    res_amb, sess_amb = call_tool(rt, "dr_rao", "get_grounded_context", {"query": "first-line therapy for MS"})
    assert "<clarifications_needed>" in res_amb and sess_amb.clarifications_asked

    res_clar, _ = call_tool(
        rt,
        "dr_rao",
        "get_grounded_context",
        {"query": "first-line therapy for MS", "clarifications": {"ms": "hc:MultipleSclerosis"}},
    )
    assert "C-012" in res_clar and "<clarifications_needed>" not in res_clar


def test_openai_principal_is_bound_not_model_supplied(rt):
    # Even if extra 'user' key is passed in raw JSON, nurse_kim cannot escalate to dr_rao.
    res, _ = call_tool(rt, "nurse_kim", "get_patient_summary", {"patient_id": "P0002", "user": "dr_rao"})
    assert "care relationship" in res or "Invalid JSON input" in res


def test_openai_patient_summary_redacts_for_nurse(rt):
    res, session = call_tool(rt, "nurse_kim", "get_patient_summary", {"patient_id": "P0003"})
    out = json.loads(res)
    labels = [c["label"] for c in out["conditions"]] + [m["label"] for m in out["medications"]]
    assert "Asthma" in labels and "Albuterol" in labels
    assert not any(x in labels for x in ("Major depressive disorder", "Sertraline"))
    assert "F-P0003" in session.evidence_ids


def test_openai_sparql_and_lab_order_tools(rt):
    denied, _ = call_tool(rt, "res_lee", "run_sparql", {"query": "SELECT ?n WHERE { ?p hc:name ?n }"})
    assert denied.startswith("Access denied:")

    allowed, session = call_tool(
        rt,
        "res_lee",
        "run_sparql",
        {"query": "SELECT (COUNT(DISTINCT ?p) AS ?n) WHERE { ?p hc:hasCondition hc:Type2Diabetes }"},
    )
    assert json.loads(allowed)["rows"] == [["2"]]
    assert "F-sparql" in session.evidence_ids

    plan_res, _ = call_tool(
        rt,
        "dr_rao",
        "validate_plan",
        {"steps": [{"action": "order_lab_test", "patient_id": "P0002", "lab_test": "hc:HbA1c"}]},
    )
    assert json.loads(plan_res)[0]["ok"] is True

    order_res, _ = call_tool(rt, "dr_rao", "propose_lab_order", {"patient_id": "P0002", "lab_test": "hc:HbA1c"})
    assert "ORD-0001" in order_res
    assert rt.audit.verify()[0]


# ---------------------------------------------------------------- Runner loop (offline)
def test_openai_runner_executes_tool_and_verifies_grounding(rt, capsys):
    model = _ScriptedModel([
        [_tool_call("c1", "get_grounded_context", {"query": "HbA1c target in T2DM"})],
        [_message("m1", "Target HbA1c is below 7% for many nonpregnant adults [C-001].")],
    ])
    run = asyncio.run(
        run_agent(rt, rt.policy.principal("dr_rao"), "HbA1c target in T2DM?", model=model, verbose=True)
    )
    captured = capsys.readouterr().out
    assert "[tool] get_grounded_context(" in captured
    assert run.called("get_grounded_context")
    assert run.turns == 2
    assert run.total_tokens == 30
    assert run.grounding.ok
    assert "C-001" in run.grounding.cited


def test_openai_runner_logs_grounding_violation(rt):
    model = _ScriptedModel([
        [_tool_call("c1", "get_grounded_context", {"query": "HbA1c target in T2DM"})],
        [_message("m1", "Take hc:Fakeomycin [C-999].")],
    ])
    run = asyncio.run(run_agent(rt, rt.policy.principal("dr_rao"), "HbA1c target?", model=model))
    assert not run.grounding.ok
    assert len(run.grounding.violations) == 2
    assert rt.backlog.items("grounding_failure")


def test_openai_conversation_keeps_context_across_turns(rt):
    model = _ScriptedModel([
        [_tool_call("c1", "get_grounded_context", {"query": "first-line management for MS"})],
        [_message("m1", "Did you mean multiple sclerosis, mitral stenosis, or morphine sulfate?")],
        [_tool_call("c2", "get_grounded_context", {
            "query": "first-line management for MS",
            "clarifications": {"ms": "hc:MultipleSclerosis"},
        })],
        [_message("m2", "For multiple sclerosis, disease-modifying therapy is used [C-012].")],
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
    # Turn 2 received Turn 1 history from SQLiteSession
    assert len(model.seen_inputs[2]) > len(model.seen_inputs[0])


def test_openai_runner_handles_max_turns_exceeded(rt):
    model = _ScriptedModel([
        [_tool_call("c1", "resolve_concepts", {"text": "T2DM"})],
    ])
    run = asyncio.run(run_agent(rt, rt.policy.principal("dr_rao"), "T2DM?", model=model, max_turns=1))
    assert run.is_error
    assert "Max turns" in run.answer


def test_provider_and_model_resolution(tmp_path, monkeypatch):
    from openagi_lab.agent import (
        ClaudeAgentFactory,
        GoogleAdkAgentFactory,
        OpenAIAgentFactory,
        get_agent_factory,
        get_agent_runners,
        resolve_model,
        resolve_provider,
    )
    from openagi_lab.display import load_dotenv

    env_file = tmp_path / ".env"
    env_file.write_text(
        'OPENAI_API_KEY="sk-test"\n'
        'OPENAI_MODEL=gpt-6-luna\n'
        'CLAUDE_MODEL=claude-sonnet-5-5\n'
        'GEMINI_MODEL=gemini-3.5-flash-lite\n'
    )
    monkeypatch.chdir(tmp_path)
    for var in (
        "AGENT_PROVIDER", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY",
        "GOOGLE_API_KEY", "GOOGLE_GENAI_USE_VERTEXAI", "OPENAI_MODEL", "CLAUDE_MODEL", "GEMINI_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)

    load_dotenv(env_file)
    assert isinstance(get_agent_factory(), OpenAIAgentFactory)
    assert resolve_provider() == "openai"
    assert resolve_model("openai") == "gpt-6-luna"
    assert resolve_model("anthropic") == "claude-sonnet-5-5"
    assert resolve_model("google") == "gemini-3.5-flash-lite"
    assert isinstance(get_agent_factory("claude"), ClaudeAgentFactory)
    assert isinstance(get_agent_factory("adk"), GoogleAdkAgentFactory)

    import inspect

    monkeypatch.setenv("AGENT_PROVIDER", "claude")
    assert resolve_provider() == "anthropic"
    provider, run_fn, conv_fn = get_agent_runners("openai")
    assert provider == "openai"
    assert inspect.iscoroutinefunction(run_fn) and inspect.iscoroutinefunction(conv_fn)

