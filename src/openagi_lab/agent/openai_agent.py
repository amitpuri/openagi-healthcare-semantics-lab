"""OpenAI Agents SDK factory and runner: one-shot (Runner.run) and multi-turn (SQLiteSession) agents."""
from __future__ import annotations

import json
import os
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from agents import (
    Agent,
    AgentsException,
    FunctionTool,
    OpenAIProvider,
    RunConfig,
    RunContextWrapper,
    RunHooks,
    Runner,
    SQLiteSession,
    Tool,
    function_tool,
)
from agents.models.interface import Model
from openai import AsyncOpenAI

from ..policy.service import Principal
from .base import SYSTEM_PROMPT, AgentProviderFactory, AgentRun, finalize_run
from .tools import TOOL_DESCRIPTIONS, AgentSession, SemanticsToolkit

if TYPE_CHECKING:
    from ..runtime import Runtime


def build_openai_tools(rt: Runtime, principal: Principal, session: AgentSession) -> list[FunctionTool]:
    """Build OpenAI Agents SDK FunctionTools bound to a fixed Runtime, Principal, and AgentSession."""
    tk = SemanticsToolkit(rt, principal, session)

    @function_tool(name_override="resolve_concepts", description_override=TOOL_DESCRIPTIONS["resolve_concepts"])
    def resolve_concepts(text: str) -> str:
        _, out = tk.resolve_concepts(text)
        return out

    @function_tool(
        name_override="get_grounded_context",
        description_override=TOOL_DESCRIPTIONS["get_grounded_context"],
        strict_mode=False,
    )
    def get_grounded_context(query: str, clarifications: dict[str, str] | None = None) -> str:
        _, out = tk.get_grounded_context(query, clarifications)
        return out

    @function_tool(name_override="get_patient_summary", description_override=TOOL_DESCRIPTIONS["get_patient_summary"])
    def get_patient_summary(patient_id: str) -> str:
        _, out = tk.get_patient_summary(patient_id)
        return out

    @function_tool(name_override="run_sparql", description_override=TOOL_DESCRIPTIONS["run_sparql"])
    def run_sparql(query: str) -> str:
        _, out = tk.run_sparql(query)
        return out

    @function_tool(
        name_override="validate_plan",
        description_override=TOOL_DESCRIPTIONS["validate_plan"],
        strict_mode=False,
    )
    def validate_plan(steps: list[dict[str, Any]]) -> str:
        _, out = tk.validate_plan(steps)
        return out

    @function_tool(name_override="propose_lab_order", description_override=TOOL_DESCRIPTIONS["propose_lab_order"])
    def propose_lab_order(patient_id: str, lab_test: str) -> str:
        _, out = tk.propose_lab_order(patient_id, lab_test)
        return out

    return [resolve_concepts, get_grounded_context, get_patient_summary, run_sparql, validate_plan, propose_lab_order]


class _VerboseHooks(RunHooks[Any]):
    async def on_tool_start(self, context: RunContextWrapper[Any], agent: Agent[Any], tool: Tool) -> None:
        raw = getattr(context, "tool_arguments", "")
        try:
            parsed = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            parsed = raw
        print(f"  [tool] {tool.name}({parsed})")


def build_openai_agent(
    rt: Runtime,
    principal: Principal,
    session: AgentSession,
    *,
    model: str | Model | None = None,
    name: str = "OpenAGISemanticsAssistant",
) -> Agent[Any]:
    """Create an OpenAI Agent configured with the semantics layer tools."""
    return OpenAIAgentFactory().create_agent(rt, principal, session, model=model, name=name)


@asynccontextmanager
async def _run_config_ctx(agent: Agent[Any]):
    """Bind a per-run AsyncOpenAI client to the active event loop and close it before loop exit."""
    # Tool inputs and outputs here are patient-level data. Traces are exported to the vendor by default whenever
    # an API key is set, so tracing is OFF unless explicitly enabled, and even then payloads are not included.
    tracing_disabled = (isinstance(agent.model, Model) or not os.getenv("OPENAI_API_KEY")
                        or os.getenv("OPENAGI_OPENAI_TRACING", "").strip() != "1")
    if isinstance(agent.model, Model):
        yield RunConfig(tracing_disabled=True, trace_include_sensitive_data=False)
        return
    client = AsyncOpenAI()
    try:
        provider = OpenAIProvider(openai_client=client)
        yield RunConfig(model_provider=provider, tracing_disabled=tracing_disabled,
                        trace_include_sensitive_data=False)
    finally:
        await client.close()


async def _run_turn(
    rt: Runtime,
    agent: Agent[Any],
    session: AgentSession,
    question: str,
    *,
    max_turns: int,
    verbose: bool,
    run_config: RunConfig,
    conv_session: SQLiteSession | None = None,
) -> AgentRun:
    calls_before = len(session.tool_calls)
    hooks = _VerboseHooks() if verbose else None
    try:
        result = await Runner.run(
            agent,
            question,
            max_turns=max_turns,
            hooks=hooks,
            run_config=run_config,
            session=conv_session,
        )
    except AgentsException as exc:
        run = finalize_run(rt, question, session, str(exc), is_error=True, provider="openai")
        run.tool_calls = session.tool_calls[calls_before:]
        return run

    usage = result.context_wrapper.usage
    answer = "" if result.final_output is None else str(result.final_output)
    run = finalize_run(
        rt,
        question,
        session,
        answer,
        turns=len(result.raw_responses),
        input_tokens=usage.input_tokens or None,
        output_tokens=usage.output_tokens or None,
        total_tokens=usage.total_tokens or None,
        provider="openai",
    )
    run.tool_calls = session.tool_calls[calls_before:]
    return run


class OpenAIAgentFactory(AgentProviderFactory):
    """Concrete factory for the OpenAI Agents SDK."""

    provider = "openai"
    aliases = ("openai",)
    sdk_name = "OpenAI Agents SDK"
    api_key_env = "OPENAI_API_KEY"
    model_env = "OPENAI_MODEL"

    def create_tools(self, rt: Runtime, principal: Principal, session: AgentSession) -> list[FunctionTool]:
        return build_openai_tools(rt, principal, session)

    def create_agent(
        self,
        rt: Runtime,
        principal: Principal,
        session: AgentSession,
        *,
        model: str | Model | None = None,
        max_turns: int = 8,
        verbose: bool = False,
        name: str = "OpenAGISemanticsAssistant",
    ) -> Agent[Any]:
        tools = self.create_tools(rt, principal, session)
        return Agent(
            name=name,
            instructions=SYSTEM_PROMPT,
            tools=tools,
            model=self.resolve_model(model),
        )

    async def run_agent(
        self,
        rt: Runtime,
        principal: Principal,
        question: str,
        *,
        model: str | Model | None = None,
        max_turns: int = 8,
        verbose: bool = False,
    ) -> AgentRun:
        """Single question -> final answer, with grounding verification."""
        session = AgentSession(principal)
        agent = self.create_agent(rt, principal, session, model=model, max_turns=max_turns, verbose=verbose)
        async with _run_config_ctx(agent) as run_config:
            return await _run_turn(rt, agent, session, question, max_turns=max_turns, verbose=verbose, run_config=run_config)

    async def run_conversation(
        self,
        rt: Runtime,
        principal: Principal,
        turns: list[str],
        *,
        model: str | Model | None = None,
        max_turns: int = 8,
        verbose: bool = False,
    ) -> list[AgentRun]:
        """Multi-turn conversation on one SQLiteSession (context is kept between turns)."""
        session = AgentSession(principal)
        agent = self.create_agent(rt, principal, session, model=model, max_turns=max_turns, verbose=verbose)
        conv_session = SQLiteSession(session_id=f"conv-{uuid.uuid4().hex}", db_path=":memory:")
        runs: list[AgentRun] = []
        try:
            async with _run_config_ctx(agent) as run_config:
                for user_text in turns:
                    runs.append(
                        await _run_turn(
                            rt,
                            agent,
                            session,
                            user_text,
                            max_turns=max_turns,
                            verbose=verbose,
                            run_config=run_config,
                            conv_session=conv_session,
                        )
                    )
        finally:
            conv_session.close()
        return runs


_DEFAULT_FACTORY = OpenAIAgentFactory()


async def run_agent(
    rt: Runtime,
    principal: Principal,
    question: str,
    *,
    model: str | Model | None = None,
    max_turns: int = 8,
    verbose: bool = False,
) -> AgentRun:
    return await _DEFAULT_FACTORY.run_agent(rt, principal, question, model=model, max_turns=max_turns, verbose=verbose)


async def run_conversation(
    rt: Runtime,
    principal: Principal,
    turns: list[str],
    *,
    model: str | Model | None = None,
    max_turns: int = 8,
    verbose: bool = False,
) -> list[AgentRun]:
    return await _DEFAULT_FACTORY.run_conversation(rt, principal, turns, model=model, max_turns=max_turns, verbose=verbose)
