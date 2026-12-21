"""Google ADK factory and runner: one-shot and multi-turn (InMemoryRunner) agents over the semantics layer."""
from __future__ import annotations

import inspect
import os
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from google.adk.agents import LlmAgent
from google.adk.agents.invocation_context import LlmCallsLimitExceededError
from google.adk.agents.run_config import RunConfig
from google.adk.models.base_llm import BaseLlm
from google.adk.runners import InMemoryRunner
from google.adk.tools import FunctionTool
from google.genai import types

from ..policy.service import Principal
from .base import SYSTEM_PROMPT, AgentProviderFactory, AgentRun, finalize_run
from .tools import TOOL_DESCRIPTIONS, AgentSession, SemanticsToolkit

if TYPE_CHECKING:
    from ..runtime import Runtime


def _adk_result(is_error: bool, text: str) -> dict[str, str]:
    return {"error": text} if is_error else {"result": text}


def build_google_tools(rt: Runtime, principal: Principal, session: AgentSession) -> list[FunctionTool]:
    """Build Google ADK FunctionTools bound to a fixed Runtime, Principal, and AgentSession."""
    tk = SemanticsToolkit(rt, principal, session)

    def resolve_concepts(text: str) -> dict[str, str]:
        return _adk_result(*tk.resolve_concepts(text))

    def get_grounded_context(query: str, clarifications: dict[str, str] | None = None) -> dict[str, str]:
        return _adk_result(*tk.get_grounded_context(query, clarifications))

    def get_patient_summary(patient_id: str) -> dict[str, str]:
        return _adk_result(*tk.get_patient_summary(patient_id))

    def run_sparql(query: str) -> dict[str, str]:
        return _adk_result(*tk.run_sparql(query))

    def validate_plan(steps: list[dict[str, Any]]) -> dict[str, str]:
        return _adk_result(*tk.validate_plan(steps))

    def propose_lab_order(patient_id: str, lab_test: str) -> dict[str, str]:
        return _adk_result(*tk.propose_lab_order(patient_id, lab_test))

    funcs = (resolve_concepts, get_grounded_context, get_patient_summary, run_sparql, validate_plan, propose_lab_order)
    for fn in funcs:
        fn.__doc__ = TOOL_DESCRIPTIONS[fn.__name__]
    return [FunctionTool(fn) for fn in funcs]


def _verbose_before_tool(tool, args: dict[str, Any], tool_context) -> None:
    print(f"  [tool] {tool.name}({args})")
    return None


def build_google_agent(
    rt: Runtime,
    principal: Principal,
    session: AgentSession,
    *,
    model: str | BaseLlm | None = None,
    verbose: bool = False,
    name: str = "OpenAGISemanticsAssistant",
) -> LlmAgent:
    """Create a Google ADK LlmAgent configured with the semantics layer tools."""
    return GoogleAdkAgentFactory().create_agent(rt, principal, session, model=model, verbose=verbose, name=name)


async def _run_turn(
    rt: Runtime,
    runner: InMemoryRunner,
    session: AgentSession,
    user_id: str,
    adk_session_id: str,
    question: str,
    *,
    max_turns: int,
) -> AgentRun:
    calls_before = len(session.tool_calls)
    turns = 0
    input_tokens = 0
    output_tokens = 0
    total_tokens = 0
    texts: list[str] = []
    is_error = False
    error_text = ""

    msg = types.Content(role="user", parts=[types.Part(text=question)])
    try:
        async for event in runner.run_async(
            user_id=user_id,
            session_id=adk_session_id,
            new_message=msg,
            run_config=RunConfig(max_llm_calls=max_turns),
        ):
            if event.usage_metadata and not event.partial:
                turns += 1
                input_tokens += getattr(event.usage_metadata, "prompt_token_count", 0) or 0
                output_tokens += getattr(event.usage_metadata, "candidates_token_count", 0) or 0
                total_tokens += getattr(event.usage_metadata, "total_token_count", 0) or 0
            if event.error_message or event.error_code:
                is_error = True
                error_text = event.error_message or str(event.error_code)
            if event.is_final_response() and event.content and event.content.parts:
                text = "".join(p.text for p in event.content.parts if getattr(p, "text", None))
                if text:
                    texts.append(text)
    except LlmCallsLimitExceededError as exc:
        run = finalize_run(rt, question, session, str(exc), turns=turns, is_error=True, provider="google")
        run.tool_calls = session.tool_calls[calls_before:]
        return run

    answer = texts[-1] if texts else error_text
    run = finalize_run(
        rt,
        question,
        session,
        answer,
        turns=turns,
        is_error=is_error and not texts,
        input_tokens=input_tokens or None,
        output_tokens=output_tokens or None,
        total_tokens=total_tokens or None,
        provider="google",
    )
    run.tool_calls = session.tool_calls[calls_before:]
    return run


@asynccontextmanager
async def _runner_ctx(agent: LlmAgent):
    """Create an InMemoryRunner and close it if supported (compatible with ADK 1.x and 2.x)."""
    runner = InMemoryRunner(agent=agent, app_name="openagi_lab")
    try:
        yield runner
    finally:
        close_fn = getattr(runner, "close", None)
        if callable(close_fn):
            res = close_fn()
            if inspect.isawaitable(res):
                await res


class GoogleAdkAgentFactory(AgentProviderFactory):
    """Concrete factory for Google ADK (Agent Development Kit)."""

    provider = "google"
    aliases = ("google", "gemini", "adk", "google-adk")
    sdk_name = "Google ADK"
    api_key_env = "GEMINI_API_KEY"
    model_env = "GEMINI_MODEL"

    def has_credentials(self) -> bool:
        use_vertex = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").strip().upper() == "TRUE"
        return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or use_vertex)

    def create_tools(self, rt: Runtime, principal: Principal, session: AgentSession) -> list[FunctionTool]:
        return build_google_tools(rt, principal, session)

    def create_agent(
        self,
        rt: Runtime,
        principal: Principal,
        session: AgentSession,
        *,
        model: str | BaseLlm | None = None,
        max_turns: int = 8,
        verbose: bool = False,
        name: str = "OpenAGISemanticsAssistant",
    ) -> LlmAgent:
        tools = self.create_tools(rt, principal, session)
        resolved_model = self.resolve_model(model)
        kwargs: dict[str, Any] = {
            "name": name,
            "instruction": SYSTEM_PROMPT,
            "tools": tools,
        }
        if resolved_model is not None:
            kwargs["model"] = resolved_model
        if verbose:
            kwargs["before_tool_callback"] = _verbose_before_tool
        return LlmAgent(**kwargs)

    async def run_agent(
        self,
        rt: Runtime,
        principal: Principal,
        question: str,
        *,
        model: str | BaseLlm | None = None,
        max_turns: int = 8,
        verbose: bool = False,
    ) -> AgentRun:
        """Single question -> final answer, with grounding verification."""
        session = AgentSession(principal)
        agent = self.create_agent(rt, principal, session, model=model, max_turns=max_turns, verbose=verbose)
        async with _runner_ctx(agent) as runner:
            adk_session = await runner.session_service.create_session(
                app_name=runner.app_name,
                user_id=principal.user_id,
                session_id=f"run-{uuid.uuid4().hex}",
            )
            return await _run_turn(
                rt,
                runner,
                session,
                principal.user_id,
                adk_session.id,
                question,
                max_turns=max_turns,
            )

    async def run_conversation(
        self,
        rt: Runtime,
        principal: Principal,
        turns: list[str],
        *,
        model: str | BaseLlm | None = None,
        max_turns: int = 8,
        verbose: bool = False,
    ) -> list[AgentRun]:
        """Multi-turn conversation on one ADK InMemoryRunner session (context is kept between turns)."""
        session = AgentSession(principal)
        agent = self.create_agent(rt, principal, session, model=model, max_turns=max_turns, verbose=verbose)
        runs: list[AgentRun] = []
        async with _runner_ctx(agent) as runner:
            adk_session = await runner.session_service.create_session(
                app_name=runner.app_name,
                user_id=principal.user_id,
                session_id=f"conv-{uuid.uuid4().hex}",
            )
            for user_text in turns:
                runs.append(
                    await _run_turn(
                        rt,
                        runner,
                        session,
                        principal.user_id,
                        adk_session.id,
                        user_text,
                        max_turns=max_turns,
                    )
                )
        return runs


_DEFAULT_FACTORY = GoogleAdkAgentFactory()


async def run_agent(
    rt: Runtime,
    principal: Principal,
    question: str,
    *,
    model: str | BaseLlm | None = None,
    max_turns: int = 8,
    verbose: bool = False,
) -> AgentRun:
    return await _DEFAULT_FACTORY.run_agent(rt, principal, question, model=model, max_turns=max_turns, verbose=verbose)


async def run_conversation(
    rt: Runtime,
    principal: Principal,
    turns: list[str],
    *,
    model: str | BaseLlm | None = None,
    max_turns: int = 8,
    verbose: bool = False,
) -> list[AgentRun]:
    return await _DEFAULT_FACTORY.run_conversation(rt, principal, turns, model=model, max_turns=max_turns, verbose=verbose)
