"""AWS Strands Agents factory and runner over the semantics layer (using existing model/API key env vars)."""
from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from strands import Agent, tool
from strands.hooks import BeforeToolCallEvent, HookProvider, HookRegistry
from strands.models.model import Model
from strands.types.agent import Limits
from strands.types.exceptions import MaxTokensReachedException

from ..policy.service import Principal
from .base import SYSTEM_PROMPT, AgentProviderFactory, AgentRun, finalize_run
from .models import BACKEND_FAMILY, STRANDS_ENV, ModelChoice, resolve_model_choice
from .tools import TOOL_DESCRIPTIONS, AgentSession, SemanticsToolkit

if TYPE_CHECKING:
    from ..runtime import Runtime


def _strands_result(is_error: bool, text: str):
    if is_error:
        return {"status": "error", "content": [{"text": text}]}
    return text


def build_strands_tools(rt: Runtime, principal: Principal, session: AgentSession) -> list[Any]:
    """Build Strands @tool endpoints bound to a fixed Runtime, Principal, and AgentSession."""
    tk = SemanticsToolkit(rt, principal, session)

    @tool(name="resolve_concepts", description=TOOL_DESCRIPTIONS["resolve_concepts"])
    def resolve_concepts(text: str):
        return _strands_result(*tk.resolve_concepts(text))

    @tool(name="get_grounded_context", description=TOOL_DESCRIPTIONS["get_grounded_context"])
    def get_grounded_context(query: str, clarifications: dict[str, str] | None = None):
        return _strands_result(*tk.get_grounded_context(query, clarifications))

    @tool(name="get_patient_summary", description=TOOL_DESCRIPTIONS["get_patient_summary"])
    def get_patient_summary(patient_id: str):
        return _strands_result(*tk.get_patient_summary(patient_id))

    @tool(name="run_sparql", description=TOOL_DESCRIPTIONS["run_sparql"])
    def run_sparql(query: str):
        return _strands_result(*tk.run_sparql(query))

    @tool(name="validate_plan", description=TOOL_DESCRIPTIONS["validate_plan"])
    def validate_plan(steps: list[dict[str, Any]]):
        return _strands_result(*tk.validate_plan(steps))

    @tool(name="propose_lab_order", description=TOOL_DESCRIPTIONS["propose_lab_order"])
    def propose_lab_order(patient_id: str, lab_test: str):
        return _strands_result(*tk.propose_lab_order(patient_id, lab_test))

    return [resolve_concepts, get_grounded_context, get_patient_summary, run_sparql, validate_plan, propose_lab_order]


class _VerboseToolHook(HookProvider):
    def register_hooks(self, registry: HookRegistry, **kwargs: Any) -> None:
        registry.add_callback(BeforeToolCallEvent, self._on_tool)

    def _on_tool(self, event: BeforeToolCallEvent) -> None:
        tu = event.tool_use
        print(f"  [tool] {tu.get('name')}({tu.get('input', {})})")


def _is_model_obj(model: Any) -> bool:
    return model is not None and not isinstance(model, str)


def _resolve_strands_choice(model_override: str | None) -> ModelChoice:
    """Pick the backing vendor from STRANDS_MODEL_PROVIDER or the keys present, then resolve its model id.

    The id comes from the shared table in `models.py`: argument, then STRANDS_MODEL / AWS_MODEL, then the
    backend's own env var, then its default. Bedrock has no default: its model id must be given.
    """
    explicit = (os.getenv("STRANDS_MODEL_PROVIDER") or os.getenv("AWS_STRANDS_BACKEND") or "").strip().lower()
    backend = {"claude": "anthropic", "anthropic": "anthropic", "google": "gemini", "gemini": "gemini",
               "openai": "openai", "bedrock": "bedrock"}.get(explicit)
    if backend is None and model_override:
        low = model_override.lower()
        if low.startswith("claude") and os.getenv("ANTHROPIC_API_KEY"):
            backend = "anthropic"
        elif low.startswith("gemini") and (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
            backend = "gemini"
        elif os.getenv("OPENAI_API_KEY"):
            backend = "openai"
    if backend is None:
        if os.getenv("OPENAI_API_KEY"):
            backend = "openai"
        elif os.getenv("ANTHROPIC_API_KEY"):
            backend = "anthropic"
        elif os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
            backend = "gemini"
        else:
            backend = "bedrock"
    return resolve_model_choice(BACKEND_FAMILY.get(backend), model_override, extra_env=STRANDS_ENV,
                                provider="aws", backend=backend)


def _resolve_strands_backend(model_override: str | None) -> tuple[str, str | None]:
    choice = _resolve_strands_choice(model_override)
    return choice.backend, choice.model_id


def build_strands_model(model: str | Model | None = None) -> Model | str | None:
    """Instantiate a Strands Model wrapper backed by the existing configured API key and model env var."""
    if isinstance(model, Model):
        return model
    backend, model_id = _resolve_strands_backend(model if isinstance(model, str) else None)
    if backend == "openai":
        from strands.models.openai import OpenAIModel

        return OpenAIModel(model_id=model_id)
    if backend == "anthropic":
        from strands.models.anthropic import AnthropicModel

        return AnthropicModel(model_id=model_id, max_tokens=4096)
    if backend == "gemini":
        from strands.models.gemini import GeminiModel

        return GeminiModel(model_id=model_id)
    return model_id


def build_strands_agent(
    rt: Runtime,
    principal: Principal,
    session: AgentSession,
    *,
    model: str | Model | None = None,
    verbose: bool = False,
    name: str = "OpenAGISemanticsAssistant",
) -> Agent:
    """Create a Strands Agent configured with the semantics layer tools."""
    return AwsStrandsAgentFactory().create_agent(rt, principal, session, model=model, verbose=verbose, name=name)


async def _run_turn(
    rt: Runtime,
    agent: Agent,
    session: AgentSession,
    question: str,
    *,
    max_turns: int,
    prev_cycles: int = 0,
    prev_in: int = 0,
    prev_out: int = 0,
    prev_total: int = 0,
) -> tuple[AgentRun, tuple[int, int, int, int]]:
    calls_before = len(session.tool_calls)
    try:
        result = await agent.invoke_async(question, limits=Limits(turns=max_turns))
    except MaxTokensReachedException as exc:
        run = finalize_run(rt, question, session, str(exc), is_error=True, provider="aws")
        run.tool_calls = session.tool_calls[calls_before:]
        return run, (prev_cycles, prev_in, prev_out, prev_total)

    metrics = result.metrics
    usage = metrics.accumulated_usage
    cur_cycles = metrics.cycle_count
    cur_in = usage.get("inputTokens", 0) or 0
    cur_out = usage.get("outputTokens", 0) or 0
    cur_total = usage.get("totalTokens", 0) or (cur_in + cur_out)

    d_cycles = max(0, cur_cycles - prev_cycles)
    d_in = max(0, cur_in - prev_in)
    d_out = max(0, cur_out - prev_out)
    d_total = max(0, cur_total - prev_total)

    is_limit = result.stop_reason in ("limit_turns", "limit_total_tokens", "limit_output_tokens")
    answer = str(result).strip()
    if is_limit and not answer:
        answer = f"Stopped due to {result.stop_reason}"

    run = finalize_run(
        rt,
        question,
        session,
        answer,
        turns=d_cycles,
        is_error=is_limit,
        input_tokens=d_in or None,
        output_tokens=d_out or None,
        total_tokens=d_total or None,
        provider="aws",
    )
    run.tool_calls = session.tool_calls[calls_before:]
    return run, (cur_cycles, cur_in, cur_out, cur_total)


class AwsStrandsAgentFactory(AgentProviderFactory):
    """Concrete factory for AWS Strands Agents (using existing configured model/API key by default)."""

    provider = "aws"
    aliases = ("aws", "strands", "aws-strands")
    sdk_name = "AWS Strands Agents"
    api_key_env = "OPENAI_API_KEY"
    model_env = "OPENAI_MODEL"

    def has_credentials(self) -> bool:
        return bool(
            os.getenv("OPENAI_API_KEY")
            or os.getenv("ANTHROPIC_API_KEY")
            or os.getenv("GEMINI_API_KEY")
            or os.getenv("GOOGLE_API_KEY")
            or os.getenv("AWS_ACCESS_KEY_ID")
            or os.getenv("AWS_BEARER_TOKEN_BEDROCK")
        )

    def resolve_model_choice(self, model: Any = None) -> ModelChoice:
        return _resolve_strands_choice(model if isinstance(model, str) else None) if not _is_model_obj(model) \
            else resolve_model_choice(None, model, provider="aws")

    def create_tools(self, rt: Runtime, principal: Principal, session: AgentSession) -> list[Any]:
        return build_strands_tools(rt, principal, session)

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
    ) -> Agent:
        tools = self.create_tools(rt, principal, session)
        hooks = [_VerboseToolHook()] if verbose else None
        return Agent(
            name=name,
            model=build_strands_model(model),
            tools=tools,
            system_prompt=SYSTEM_PROMPT,
            callback_handler=None,
            hooks=hooks,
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
        run, _ = await _run_turn(rt, agent, session, question, max_turns=max_turns)
        return run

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
        """Multi-turn conversation on one Strands Agent instance (messages are kept between turns)."""
        session = AgentSession(principal)
        agent = self.create_agent(rt, principal, session, model=model, max_turns=max_turns, verbose=verbose)
        runs: list[AgentRun] = []
        prev = (0, 0, 0, 0)
        for user_text in turns:
            run, prev = await _run_turn(
                rt,
                agent,
                session,
                user_text,
                max_turns=max_turns,
                prev_cycles=prev[0],
                prev_in=prev[1],
                prev_out=prev[2],
                prev_total=prev[3],
            )
            runs.append(run)
        return runs


_DEFAULT_FACTORY = AwsStrandsAgentFactory()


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
