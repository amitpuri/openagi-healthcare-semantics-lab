"""Shared agent runner types, system prompt, grounding verification, and Abstract Factory interface."""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from ..policy.service import Principal
from .grounding import GroundingReport
from .models import ModelChoice, resolve_model_choice
from .tools import AgentSession

if TYPE_CHECKING:
    from ..runtime import Runtime

SYSTEM_PROMPT = """You are a clinical-knowledge assistant running on the Open AGI Stack Semantics layer.
All data is SYNTHETIC test data. Nothing you say is medical advice.

Rules:
1. For any clinical or knowledge question, call get_grounded_context FIRST and answer only from what it returns.
2. If the context contains <clarifications_needed>, ask the user that exact question and STOP. Never guess an
   ambiguous term. When the user answers, call get_grounded_context again with the `clarifications` argument.
3. If the context contains <assumptions>, state them briefly in your answer.
4. Cite evidence after each claim using the ids from the tools, e.g. [C-001], [G2], [F1], [F-P0001]. Use only ids
   that tools returned. If the evidence is insufficient, say so plainly instead of filling gaps from memory.
5. For patient-level questions use get_patient_summary. For cohort questions prefer the F-numbered counts from
   get_grounded_context, or run_sparql. If a tool says access is denied, tell the user it was denied and why;
   do not try to work around the policy by another route.
6. Before any action (such as propose_lab_order) you may call validate_plan. Report order ids exactly as returned.
7. Keep answers short and structured."""


@dataclass
class AgentRun:
    question: str
    answer: str
    tool_calls: list[tuple[str, dict]]
    grounding: GroundingReport
    session: AgentSession
    turns: int = 0
    cost_usd: float | None = None
    is_error: bool = False
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    provider: str | None = None

    def called(self, tool_name: str) -> bool:
        return any(n.endswith(tool_name) for n, _ in self.tool_calls)


def finalize_run(
    rt: Runtime,
    question: str,
    session: AgentSession,
    answer: str,
    *,
    turns: int = 0,
    cost_usd: float | None = None,
    is_error: bool = False,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    total_tokens: int | None = None,
    provider: str | None = None,
) -> AgentRun:
    """Verify that citations resolve to tool evidence (not that the answer is true) and return an AgentRun."""
    clean = answer.strip()
    report = rt.grounding.check_evidence(
        clean, session.evidence_ids, expects_citations=bool(session.evidence_ids),
        evidence_text=session.evidence_text,
        allow_clarification=bool(session.clarifications_asked))   # only a tool-requested clarification may skip citations
    if not report.ok:
        for v in report.violations:
            rt.backlog.add("grounding_failure", v, {"question": question})
    return AgentRun(
        question,
        clean,
        list(session.tool_calls),
        report,
        session,
        turns=turns,
        cost_usd=cost_usd,
        is_error=is_error,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        provider=provider,
    )


class AgentProviderFactory(ABC):
    """Abstract Factory producing provider-specific tools, agents, and runners over the semantics layer."""

    provider: ClassVar[str]
    aliases: ClassVar[tuple[str, ...]]
    sdk_name: ClassVar[str]
    api_key_env: ClassVar[str]
    model_env: ClassVar[str]

    def has_credentials(self) -> bool:
        return bool(os.getenv(self.api_key_env))

    def resolve_model_choice(self, model: Any = None) -> ModelChoice:
        """Which model this provider will use, and why (argument, env var or table default)."""
        return resolve_model_choice(self.provider, model)

    def default_model(self) -> str | None:
        return self.resolve_model_choice().model_id

    def resolve_model(self, model: Any = None) -> Any:
        return model if model is not None else self.default_model()

    @abstractmethod
    def create_tools(self, rt: Runtime, principal: Principal, session: AgentSession) -> Any:
        """Build the provider-specific toolset bound to a fixed Runtime, Principal, and AgentSession."""

    @abstractmethod
    def create_agent(
        self,
        rt: Runtime,
        principal: Principal,
        session: AgentSession,
        *,
        model: Any = None,
        max_turns: int = 8,
        verbose: bool = False,
    ) -> Any:
        """Build the provider-specific agent or options configuration."""

    @abstractmethod
    async def run_agent(
        self,
        rt: Runtime,
        principal: Principal,
        question: str,
        *,
        model: Any = None,
        max_turns: int = 8,
        verbose: bool = False,
    ) -> AgentRun:
        """Run a single-turn query and return an AgentRun with grounding checks."""

    @abstractmethod
    async def run_conversation(
        self,
        rt: Runtime,
        principal: Principal,
        turns: list[str],
        *,
        model: Any = None,
        max_turns: int = 8,
        verbose: bool = False,
    ) -> list[AgentRun]:
        """Run a multi-turn conversation keeping context across turns."""
