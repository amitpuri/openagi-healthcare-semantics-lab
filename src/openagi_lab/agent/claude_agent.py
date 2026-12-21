"""Claude Agent SDK factory and runner: one-shot (query) and multi-turn (ClaudeSDKClient) agents."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    ResultMessage,
    TextBlock,
    ToolUseBlock,
    query,
)

from ..policy.service import Principal
from .base import SYSTEM_PROMPT, AgentProviderFactory, AgentRun, finalize_run
from .tools import ALLOWED_TOOLS, SERVER_NAME, AgentSession, build_semantics_server

if TYPE_CHECKING:
    from ..runtime import Runtime

BUILTIN_TOOLS = ["Bash", "Read", "Write", "Edit", "MultiEdit", "Glob", "Grep", "WebSearch", "WebFetch",
                 "Task", "NotebookEdit", "TodoWrite"]


def _finish(rt: Runtime, question: str, session: AgentSession, texts: list[str], result: ResultMessage | None) -> AgentRun:
    answer = getattr(result, "result", None) or (texts[-1] if texts else "")
    return finalize_run(
        rt,
        question,
        session,
        answer,
        turns=getattr(result, "num_turns", 0) or 0,
        cost_usd=getattr(result, "total_cost_usd", None),
        is_error=bool(getattr(result, "is_error", False)),
        provider="anthropic",
    )


class ClaudeAgentFactory(AgentProviderFactory):
    """Concrete factory for Anthropic's Claude Agent SDK."""

    provider = "anthropic"
    aliases = ("anthropic", "claude")
    sdk_name = "Claude Agent SDK"
    api_key_env = "ANTHROPIC_API_KEY"
    model_env = "CLAUDE_MODEL"

    def create_tools(self, rt: Runtime, principal: Principal, session: AgentSession):
        return build_semantics_server(rt, principal, session)

    def create_agent(
        self,
        rt: Runtime,
        principal: Principal,
        session: AgentSession,
        *,
        model: Any = None,
        max_turns: int = 8,
        verbose: bool = False,
    ) -> ClaudeAgentOptions:
        server, _ = self.create_tools(rt, principal, session)
        return ClaudeAgentOptions(
            system_prompt=SYSTEM_PROMPT,
            mcp_servers={SERVER_NAME: server},
            allowed_tools=ALLOWED_TOOLS,        # pre-approve our tools (no permission prompts)
            tools=[],                           # no built-in Claude Code tools: only the semantics layer
            disallowed_tools=BUILTIN_TOOLS,     # belt and braces
            max_turns=max_turns,
            model=self.resolve_model(model),
        )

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
        """Single question -> final answer, with grounding verification."""
        session = AgentSession(principal)
        options = self.create_agent(rt, principal, session, model=model, max_turns=max_turns, verbose=verbose)
        texts: list[str] = []
        result: ResultMessage | None = None
        async for msg in query(prompt=question, options=options):
            if isinstance(msg, AssistantMessage):
                for block in msg.content:
                    if isinstance(block, TextBlock):
                        texts.append(block.text)
                    elif isinstance(block, ToolUseBlock) and verbose:
                        print(f"  [tool] {block.name.split('__')[-1]}({block.input})")
            elif isinstance(msg, ResultMessage):
                result = msg
        return _finish(rt, question, session, texts, result)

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
        """Multi-turn conversation on one ClaudeSDKClient session (context is kept between turns)."""
        session = AgentSession(principal)
        options = self.create_agent(rt, principal, session, model=model, max_turns=max_turns, verbose=verbose)
        runs: list[AgentRun] = []
        async with ClaudeSDKClient(options=options) as client:
            for user_text in turns:
                calls_before = len(session.tool_calls)
                await client.query(user_text)
                texts: list[str] = []
                result = None
                async for msg in client.receive_response():
                    if isinstance(msg, AssistantMessage):
                        for block in msg.content:
                            if isinstance(block, TextBlock):
                                texts.append(block.text)
                            elif isinstance(block, ToolUseBlock) and verbose:
                                print(f"  [tool] {block.name.split('__')[-1]}({block.input})")
                    elif isinstance(msg, ResultMessage):
                        result = msg
                run = _finish(rt, user_text, session, texts, result)
                run.tool_calls = session.tool_calls[calls_before:]
                runs.append(run)
        return runs


_DEFAULT_FACTORY = ClaudeAgentFactory()


async def run_agent(rt: Runtime, principal: Principal, question: str, *, model: str | None = None,
                    max_turns: int = 8, verbose: bool = False) -> AgentRun:
    return await _DEFAULT_FACTORY.run_agent(rt, principal, question, model=model, max_turns=max_turns, verbose=verbose)


async def run_conversation(rt: Runtime, principal: Principal, turns: list[str], *, model: str | None = None,
                           max_turns: int = 8, verbose: bool = False) -> list[AgentRun]:
    return await _DEFAULT_FACTORY.run_conversation(rt, principal, turns, model=model, max_turns=max_turns, verbose=verbose)
