"""Confidence policy in a live conversation: the agent must ASK about 'MS', then proceed (multi-turn; --provider claude|openai)."""
import asyncio

from openagi_lab.display import banner, parse_agent_example, print_run
from openagi_lab.runtime import Runtime

provider, _, run_conversation, model = parse_agent_example()
rt = Runtime.build()
banner(f"AGENT ({provider}): ambiguity -> clarification -> grounded answer")
turns = ["What is the usual first-line management for MS?",
         "I meant multiple sclerosis."]
for run in asyncio.run(run_conversation(rt, rt.policy.principal("dr_rao"), turns, model=model, verbose=True)):
    print_run(run)
print("\nBacklog (ambiguous terms are queued for curators):",
      [(i.kind, i.text, i.count) for i in rt.backlog.items("ambiguous_term")])
