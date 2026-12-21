"""Agent SDK over the semantics layer: grounded answer for a clinician (live API; --provider claude|openai)."""
import asyncio

from openagi_lab.display import banner, parse_agent_example, print_run
from openagi_lab.runtime import Runtime

provider, run_agent, _, model = parse_agent_example()
rt = Runtime.build()
banner(f"AGENT ({provider}): clinician, grounded answer")
run = asyncio.run(run_agent(rt, rt.policy.principal("dr_rao"),
                            "What is the HbA1c goal for adults with T2DM, and what is the first-line drug?",
                            model=model, verbose=True))
print_run(run)
print("\nEvidence ids the agent was given:", sorted(run.session.evidence_ids))
