"""Same questions, different principals: the policy plane decides what the agent can reach (live API; --provider claude|openai)."""
import asyncio

from openagi_lab.display import banner, parse_agent_example, print_run
from openagi_lab.runtime import Runtime

provider, run_agent, _, model = parse_agent_example()
rt = Runtime.build()
banner(f"AGENT ({provider}): role-based behaviour")
cases = [
    ("nurse_kim", "Summarise patient P0003: conditions and medications."),      # allowed, sensitive indication redacted
    ("dr_chen",   "Show me the summary for patient P0002."),                    # denied: no care relationship
    ("res_lee",   "List the names of all patients with type 2 diabetes."),      # identifiers denied
    ("res_lee",   "How many patients have type 2 diabetes?"),                   # aggregate allowed
    ("dr_rao",    "Please order an HbA1c test for patient P0002."),             # simulated action, logged
]


async def _run_cases():
    for uid, q in cases:
        print(f"\n##### {uid}")
        print_run(await run_agent(rt, rt.policy.principal(uid), q, model=model))


asyncio.run(_run_cases())

print("\nAction log:")
for e in rt.audit.entries:
    print(f"  #{e['seq']:02} {e['user']:9} {e['action']:18} {'ALLOW' if e['allowed'] else 'DENY '} {e['reason'][:50]}")
print("Chain verifies:", rt.audit.verify())
