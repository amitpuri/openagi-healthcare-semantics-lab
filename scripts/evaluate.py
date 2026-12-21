"""Offline scorecard for the golden query suite. Exit code 1 if any case fails (CI-friendly)."""
import sys
from collections import Counter

from openagi_lab.evaluation import load_cases, run_suite
from openagi_lab.runtime import Runtime

rt = Runtime.build()
cases = load_cases()
results = run_suite(rt, cases)
print(f"{'id':5} {'result':6} note")
for c, r in zip(cases, results, strict=True):
    print(f"{r.id:5} {'PASS' if r.passed else 'FAIL':6} {c.get('note','')}")
    for p in r.problems:
        print(f"        - {p}")

states = Counter()
for c in cases:
    pr = rt.policy.principal(c.get("user", "dr_rao"))
    states.update(d.state.value for d in rt.pipeline.run(c["query"], pr, c.get("clarifications")).decisions)
print(f"\n{sum(r.passed for r in results)}/{len(results)} cases passed | confidence states: {dict(states)}")
print("Action log chain verifies:", rt.audit.verify()[0])
sys.exit(0 if all(r.passed for r in results) else 1)
