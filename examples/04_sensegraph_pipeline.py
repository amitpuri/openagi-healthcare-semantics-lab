"""SenseGraph: the 6-stage query understanding pipeline, traced stage by stage."""

from openagi_lab.display import banner, sub
from openagi_lab.runtime import Runtime

rt = Runtime.build()
dr = rt.policy.principal("dr_rao")
banner("SENSEGRAPH: 6-stage pipeline")
queries = [
    "What is the HbA1c target for adults with type 2 diabetes?",   # auto, auto, graph expands to metformin
    "glycosylated haemoglobin goal",                               # fuzzy -> ASSUME (assumption stated)
    "high blod pressure medication",                               # typo, multiword fuzzy -> Hypertension
    "Tell me about MS treatment",                                  # ambiguous -> ASK
    "What should I monitor for sugar sickness?",                   # unmapped -> backlog
]
for q in queries:
    sub(q)
    print(rt.pipeline.run(q, dr).summary(rt.ontology))

sub("Clarification round-trip: the user answers the question, the pipeline narrows")
r = rt.pipeline.run("Tell me about MS treatment", dr, clarifications={"ms": "hc:MultipleSclerosis"})
print(r.summary(rt.ontology))

sub("The token-budgeted envelope an agent receives (stage 6)")
print(rt.pipeline.run("metformin and low eGFR", dr).package.to_prompt())
