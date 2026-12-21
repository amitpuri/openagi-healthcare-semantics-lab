"""The closed loop: unmapped phrase -> backlog -> DRAFT change set -> human release -> new version -> resolved."""
from openagi_lab.display import banner, sub
from openagi_lab.meaning.authoring import ChangeSet
from openagi_lab.runtime import Runtime

rt = Runtime.build()
dr = rt.policy.principal("dr_rao")
q = "What should I monitor for sugar sickness?"
banner("CONTINUOUS FEEDBACK")
sub("1) Production query fails to resolve")
r = rt.pipeline.run(q, dr)
print("  resolved:", r.resolved_curies, "| unmapped:", r.resolution.unmapped)

sub("2) It lands in the backlog as a DRAFT with a machine suggestion (a hint, not a decision)")
for i in rt.backlog.items("unmapped_phrase"):
    print(" ", i)

print("  auto-drafted change set (confident suggestions only):", rt.backlog.draft_change_set())

sub("3) A steward reviews, picks the right concept, and releases (approval is recorded)")
cs = ChangeSet("Add colloquial diabetes synonym", rationale=f"backlog {rt.backlog.items('unmapped_phrase')[0].id}")
cs.add_alt_label("hc:Diabetes", "sugar sickness")
report = rt.authoring.release(rt.ontology, cs, approved_by="steward.jane")
print(f"  ok={report.ok} v{rt.ontology.version} -> v{report.ontology.version} | warnings={report.warnings}")

sub("4) Runtime adopts the pinned release; the same query now resolves")
rt.upgrade_ontology(report.ontology)
rt.backlog.mark_resolved(["sugar sickness"])
r = rt.pipeline.run(q, dr)
print("  resolved:", r.resolved_curies, "| ontology version on every fact:", r.package.ontology_version)
print("  top evidence:", [s.chunk.id for s in r.retrieved])
