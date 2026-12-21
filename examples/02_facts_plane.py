"""Facts Plane: map & ingest -> SHACL gates -> quarantine -> audit stamps -> materialize."""
from openagi_lab.display import banner, sub
from openagi_lab.ns import DATA, HC
from openagi_lab.runtime import Runtime

rt = Runtime.build()
banner("FACTS PLANE: fast, validated")
rep = rt.ingest_report
print(f"Run {rep.run_id}: accepted={rep.accepted}")
sub("Quarantine (never silently repaired)")
for q in rep.quarantined:
    print(f"  {q.record_id:6} failed at [{q.stage}]")
    for r in q.reasons:
        print(f"           - {r}")

sub("Audit stamps on an accepted patient (P0001)")
for p, o in sorted(rt.facts.asserted.predicate_objects(DATA['patient/P0001']), key=lambda t: str(t[0])):
    if any(k in str(p) for k in ("generatedAtTime", "wasGeneratedBy", "ontologyVersion", "sourceSystem")):
        print(f"  {str(p).split('#')[-1].split('/')[-1]:18} {o}")

sub("Asserted vs inferred (Materializer)")
n = DATA["patient/P0001"]
print("  asserted conditions:", [rt.ontology.label(c) for c in rt.facts.asserted.objects(n, HC.hasCondition)])
print("  inferred conditions:", [rt.ontology.label(c) for c in rt.facts.inferred.objects(n, HC.hasCondition)])

sub("SPARQL over the validated store (physician)")
out = rt.sparql.query(rt.policy.principal("dr_rao"),
    "SELECT ?label (COUNT(DISTINCT ?p) AS ?n) WHERE { ?p hc:hasCondition ?c . ?c skos:prefLabel ?label } GROUP BY ?label ORDER BY DESC(?n)")
for row in out["rows"]:
    print(f"  {row[1]:>2}  {row[0]}")
print("\nBacklog items created by quarantine:", [(i.id, i.kind, i.text) for i in rt.backlog.items()][:4], "...")
