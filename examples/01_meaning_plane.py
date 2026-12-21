"""Meaning Plane: author -> validate -> evaluate -> version -> pin."""
from collections import Counter

from openagi_lab.display import banner, sub
from openagi_lab.meaning.authoring import ChangeSet
from openagi_lab.runtime import Runtime

rt = Runtime.build()
o = rt.ontology
banner("MEANING PLANE: slow, governed")
print(f"Ontology v{o.version}, {len(o.concepts)} concepts, sha256={o.canonical_hash()[:16]}...")
print("By facet:", dict(Counter(c.facet for c in o.concepts.values())))
sub("Deliberately ambiguous labels (the pipeline must ask, never guess)")
for k, hits in o.label_index().items():
    if len({u for u, _ in hits}) > 1:
        print(f"  '{k}' ->", [f"{o.label(u)} [{o.get(u).facet}]" for u, _ in hits])
sub("Registry: current pinned release")
print(" ", rt.registry.current)

sub("1) A harmful change is blocked by the regression gate (Evaluation & Consistency Service)")
bad = ChangeSet("Make T2DM also mean Type 1").add_alt_label("hc:Type1Diabetes", "T2DM")
r = rt.authoring.release(o, bad, approved_by="steward.jane")
print(f"  ok={r.ok} regression_failures={r.regression_failures} warnings={r.warnings}")

sub("2) Machines cannot release: a named human approver is mandatory")
good = ChangeSet("Add colloquial synonym").add_alt_label("hc:Diabetes", "sugar sickness")
try:
    rt.authoring.release(o, good, approved_by="")
except PermissionError as e:
    print("  refused:", e)

sub("3) A good change is validated, evaluated, versioned and pinned")
r = rt.authoring.release(o, good, approved_by="steward.jane")
print(f"  ok={r.ok} new version={r.ontology.version} pinned={r.manifest}")
print("  history:", [m.version for m in rt.registry.history])
