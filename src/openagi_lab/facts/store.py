"""Facts Plane: ABox instance store (asserted + inferred) and quarantine."""
from __future__ import annotations

from dataclasses import dataclass, field

from rdflib import Graph, URIRef
from rdflib.namespace import RDF

from ..ns import DATA, HC, PREFIXES


@dataclass
class QuarantineItem:
    record_id: str
    stage: str            # mapping | shacl
    reasons: list[str]
    raw: dict = field(default_factory=dict)


class FactStore:
    def __init__(self) -> None:
        self.asserted = Graph()
        self.inferred = Graph()
        self.quarantine: list[QuarantineItem] = []
        for g in (self.asserted, self.inferred):
            for p, ns in PREFIXES.items():
                g.bind(p, ns)

    def union(self) -> Graph:
        g = Graph()
        for p, ns in PREFIXES.items():
            g.bind(p, ns)
        for t in self.asserted:
            g.add(t)
        for t in self.inferred:
            g.add(t)
        return g

    def patient_node(self, pid: str) -> URIRef | None:
        node = DATA[f"patient/{pid}"]
        return node if (node, RDF.type, HC.Patient) in self.asserted else None

    def patient_ids(self) -> list[str]:
        return sorted(str(self.asserted.value(p, HC.patientId)) for p in self.asserted.subjects(RDF.type, HC.Patient))

    def care_team(self, pid: str) -> set[str]:
        node = DATA[f"patient/{pid}"]
        return {str(o) for o in self.asserted.objects(node, HC.careTeamMember)}

    def count_patients_with(self, concept_uris, include_inferred: bool = True) -> int:
        g = self.union() if include_inferred else self.asserted
        patients = set()
        for c in concept_uris:
            patients.update(g.subjects(HC.hasCondition, c))
        return len(patients)
