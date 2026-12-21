"""Stage 6 - Context Packaging: token-budgeted, provenance-carrying prompt envelope."""
from __future__ import annotations

import itertools
import math
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

from rdflib import Graph, Literal
from rdflib.namespace import PROV, RDF, XSD

from ..meaning.ontology import Ontology
from ..ns import DATA, HC, KB, PREFIXES, curie


def est_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


@dataclass
class Item:
    id: str
    kind: str         # concept | graph_fact | cohort | chunk
    text: str
    priority: float   # lower = more important; dropped last
    meta: dict = field(default_factory=dict)


@dataclass
class ContextPackage:
    query: str
    ontology_version: str
    generated_at: str
    budget_tokens: int
    concepts: list[str]
    assumptions: list[str]
    clarifications: list[str]
    withheld: list[str]
    items: list[Item]
    dropped: list[str]
    used_tokens: int = 0
    next_graph_id: int = 1      # first unused G number, so a session can keep ids unique across calls
    next_fact_id: int = 1       # first unused F number

    @property
    def evidence_ids(self) -> set[str]:
        return {i.id for i in self.items}

    def by_kind(self, kind: str) -> list[Item]:
        return [i for i in self.items if i.kind == kind]

    def to_prompt(self) -> str:
        L = [f'<grounded_context ontology_version="{self.ontology_version}" generated_at="{self.generated_at}" '
             f'budget_tokens="{self.budget_tokens}" used_tokens="{self.used_tokens}">']
        L.append("<resolved_concepts>"); L += [f"- {c}" for c in self.concepts] or ["(none)"]; L.append("</resolved_concepts>")
        if self.assumptions:
            L.append("<assumptions>"); L += [f"- {a}" for a in self.assumptions]; L.append("</assumptions>")
        if self.clarifications:
            L.append("<clarifications_needed>"); L += [f"- {q}" for q in self.clarifications]; L.append("</clarifications_needed>")
        if self.withheld:
            L.append("<withheld_by_policy>"); L += [f"- {w}" for w in self.withheld]; L.append("</withheld_by_policy>")
        facts = [i for i in self.items if i.kind in ("concept", "graph_fact", "cohort")]
        if facts:
            L.append("<graph_facts>"); L += [f"[{i.id}] {i.text}" for i in facts]; L.append("</graph_facts>")
        chunks = self.by_kind("chunk")
        if chunks:
            L.append("<evidence>")
            for i in chunks:
                m = i.meta
                L.append(f"[{i.id}] {m['title']} | {m['source']} | effective {m['effective_date']} | label {m['label']}")
                L.append(i.text)
            L.append("</evidence>")
        L.append("</grounded_context>")
        return "\n".join(L)

    def to_dict(self) -> dict:
        return {"query": self.query, "ontology_version": self.ontology_version, "generated_at": self.generated_at,
                "budget_tokens": self.budget_tokens, "used_tokens": self.used_tokens,
                "resolved_concepts": self.concepts, "assumptions": self.assumptions,
                "clarifications_needed": self.clarifications, "withheld_by_policy": self.withheld,
                "dropped": self.dropped,
                "evidence": [{"id": i.id, "kind": i.kind, "text": i.text, **i.meta} for i in self.items]}

    def prov_graph(self) -> Graph:
        g = Graph()
        for p, ns in PREFIXES.items():
            g.bind(p, ns)
        pkg, run = DATA[f"package/{uuid.uuid4().hex[:8]}"], DATA[f"run/sensegraph-{uuid.uuid4().hex[:8]}"]
        g.add((pkg, RDF.type, PROV.Entity))
        g.add((pkg, PROV.wasGeneratedBy, run))
        g.add((pkg, PROV.generatedAtTime, Literal(self.generated_at, datatype=XSD.dateTime)))
        g.add((pkg, HC.ontologyVersion, Literal(self.ontology_version)))
        g.add((run, RDF.type, PROV.Activity))
        for i in self.by_kind("chunk"):
            g.add((run, PROV.used, KB[i.id]))
        return g


class ContextPackager:
    def __init__(self, ontology: Ontology, token_budget: int = 1200):
        self.onto, self.budget = ontology, token_budget

    def build(self, query, decisions, expansions, retrieved, cohort_lines, withheld, seeds,
              first_graph_id: int = 1, first_fact_id: int = 1) -> ContextPackage:
        """Only decisions whose concept is in `seeds` (the policy-cleared set) may reach the envelope."""
        from .confidence import State
        o, permitted = self.onto, set(seeds)
        concepts, assumptions, clar = [], [], []
        items: list[Item] = []
        g_ids = itertools.count(first_graph_id)
        for d in decisions:
            if d.state is State.ASK:
                clar.append(d.question)
                continue
            if d.chosen not in permitted:        # withheld by policy: no label, definition or assumption text
                continue
            c = o.get(d.chosen)
            concepts.append(f'"{d.mention.text}" -> {c.curie} ({c.pref_label}) '
                            f'[{d.state.value}, {d.best_method()}, {d.score:.2f}]')
            if d.assumption:
                assumptions.append(d.assumption)
            items.append(Item(f"G{next(g_ids)}", "concept",
                              f"{c.pref_label} ({c.curie}) is a {c.facet} concept. {c.definition}", 0))
        for x in expansions:
            hops = " -> ".join(f"{p}: {o.label(n)}" for p, n in x.path)
            items.append(Item(f"G{next(g_ids)}", "graph_fact",
                              f"{o.label(x.uri)} ({curie(x.uri)}) is linked to {o.label(x.origin)} via {hops} "
                              f"({x.hops} hop{'s' if x.hops > 1 else ''}).", 3 + x.hops))
        for n, line in enumerate(cohort_lines, first_fact_id):
            items.append(Item(f"F{n}", "cohort", line, 1))
        for rank, s in enumerate(retrieved):
            c = s.chunk
            items.append(Item(c.id, "chunk", c.text, 1.5 + rank * 0.1,
                              {"title": c.title, "source": c.source, "effective_date": c.effective_date,
                               "label": c.label, "score": round(s.score, 3)}))

        pkg = ContextPackage(query, o.version, datetime.now(timezone.utc).isoformat(timespec="seconds"),
                             self.budget, concepts, assumptions, clar, withheld, items, [],
                             next_graph_id=next(g_ids), next_fact_id=first_fact_id + len(cohort_lines))
        # token budgeting: drop least important items until the envelope fits
        while est_tokens(pkg.to_prompt()) > self.budget and any(i.priority > 0 for i in pkg.items):
            victim = max((i for i in pkg.items if i.priority > 0), key=lambda i: i.priority)
            pkg.items.remove(victim)
            pkg.dropped.append(victim.id)
        pkg.used_tokens = est_tokens(pkg.to_prompt())
        return pkg
