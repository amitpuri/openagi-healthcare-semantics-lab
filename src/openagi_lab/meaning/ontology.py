"""Meaning Plane: the governed ontology (TBox) loaded from Turtle."""
from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from rdflib import Graph, URIRef
from rdflib.namespace import OWL, RDF, SKOS

from ..ns import HC, UNCLASSIFIED, curie, expand
from ..textutil import key as text_key

FACETS = ("Condition", "Medication", "LabTest", "Procedure")
CODE_SYSTEMS = ("icd10", "rxnorm", "loinc")


@dataclass(frozen=True)
class Concept:
    uri: URIRef
    pref_label: str
    alt_labels: tuple[str, ...]
    definition: str
    facet: str
    security_label: str
    codes: tuple[tuple[str, str], ...]  # (system, code)

    @property
    def curie(self) -> str:
        return curie(self.uri)


@dataclass(frozen=True)
class Edge:
    predicate: str
    target: URIRef


class Ontology:
    def __init__(self, graph: Graph):
        self.graph = graph
        self._load()

    @classmethod
    def from_file(cls, path: str | Path) -> "Ontology":
        g = Graph()
        g.parse(str(path), format="turtle")
        return cls(g)

    # ------------------------------------------------------------------ load
    def _load(self) -> None:
        g = self.graph
        self.iri = next(g.subjects(RDF.type, OWL.Ontology), None)
        self.version = str(g.value(self.iri, OWL.versionInfo) or "0.0.0")
        self.concepts: dict[URIRef, Concept] = {}
        for s in g.subjects(RDF.type, SKOS.Concept):
            facet = next((f for f in FACETS if (s, RDF.type, HC[f]) in g), "")
            codes = tuple((sys_, str(o)) for sys_ in CODE_SYSTEMS for o in g.objects(s, HC[sys_]))
            self.concepts[s] = Concept(
                uri=s,
                pref_label=str(g.value(s, SKOS.prefLabel) or curie(s)),
                alt_labels=tuple(sorted(str(o) for o in g.objects(s, SKOS.altLabel))),
                definition=str(g.value(s, SKOS.definition) or ""),
                facet=facet,
                security_label=str(g.value(s, HC.securityLabel) or UNCLASSIFIED),
                codes=codes,
            )
        edges: dict[URIRef, set[Edge]] = defaultdict(set)

        def add(a, pred, b):
            edges[a].add(Edge(pred, b))

        for s, o in g.subject_objects(SKOS.broader):
            add(s, "broader", o); add(o, "narrower", s)
        for s, o in g.subject_objects(SKOS.narrower):
            add(s, "narrower", o); add(o, "broader", s)
        for s, o in g.subject_objects(SKOS.related):
            add(s, "related", o); add(o, "related", s)
        for s, o in g.subject_objects(HC.treats):
            add(s, "treats", o); add(o, "treatedBy", s)
        for s, o in g.subject_objects(HC.monitoredBy):
            add(s, "monitoredBy", o); add(o, "monitors", s)
        self._edges = {k: sorted(v, key=lambda e: (e.predicate, str(e.target))) for k, v in edges.items()}
        self._label_index: dict[str, list[tuple[URIRef, str]]] | None = None
        self._code_index: dict[tuple[str, str], URIRef] | None = None

    # ---------------------------------------------------------------- lookup
    def get(self, ref) -> Concept:
        uri = expand(ref)
        if uri not in self.concepts:
            raise KeyError(f"Unknown concept: {ref}")
        return self.concepts[uri]

    def has(self, ref) -> bool:
        return expand(ref) in self.concepts

    def label(self, ref) -> str:
        return self.get(ref).pref_label

    def edges(self, uri: URIRef) -> list[Edge]:
        return self._edges.get(uri, [])

    def ancestors(self, uri: URIRef) -> set[URIRef]:
        out, stack = set(), [uri]
        while stack:
            for e in self.edges(stack.pop()):
                if e.predicate == "broader" and e.target not in out:
                    out.add(e.target); stack.append(e.target)
        return out

    def narrower_closure(self, uri: URIRef) -> set[URIRef]:
        out, stack = {uri}, [uri]
        while stack:
            for e in self.edges(stack.pop()):
                if e.predicate == "narrower" and e.target not in out:
                    out.add(e.target); stack.append(e.target)
        return out

    def labels(self):
        for c in self.concepts.values():
            yield c.pref_label, c.uri, "pref"
            for a in c.alt_labels:
                yield a, c.uri, "alt"

    def label_index(self) -> dict[str, list[tuple[URIRef, str]]]:
        if self._label_index is None:
            idx: dict[str, list[tuple[URIRef, str]]] = defaultdict(list)
            for text, uri, kind in self.labels():
                entry = (uri, kind)
                if entry not in idx[text_key(text)]:
                    idx[text_key(text)].append(entry)
            self._label_index = dict(idx)
        return self._label_index

    def find_by_label(self, text: str, facet: str | None = None) -> list[URIRef]:
        hits = [u for u, _ in self.label_index().get(text_key(text), [])]
        return [u for u in dict.fromkeys(hits) if facet is None or self.concepts[u].facet == facet]

    def lookup_code_match(self, system: str, code: str) -> tuple[URIRef | None, str | None]:
        """(concept, matched_code). matched_code differs from `code` when only the parent code (E11 for E11.9)
        is in the vocabulary, so callers can tell an exact mapping from a hierarchical one."""
        if self._code_index is None:
            self._code_index = {(s, c.upper()): con.uri for con in self.concepts.values() for s, c in con.codes}
        code = code.strip().upper()
        for candidate in (code, code.split(".")[0]):
            if (system, candidate) in self._code_index:
                return self._code_index[(system, candidate)], candidate
        return None, None

    def lookup_code(self, system: str, code: str) -> URIRef | None:
        """Concept for a code, falling back to its parent code. Use lookup_code_match to see which one matched."""
        return self.lookup_code_match(system, code)[0]

    def canonical_hash(self) -> str:
        lines = sorted(self.graph.serialize(format="nt").splitlines())
        return hashlib.sha256("\n".join(lines).encode()).hexdigest()
