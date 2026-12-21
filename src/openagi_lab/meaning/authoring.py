"""Meaning Plane: Authoring & Change Service + Evaluation & Consistency.

Flow: author a ChangeSet -> validate -> evaluate (regression) -> human approval -> version -> pin.
Machines may *draft* change sets; only an approver on the configured steward list can release one, never the
change set's own author, and every release decision is written to the audit log.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from rdflib import Graph, Literal
from rdflib.namespace import OWL, RDF, SKOS

from ..ns import HC, expand
from ..policy.service import UNCLASSIFIED, Decision, Principal
from .ontology import FACETS, Ontology
from .registry import Registry, ReleaseManifest


class ChangeError(ValueError):
    pass


@dataclass
class ChangeSet:
    title: str
    source: str = "steward"          # steward | feedback-backlog
    rationale: str = ""
    ops: list[dict] = field(default_factory=list)
    author: str = ""                 # who drafted it; the author may not also approve it

    def add_alt_label(self, concept: str, label: str) -> "ChangeSet":
        self.ops.append({"op": "add_alt_label", "concept": concept, "label": label})
        return self

    def add_concept(self, local: str, facet: str, pref_label: str, alt_labels=(), definition: str = "",
                    broader: str | None = None, security_label: str | None = None) -> "ChangeSet":
        """`security_label` has no default on purpose: a concept released without one is rejected by validation,
        because an unlabelled concept would otherwise be visible to every role."""
        self.ops.append({"op": "add_concept", "local": local, "facet": facet, "pref_label": pref_label,
                         "alt_labels": list(alt_labels), "definition": definition, "broader": broader,
                         "security_label": security_label})
        return self


@dataclass
class ChangeReport:
    ok: bool
    errors: list[str]
    warnings: list[str]
    regression_failures: list[str]
    ontology: Ontology | None = None
    manifest: ReleaseManifest | None = None
    approved_by: str = ""


def copy_graph(g: Graph) -> Graph:
    new = Graph()
    for p, n in g.namespaces():
        new.bind(p, n)
    for t in g:
        new.add(t)
    return new


def bump_minor(version: str) -> str:
    major, minor, _patch = (version.split(".") + ["0", "0"])[:3]
    return f"{major}.{int(minor) + 1}.0"


class AuthoringService:
    def __init__(self, registry: Registry, evaluator: Callable[[Ontology], list[str]] | None = None,
                 approvers: set[str] | frozenset[str] | None = None, audit=None,
                 known_labels: set[str] | None = None):
        self.registry = registry
        self.evaluator = evaluator  # returns ids of golden cases that FAIL on the candidate ontology
        self.approvers = frozenset(approvers or ())     # empty means nobody may release (fail closed)
        self.audit = audit
        self.known_labels = frozenset(known_labels) if known_labels else None

    def _apply(self, base: Ontology, cs: ChangeSet) -> Graph:
        g = copy_graph(base.graph)
        for op in cs.ops:
            if op["op"] == "add_alt_label":
                c = expand(op["concept"])
                if (c, RDF.type, SKOS.Concept) not in g:
                    raise ChangeError(f"add_alt_label: unknown concept {op['concept']}")
                g.add((c, SKOS.altLabel, Literal(op["label"], lang="en")))
            elif op["op"] == "add_concept":
                if op["facet"] not in FACETS:
                    raise ChangeError(f"add_concept: facet must be one of {FACETS}")
                c = HC[op["local"]]
                if (c, RDF.type, SKOS.Concept) in g:
                    raise ChangeError(f"add_concept: {op['local']} already exists")
                g.add((c, RDF.type, SKOS.Concept)); g.add((c, RDF.type, HC[op["facet"]]))
                g.add((c, SKOS.prefLabel, Literal(op["pref_label"], lang="en")))
                for a in op["alt_labels"]:
                    g.add((c, SKOS.altLabel, Literal(a, lang="en")))
                if op["definition"]:
                    g.add((c, SKOS.definition, Literal(op["definition"], lang="en")))
                if op.get("security_label"):
                    g.add((c, HC.securityLabel, Literal(op["security_label"])))
                if op["broader"]:
                    g.add((c, SKOS.broader, expand(op["broader"])))
            else:
                raise ChangeError(f"unknown op {op['op']}")
        return g

    def validate(self, base: Ontology, candidate: Ontology) -> tuple[list[str], list[str]]:
        errors, warnings = [], []
        for c in candidate.concepts.values():
            if not c.facet:
                errors.append(f"{c.curie}: missing facet class")
            if c.security_label == UNCLASSIFIED:
                errors.append(f"{c.curie}: missing security label (every concept must declare one)")
            elif self.known_labels is not None and c.security_label not in self.known_labels:
                errors.append(f"{c.curie}: unknown security label '{c.security_label}'")
            if not c.definition:
                warnings.append(f"{c.curie}: no definition")
        for e_list in candidate._edges.values():
            for e in e_list:
                if e.target not in candidate.concepts:
                    errors.append(f"dangling edge to {e.target}")
        base_senses = {k: {u for u, _ in v} for k, v in base.label_index().items()}
        for k, v in candidate.label_index().items():
            senses, before = {u for u, _ in v}, base_senses.get(k, set())
            if len(senses) > 1 and len(before) < 2:
                warnings.append(f"new ambiguous label '{k}' -> {sorted(str(u) for u in senses)}")
            elif len(senses) > len(before) >= 2:
                added = sorted(str(u) for u in senses - before)
                warnings.append(f"ambiguous label '{k}' gained a sense -> {added}")
        return errors, warnings

    def _authorise(self, cs: ChangeSet, approved_by: str) -> None:
        if not approved_by or not approved_by.strip():
            raise PermissionError("Humans own the vocabulary: a named approver is required to release.")
        if approved_by not in self.approvers:
            raise PermissionError(f"'{approved_by}' is not an authorised ontology steward.")
        if cs.author and cs.author == approved_by:
            raise PermissionError("The author of a change set may not approve it.")

    def _log(self, approved_by: str, cs: ChangeSet, allowed: bool, reason: str, detail: dict | None = None) -> None:
        if self.audit is not None:
            self.audit.record(Principal(approved_by or "(none)", "ontology_steward", "governance"),
                              "release_ontology", cs.title, Decision(allowed, reason, "authoring.release"), detail)

    def release(self, base: Ontology, cs: ChangeSet, approved_by: str) -> ChangeReport:
        try:
            self._authorise(cs, approved_by)
        except PermissionError as exc:
            self._log(approved_by, cs, False, str(exc))
            raise
        g = self._apply(base, cs)
        candidate = Ontology(g)
        errors, warnings = self.validate(base, candidate)
        failures = self.evaluator(candidate) if self.evaluator else []
        if errors or failures:
            self._log(approved_by, cs, False, "validation or regression failed", {"errors": errors, "failures": failures})
            return ChangeReport(False, errors, warnings, failures, approved_by=approved_by)
        g.set((candidate.iri, OWL.versionInfo, Literal(bump_minor(base.version))))
        released = Ontology(g)
        manifest = self.registry.pin(released)
        self._log(approved_by, cs, True, "released", {"version": released.version, "sha256": manifest.sha256})
        return ChangeReport(True, errors, warnings, failures, released, manifest, approved_by)
