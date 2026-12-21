"""SenseGraph orchestrator: runs the six stages and records a full trace."""
from __future__ import annotations

from dataclasses import dataclass, field

from rdflib import URIRef

from ..facts.store import FactStore
from ..feedback.backlog import FeedbackBacklog
from ..meaning.ontology import Ontology
from ..ns import curie
from ..policy.audit import ActionLog
from ..policy.service import PolicyService, Principal
from ..textutil import HashingEmbedder
from .confidence import ConceptDecision, ConfidencePolicy, State, apply_clarifications
from .expansion import BoundedExpander, Expansion
from .normalize import NormalizedQuery, normalize
from .packaging import ContextPackage, ContextPackager
from .resolver import ConceptResolver, ResolutionResult
from .retrieval import KnowledgeBase, ScopedRetriever, ScoredChunk


class AccessDenied(PermissionError):
    pass


@dataclass
class PipelineResult:
    query: str
    nq: NormalizedQuery
    resolution: ResolutionResult
    decisions: list[ConceptDecision]
    expansions: list[Expansion]
    retrieved: list[ScoredChunk]
    package: ContextPackage
    seeds: list[URIRef] = field(default_factory=list)

    def decision_for(self, text: str) -> ConceptDecision | None:
        return next((d for d in self.decisions if d.mention.text.lower() == text.lower()), None)

    @property
    def resolved_curies(self) -> list[str]:
        return [curie(u) for u in self.seeds]

    def summary(self, onto: Ontology) -> str:
        L = [f"Query: {self.query!r}",
             f"[1] Normalize        -> {self.nq.text!r}",
             "[2] Concept Resolve  -> " + (", ".join(f"{m.text!r}:{len(m.candidates)} cand" for m in self.resolution.mentions) or "none")
             + (f" | unmapped={self.resolution.unmapped}" if self.resolution.unmapped else "")]
        for d in self.decisions:
            tgt = curie(d.chosen) if d.chosen else "-"
            L.append(f"[3] Confidence       -> {d.mention.text!r}: {d.state.value.upper():6} {tgt} ({d.score:.2f})")
        L.append("[4] Bounded Expand   -> " + (", ".join(f"{curie(x.uri)}({x.hops}h)" for x in self.expansions) or "none"))
        L.append("[5] Scoped Retrieval -> " + (", ".join(f"{s.chunk.id}:{s.score:.2f}" for s in self.retrieved) or "none"))
        p = self.package
        L.append(f"[6] Packaging        -> {p.used_tokens}/{p.budget_tokens} tokens, onto v{p.ontology_version}, dropped={p.dropped}")
        return "\n".join(L)


class SenseGraphPipeline:
    def __init__(self, ontology: Ontology, kb: KnowledgeBase, facts: FactStore, policy: PolicyService,
                 audit: ActionLog, embedder: HashingEmbedder | None = None,
                 backlog: FeedbackBacklog | None = None, token_budget: int = 1200):
        self.onto, self.facts, self.policy, self.audit, self.backlog = ontology, facts, policy, audit, backlog
        emb = embedder or HashingEmbedder()
        self.resolver = ConceptResolver(ontology, emb)
        self.confidence = ConfidencePolicy(ontology)
        self.expander = BoundedExpander(ontology)
        self.retriever = ScopedRetriever(kb, emb)
        self.packager = ContextPackager(ontology, token_budget)

    def run(self, query: str, principal: Principal, clarifications: dict[str, str] | None = None,
            top_k: int = 4, first_graph_id: int = 1, first_fact_id: int = 1) -> PipelineResult:
        gate = self.policy.authorize(principal, "read_knowledge")
        if not gate.allowed:
            self.audit.record(principal, "read_knowledge", query, gate)
            raise AccessDenied(gate.reason)

        nq = normalize(query)                                                      # 1
        resolution = self.resolver.resolve(nq)                                     # 2
        decisions = [self.confidence.decide(m) for m in resolution.mentions]       # 3
        decisions = apply_clarifications(decisions, clarifications, self.onto)

        withheld: list[str] = []
        seeds: list[URIRef] = []
        visible: list[ConceptDecision] = []
        for d in decisions:
            if d.state is State.ASK:
                d = self.confidence.redact_options(d, lambda u: self.policy.concept_allowed(principal, u))
                if d is None:
                    withheld.append("A term in the query refers only to concepts restricted for this role.")
                    continue
                visible.append(d)
                continue
            visible.append(d)
            if not self.policy.concept_allowed(principal, d.chosen):
                withheld.append(f"The concept for '{d.mention.text}' is restricted for role '{principal.role}'.")
                continue
            seeds.append(d.chosen)

        expansions = [x for x in self.expander.expand(seeds)                       # 4
                      if self.policy.concept_allowed(principal, x.uri)]
        scope = set(seeds) | {x.uri for x in expansions}
        retrieved, n_withheld = self.retriever.retrieve(                           # 5
            nq, scope, lambda lab: self.policy.label_allowed(principal, lab), top_k)
        if n_withheld:
            withheld.append(f"{n_withheld} knowledge chunk(s) withheld by semantic label policy.")

        cohort = self._cohort_lines(seeds, principal, withheld)
        package = self.packager.build(query, visible, expansions, retrieved, cohort, withheld, seeds,   # 6
                                      first_graph_id, first_fact_id)

        self._feedback(resolution, decisions, nq, query)
        self.audit.record(principal, "read_knowledge", query, gate, {
            "concepts": [curie(u) for u in seeds], "chunks": [s.chunk.id for s in retrieved],
            "ontology_version": self.onto.version, "withheld": len(withheld)})
        return PipelineResult(query, nq, resolution, visible, expansions, retrieved, package, seeds)

    # ----------------------------------------------------------------- helpers
    def _cohort_lines(self, seeds, principal, withheld) -> list[str]:
        conds = [s for s in seeds if self.onto.get(s).facet == "Condition"]
        if not conds:
            return []
        gate = self.policy.authorize(principal, "read_aggregate")
        if not gate.allowed:
            withheld.append("Aggregate patient counts are not permitted for this role.")
            return []
        lines = []
        for c in conds:
            n = self.facts.count_patients_with(self.onto.narrower_closure(c))
            shown = self.policy.suppress(n, principal)
            lines.append(f"Validated fact store: {shown} patient(s) have {self.onto.label(c)} (including narrower "
                         f"concepts). Source: Facts Plane, SHACL-validated, ontology v{self.onto.version}.")
        return lines

    def _feedback(self, resolution: ResolutionResult, decisions: list[ConceptDecision],
                  nq: NormalizedQuery, query: str) -> None:
        if not self.backlog:
            return
        if query.strip() and not nq.tokens:          # e.g. a script the tokenizer does not handle: never drop it silently
            self.backlog.add("unmapped_phrase", query.strip()[:200], {"reason": "no tokens recognised"})
            resolution.unmapped.append(query.strip()[:200])
        for phrase in resolution.unmapped:
            sug = self.resolver.nearest(phrase, 1)
            self.backlog.add("unmapped_phrase", phrase, suggestion=sug[0] if sug else None)
        for d in decisions:
            if d.state is State.ASK:
                self.backlog.add("ambiguous_term" if len(d.options) > 1 else "low_confidence", d.mention.text,
                                 {"options": [curie(c.uri) for c in d.options]})
