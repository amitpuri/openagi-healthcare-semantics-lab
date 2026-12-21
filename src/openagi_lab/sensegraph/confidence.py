"""Stage 3 - Confidence Policy (tri-state guardrails)."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

from rdflib import URIRef

from ..meaning.ontology import Ontology
from ..ns import curie, expand
from .resolver import Candidate, Mention


class State(str, Enum):
    AUTO = "auto"        # high confidence: resolve silently
    ASSUME = "assume"    # medium: resolve, but state the assumption
    ASK = "ask"          # low or ambiguous: ask the user


@dataclass
class ConceptDecision:
    mention: Mention
    state: State
    chosen: URIRef | None
    options: list[Candidate] = field(default_factory=list)
    assumption: str | None = None
    question: str | None = None

    @property
    def score(self) -> float:
        return self.mention.best.score

    def best_method(self) -> str:
        if self.chosen is None:
            return "unresolved"
        return next((c.method for c in self.mention.candidates if c.uri == self.chosen), "user")


class ConfidencePolicy:
    def __init__(self, ontology: Ontology, high: float = 0.90, medium: float = 0.70, ambiguity_gap: float = 0.05):
        self.onto, self.high, self.medium, self.gap = ontology, high, medium, ambiguity_gap

    def decide(self, m: Mention) -> ConceptDecision:
        top = m.best
        contenders = [c for c in m.candidates if top.score - c.score <= self.gap]
        if len(contenders) > 1:
            return self._ask(m, contenders, "is ambiguous")
        if top.score >= self.high:
            return ConceptDecision(m, State.AUTO, top.uri)
        if top.score >= self.medium:
            note = (f"Interpreted '{m.text}' as {self.onto.label(top.uri)} ({curie(top.uri)}) "
                    f"via {top.method} match (confidence {top.score:.2f}).")
            return ConceptDecision(m, State.ASSUME, top.uri, [top], assumption=note)
        return self._ask(m, m.candidates[:3], "was matched with low confidence")

    def redact_options(self, d: ConceptDecision, allowed: Callable[[URIRef], bool]) -> ConceptDecision | None:
        """Drop clarification options the principal may not see. None means nothing visible is left."""
        if d.state is not State.ASK:
            return d
        keep = [c for c in d.options if allowed(c.uri)]
        if len(keep) == len(d.options):
            return d
        if not keep:
            return None
        return self._ask(d.mention, keep, "is ambiguous" if len(keep) > 1 else "was matched with low confidence")

    def _ask(self, m: Mention, options: list[Candidate], why: str) -> ConceptDecision:
        names = "; ".join(f"{i}) {self.onto.label(c.uri)} [{self.onto.get(c.uri).facet}] ({curie(c.uri)})"
                          for i, c in enumerate(options, 1))
        q = f"'{m.text}' {why}. Which did you mean? {names}"
        return ConceptDecision(m, State.ASK, None, options, question=q)


def apply_clarifications(decisions: list[ConceptDecision], clarifications: dict[str, str] | None,
                         ontology: Ontology) -> list[ConceptDecision]:
    """Resolve ASK decisions using the user's answers, e.g. {"ms": "hc:MultipleSclerosis"}."""
    if not clarifications:
        return decisions
    lookup = {k.strip().lower(): v for k, v in clarifications.items()}
    out = []
    for d in decisions:
        ref = lookup.get(d.mention.text.lower()) if d.state is State.ASK else None
        if ref and ontology.has(ref):
            uri = expand(ref)
            out.append(ConceptDecision(d.mention, State.AUTO, uri, d.options,
                                       assumption=f"User confirmed '{d.mention.text}' = {ontology.label(uri)}."))
        else:
            out.append(d)
    return out
