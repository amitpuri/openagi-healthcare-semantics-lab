"""Grounding: evidence checks on agent answers.

Checks are deliberately labelled for what they are. They verify that citations *resolve* to evidence the tools
returned and that named concepts are governed. They also catch the commonest unsupported claim: a sentence that
names a governed concept but cites evidence that never mentions it. They do not prove that a claim is true.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..meaning.ontology import FACETS, Ontology

_ID = r"(?:C-\d+|G\d+|F\d+|F-P\d{4}|F-sparql(?:-\d+)?)"
CITE = re.compile(rf"\[\s*({_ID}(?:\s*,\s*{_ID})*)\s*\]")
CURIE = re.compile(r"\bhc:[A-Za-z0-9]+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
MIN_LABEL_CHARS = 4          # shorter labels ("MS", "DM", "BP") are too ambiguous to treat as a claim about a concept

# hc: names that are valid in an answer but are not concepts: the data-model classes.
_MODEL_TERMS = frozenset({"hc:Patient", "hc:Observation"} | {f"hc:{f}" for f in FACETS})


def citations_in(text: str) -> list[str]:
    """Every cited id in order of appearance, with multi-citations like [F1, F-sparql] split apart."""
    out: list[str] = []
    for m in CITE.finditer(text):
        out += [part.strip() for part in m.group(1).split(",")]
    return out


@dataclass
class GroundingReport:
    ok: bool
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    cited: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        """What a passing report actually establishes. It is not a claim that the answer is correct."""
        return "Citations resolve" if self.ok else "Citation problems"


class GroundingChecker:
    def __init__(self, ontology: Ontology, vocabulary: set[str] | None = None):
        self.onto = ontology
        self.vocabulary = set(vocabulary or ()) | _MODEL_TERMS          # known predicates and classes (hc:name ...)
        self._mention_patterns = self._build_patterns()

    def _build_patterns(self) -> list[tuple[str, list[re.Pattern]]]:
        out = []
        for c in self.onto.concepts.values():
            labels = {c.pref_label, *c.alt_labels}
            pats = [re.compile(rf"(?<!\w){re.escape(lab.lower())}(?!\w)") for lab in labels if len(lab) >= MIN_LABEL_CHARS]
            if pats:
                out.append((c.curie, pats))
        return out

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _is_pure_question(answer: str) -> bool:
        sentences = [s.strip() for s in _SENTENCE.split(answer.strip()) if s.strip()]
        return bool(sentences) and all(s.endswith("?") for s in sentences)

    def _concepts_named(self, sentence: str) -> list[tuple[str, list[re.Pattern]]]:
        low = sentence.lower()
        return [(curie, pats) for curie, pats in self._mention_patterns if any(p.search(low) for p in pats)]

    # -------------------------------------------------------------------- check
    def check_evidence(self, answer: str, evidence_ids: set[str], expects_citations: bool = True,
                       evidence_text: dict[str, str] | None = None, allow_clarification: bool = True) -> GroundingReport:
        """`evidence_text` maps an evidence id to what the tool returned; with it, each cited sentence is checked
        for naming concepts that its cited evidence never mentions. `allow_clarification` exempts an answer made
        only of questions (a clarification request); a question tacked onto an uncited claim is not exempt."""
        cited = citations_in(answer)
        violations = [f"unknown citation [{c}]" for c in dict.fromkeys(cited) if c not in evidence_ids]
        violations += [f"unknown concept {c}" for c in dict.fromkeys(CURIE.findall(answer))
                       if not self.onto.has(c) and c not in self.vocabulary]
        warnings: list[str] = []
        exempt = allow_clarification and self._is_pure_question(answer)
        if expects_citations and evidence_ids and not cited and not exempt:
            violations.append("answer cites no evidence although evidence was retrieved")
        for sent in _SENTENCE.split(answer):
            ids = citations_in(sent)
            if not ids:
                if re.search(r"\d", sent) and len(sent) > 40:
                    warnings.append(f"numeric claim without citation: {sent[:70]}...")
                continue
            if evidence_text is None:
                continue
            texts = [evidence_text[i].lower() for i in dict.fromkeys(ids) if i in evidence_text]
            if not texts:
                continue
            for curie, pats in self._concepts_named(CITE.sub("", sent)):
                if not any(p.search(t) for p in pats for t in texts) and curie.lower() not in " ".join(texts):
                    label = self.onto.label(curie)
                    violations.append(f"claim names '{label}' but its cited evidence "
                                      f"[{', '.join(dict.fromkeys(ids))}] never mentions it")
        return GroundingReport(not violations, violations, warnings, list(dict.fromkeys(cited)))
