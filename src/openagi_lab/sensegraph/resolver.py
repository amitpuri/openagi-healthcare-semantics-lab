"""Stage 2 - Concept Resolution (concepts, not strings).

Pass 1: exact preferred label (1.00) and synonym (0.95), longest span first.
Pass 2: fuzzy string match on remaining content words   (score = 0.90 * ratio).
Pass 3: vector (char n-gram) match on what is left      (score = 0.90 * cosine, capped at 0.89).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher

from rdflib import URIRef

from ..meaning.ontology import Ontology
from ..textutil import HashingEmbedder, cosine
from .normalize import NormalizedQuery

FUZZY_MIN_RATIO = 0.84
VECTOR_MIN_COSINE = 0.60
MIN_SPAN_CHARS = 5


@dataclass
class Candidate:
    uri: URIRef
    score: float
    method: str           # exact | synonym | fuzzy | vector
    matched_label: str


@dataclass
class Mention:
    text: str
    start: int
    end: int
    candidates: list[Candidate]

    @property
    def best(self) -> Candidate:
        return self.candidates[0]


@dataclass
class ResolutionResult:
    mentions: list[Mention] = field(default_factory=list)
    unmapped: list[str] = field(default_factory=list)


class ConceptResolver:
    def __init__(self, ontology: Ontology, embedder: HashingEmbedder | None = None, max_ngram: int = 4):
        self.onto, self.embedder, self.max_ngram = ontology, embedder or HashingEmbedder(), max_ngram
        self._keys = list(ontology.label_index().items())  # [(key, [(uri, kind)])]
        self._vecs = [(k, uri, kind, self.embedder.embed(k)) for k, hits in self._keys for uri, kind in hits]

    # ---------------------------------------------------------------- helpers
    def _spans(self, nq: NormalizedQuery, covered: list[bool], content_only: bool):
        n = len(nq.lemmas)
        for size in range(min(self.max_ngram, n), 0, -1):
            for i in range(n - size + 1):
                idx = range(i, i + size)
                if any(covered[j] for j in idx):
                    continue
                if content_only and (any(nq.is_function_word(j) or nq.tokens[j].isdigit() for j in idx)
                                     or not nq.is_content(i + size - 1)
                                     or not (nq.is_content(i) or nq.is_qualifier(i))):
                    continue
                if size == 1 and nq.is_function_word(i):
                    continue
                yield i, i + size, " ".join(nq.lemmas[i:i + size])

    @staticmethod
    def _dedupe(cands: list[Candidate]) -> list[Candidate]:
        best: dict[URIRef, Candidate] = {}
        for c in cands:
            if c.uri not in best or c.score > best[c.uri].score:
                best[c.uri] = c
        return sorted(best.values(), key=lambda c: (-c.score, str(c.uri)))

    # ---------------------------------------------------------------- resolve
    def resolve(self, nq: NormalizedQuery) -> ResolutionResult:
        n = len(nq.lemmas)
        covered = [False] * n
        mentions: list[Mention] = []
        lex = self.onto.label_index()

        def take(i, j, key_text, cands):
            mentions.append(Mention(" ".join(nq.tokens[i:j]), i, j, self._dedupe(cands)))
            for k in range(i, j):
                covered[k] = True

        # pass 1: exact / synonym
        for i, j, k in list(self._spans(nq, covered, content_only=False)):
            if any(covered[x] for x in range(i, j)):
                continue
            if k in lex:
                take(i, j, k, [Candidate(u, 1.0 if kind == "pref" else 0.95,
                                         "exact" if kind == "pref" else "synonym", k) for u, kind in lex[k]])
        # pass 2: fuzzy
        for i, j, k in list(self._spans(nq, covered, content_only=True)):
            if any(covered[x] for x in range(i, j)) or len(k) < MIN_SPAN_CHARS:
                continue
            cands = []
            for label_key, hits in self._keys:
                ratio = SequenceMatcher(None, k, label_key).ratio()
                if ratio >= FUZZY_MIN_RATIO:
                    cands += [Candidate(u, round(0.90 * ratio, 3), "fuzzy", label_key) for u, _ in hits]
            if cands:
                top = max(c.score for c in cands)
                take(i, j, k, [c for c in cands if top - c.score <= 0.05])
        # pass 3: vector
        for i, j, k in list(self._spans(nq, covered, content_only=True)):
            if any(covered[x] for x in range(i, j)) or len(k) < MIN_SPAN_CHARS:
                continue
            v = self.embedder.embed(k)
            scored = [(cosine(v, vec), lk, u) for lk, u, _kind, vec in self._vecs]
            scored = [s for s in scored if s[0] >= VECTOR_MIN_COSINE]
            if scored:
                top = max(s[0] for s in scored)
                take(i, j, k, [Candidate(u, round(min(0.89, 0.90 * c), 3), "vector", lk)
                               for c, lk, u in scored if top - c <= 0.05])

        mentions.sort(key=lambda m: m.start)
        # unmapped: leftover runs of content tokens
        unmapped, run = [], []
        for idx in range(n + 1):
            if idx < n and not covered[idx] and nq.is_content(idx):
                run.append(nq.tokens[idx])
            else:
                if run and len(" ".join(run)) >= 4:
                    unmapped.append(" ".join(run))
                run = []
        return ResolutionResult(mentions, unmapped)

    def nearest(self, phrase: str, k: int = 1) -> list[dict]:
        """Suggest closest concepts for a phrase (used to *draft* backlog suggestions only)."""
        v = self.embedder.embed(phrase)
        best: dict[URIRef, tuple[float, str]] = {}
        for lk, u, _kind, vec in self._vecs:
            c = cosine(v, vec)
            if u not in best or c > best[u][0]:
                best[u] = (c, lk)
        ranked = sorted(best.items(), key=lambda kv: -kv[1][0])[:k]
        return [{"concept": "hc:" + str(u).split("#")[-1], "label": lk, "cosine": round(c, 3)}
                for u, (c, lk) in ranked]
