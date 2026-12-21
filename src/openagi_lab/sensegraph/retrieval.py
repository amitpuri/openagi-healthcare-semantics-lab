"""Stage 5 - Scoped Retrieval: the graph narrows, vectors rank."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from rdflib import URIRef

from ..meaning.ontology import Ontology
from ..ns import expand
from ..textutil import HashingEmbedder, cosine, lemma, tokenize
from .normalize import NormalizedQuery


@dataclass(frozen=True)
class Chunk:
    id: str
    title: str
    source: str
    effective_date: str
    label: str
    concepts: tuple[URIRef, ...]
    text: str


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    vector: float
    keyword: float
    matched: list[URIRef] = field(default_factory=list)


class KnowledgeBase:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks

    @classmethod
    def load(cls, path: str | Path, ontology: Ontology) -> "KnowledgeBase":
        raw = json.loads(Path(path).read_text())["chunks"]
        chunks = []
        for c in raw:
            for ref in c["concepts"]:
                if not ontology.has(ref):
                    raise ValueError(f"{c['id']} is tagged with unknown concept {ref}")
            chunks.append(Chunk(c["id"], c["title"], c["source"], c["effective_date"], c["label"],
                                tuple(expand(r) for r in c["concepts"]), c["text"]))
        return cls(chunks)

    def get(self, chunk_id: str) -> Chunk:
        return next(c for c in self.chunks if c.id == chunk_id)


class ScopedRetriever:
    def __init__(self, kb: KnowledgeBase, embedder: HashingEmbedder | None = None,
                 w_vector: float = 0.6, w_keyword: float = 0.4):
        self.kb, self.embedder, self.wv, self.wk = kb, embedder or HashingEmbedder(), w_vector, w_keyword
        self._vec = {c.id: self.embedder.embed(f"{c.title}. {c.text}") for c in kb.chunks}
        self._lem = {c.id: {lemma(t) for t in tokenize(f"{c.title} {c.text}")} for c in kb.chunks}

    def retrieve(self, nq: NormalizedQuery, scope: set[URIRef], label_ok: Callable[[str], bool],
                 top_k: int = 4) -> tuple[list[ScoredChunk], int]:
        """Returns (ranked chunks, number withheld by policy). Empty scope => nothing (never the whole corpus)."""
        if not scope:
            return [], 0
        qvec = self.embedder.embed(" ".join(nq.tokens))
        qterms = {nq.lemmas[i] for i in range(len(nq.lemmas)) if not nq.is_function_word(i)}
        out, withheld = [], 0
        for c in self.kb.chunks:
            matched = [u for u in c.concepts if u in scope]
            if not matched:                       # graph boundary
                continue
            if not label_ok(c.label):             # policy boundary
                withheld += 1
                continue
            kw = len(qterms & self._lem[c.id]) / max(1, len(qterms))
            vc = cosine(qvec, self._vec[c.id])
            out.append(ScoredChunk(c, self.wv * vc + self.wk * kw, vc, kw, matched))
        out.sort(key=lambda s: (-s.score, s.chunk.id))
        return out[:top_k], withheld
