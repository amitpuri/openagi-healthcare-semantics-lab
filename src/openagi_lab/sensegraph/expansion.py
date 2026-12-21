"""Stage 4 - Bounded Expansion (constrained traversal, 1-2 hops, whitelisted paths only)."""
from __future__ import annotations

from dataclasses import dataclass

from rdflib import URIRef

from ..meaning.ontology import Ontology

ALLOWED_PATHS: frozenset[tuple[str, ...]] = frozenset({
    ("narrower",), ("narrower", "narrower"),
    ("broader",),
    ("related",),
    ("treats",), ("treatedBy",),
    ("monitoredBy",), ("monitors",),
    ("treats", "monitoredBy"),     # drug -> condition -> lab to watch
    ("monitors", "treatedBy"),     # lab -> condition -> drugs
})


@dataclass(frozen=True)
class Expansion:
    uri: URIRef
    origin: URIRef
    path: tuple[tuple[str, URIRef], ...]   # ((predicate, node), ...)

    @property
    def hops(self) -> int:
        return len(self.path)

    @property
    def predicates(self) -> tuple[str, ...]:
        return tuple(p for p, _ in self.path)


class BoundedExpander:
    def __init__(self, ontology: Ontology, max_hops: int = 2, allowed_paths=ALLOWED_PATHS):
        if max_hops not in (1, 2):
            raise ValueError("SenseGraph caps traversal at 1 to 2 hops")
        self.onto, self.max_hops, self.allowed = ontology, max_hops, allowed_paths
        self._prefixes = {p[:i] for p in allowed_paths for i in range(1, len(p) + 1)}

    def expand(self, seeds: list[URIRef]) -> list[Expansion]:
        seed_set, found = set(seeds), {}

        def walk(origin, node, path, visited):
            if len(path) >= self.max_hops:
                return
            for e in self.onto.edges(node):
                preds = tuple(p for p, _ in path) + (e.predicate,)
                if preds not in self._prefixes or e.target in visited:
                    continue
                new_path = path + ((e.predicate, e.target),)
                if preds in self.allowed and e.target not in seed_set:
                    cur = found.get(e.target)
                    if cur is None or len(new_path) < cur.hops:
                        found[e.target] = Expansion(e.target, origin, new_path)
                walk(origin, e.target, new_path, visited | {e.target})

        for s in seeds:
            walk(s, s, (), {s})
        return sorted(found.values(), key=lambda x: (x.hops, self.onto.label(x.uri)))
