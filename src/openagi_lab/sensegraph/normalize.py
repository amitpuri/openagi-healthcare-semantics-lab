"""Stage 1 - Normalize (string ingestion)."""
from __future__ import annotations

from dataclasses import dataclass

from ..textutil import GENERIC, QUALIFIERS, STOPWORDS, clean, lemma, tokenize


@dataclass
class NormalizedQuery:
    raw: str
    cleaned: str
    tokens: list[str]
    lemmas: list[str]

    @property
    def text(self) -> str:
        return " ".join(self.lemmas)

    def is_function_word(self, i: int) -> bool:
        return self.tokens[i] in STOPWORDS or self.lemmas[i] in STOPWORDS

    def is_content(self, i: int) -> bool:
        t, l = self.tokens[i], self.lemmas[i]
        return not (t in STOPWORDS or l in STOPWORDS or t in GENERIC or l in GENERIC or t.isdigit())


    def is_qualifier(self, i: int) -> bool:
        return self.tokens[i] in QUALIFIERS


def normalize(raw: str) -> NormalizedQuery:
    tokens = tokenize(raw)
    return NormalizedQuery(raw, clean(raw), tokens, [lemma(t) for t in tokens])
