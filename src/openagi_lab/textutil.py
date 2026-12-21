"""Shared text utilities: Stage-1 building blocks used across planes.

The lemmatizer is intentionally tiny and rule-based so the lab has no NLP
dependency. It is applied to BOTH the ontology labels and the user query, so
both sides always agree on the key. Swap in spaCy/Stanza for production.
"""
from __future__ import annotations

import re
import unicodedata
import zlib

_TOKEN = re.compile(r"[a-z0-9]+")
_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
                         "\u2013": "-", "\u2014": "-"})

STOPWORDS = frozenset("""
a an the of for to in on at by with without and or not no is are was were be been being do does did can could should
would will may might must shall what which who whom whose when where why how this that these those it its their there
here as from into about over under than then so if i me my we our you your he she her his they them show tell give list
find get explain describe need want please know say has have had having take taking takes took use used using usually
typically per all any some most more less new also many much very
""".split())

GENERIC = frozenset("""
patient medication drug medicine treatment therapy disease disorder condition test testing lab result level value target
goal dose dosing dosage recommend recommended recommendation guideline protocol policy side effect monitor monitoring
monitored management manage first line adult child common option adverse frequency often week month year high low
elevated normal abnormal severe mild chronic acute good best well latest recent current usual standard
""".split())

QUALIFIERS = frozenset({"high", "low", "elevated"})

PROTECTED = frozenset({"diabetes", "mellitus", "hiv", "ms", "pt", "asthma"})


def clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_QUOTES)
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    text = re.sub(r"([?!.,;:])\1+", r"\1", text)          # '???' -> '?'
    text = re.sub(r"\s+([?!.,;:])", r"\1", text)          # 'word ?' -> 'word?'
    return re.sub(r"\s+", " ", text).strip().lower()


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(clean(text))


def lemma(tok: str) -> str:
    if tok in PROTECTED or len(tok) <= 3:
        return tok
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith(("sses", "shes", "ches", "xes")):
        return tok[:-2]
    if tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def key(text: str) -> str:
    """Canonical lexical key: tokens lemmatized and joined by single spaces."""
    return " ".join(lemma(t) for t in tokenize(text))


# ---- hashing char-n-gram embedder (pure python, deterministic) -------------
class HashingEmbedder:
    """Toy embedding model: hashed character 3/4-grams. Pluggable stand-in for a real model."""

    def __init__(self, dim: int = 1024, ngrams: tuple[int, ...] = (3, 4)):
        self.dim, self.ngrams = dim, ngrams

    def embed(self, text: str) -> dict[int, float]:
        s = f" {' '.join(tokenize(text))} "
        vec: dict[int, float] = {}
        for n in self.ngrams:
            for i in range(len(s) - n + 1):
                idx = zlib.crc32(s[i:i + n].encode()) % self.dim
                vec[idx] = vec.get(idx, 0.0) + 1.0
        norm = sum(v * v for v in vec.values()) ** 0.5 or 1.0
        return {k: v / norm for k, v in vec.items()}


def cosine(a: dict[int, float], b: dict[int, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())
