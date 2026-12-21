"""Namespaces and CURIE helpers."""
from __future__ import annotations

from rdflib import Namespace, URIRef
from rdflib.namespace import OWL, PROV, RDF, RDFS, SH, SKOS, XSD  # noqa: F401

HC = Namespace("https://openagistack.com/ontology/healthcare#")
DATA = Namespace("https://openagistack.com/data/healthcare/")
KB = Namespace("https://openagistack.com/kb/")

# A label nobody is cleared for: anything that was never explicitly labelled is "unclassified" (fail closed).
UNCLASSIFIED = "unclassified"

PREFIXES = {"hc": HC, "skos": SKOS, "prov": PROV, "xsd": XSD, "rdf": RDF, "rdfs": RDFS}


def curie(uri) -> str:
    s = str(uri)
    for prefix, ns in PREFIXES.items():
        if s.startswith(str(ns)):
            return f"{prefix}:{s[len(str(ns)):]}"
    return s


def expand(ref) -> URIRef:
    s = str(ref)
    prefix, sep, local = s.partition(":")
    if sep and prefix in PREFIXES and not local.startswith("//"):
        return PREFIXES[prefix][local]
    return URIRef(s)
