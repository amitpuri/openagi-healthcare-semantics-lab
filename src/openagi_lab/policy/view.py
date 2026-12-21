"""Policy Plane: a per-principal, policy-filtered view of the fact graph.

The SPARQL gateway runs queries against this view, never against the raw store. Whatever a role is not
cleared to see (denied predicates, restricted concepts, restricted medications, direct identifiers hidden in
IRIs) is simply absent, so a query-level guard that misses a trick (property paths, subqueries, VALUES) can
still not return data the role may not have.
"""
from __future__ import annotations

import hashlib
import hmac

from rdflib import Graph, URIRef

from ..facts.store import FactStore
from ..ns import DATA, HC, PREFIXES
from .service import PolicyService, Principal

_CONCEPT_PREDICATES = (HC.hasCondition, HC.prescribed)


def pseudonym(salt: bytes, iri: URIRef) -> URIRef:
    digest = hmac.new(salt, str(iri).encode(), hashlib.sha256).hexdigest()[:12]
    return DATA[f"anon/{digest}"]


def build_view(facts: FactStore, policy: PolicyService, principal: Principal, salt: bytes) -> Graph:
    denied = policy.denied_predicates(principal)
    allowed = policy.allowed_predicates(principal)          # None => role is not predicate-restricted
    hide_ids = not policy.field_allowed(principal, "hc:patientId")
    ontology = policy.ontology

    def mask(node):
        if hide_ids and isinstance(node, URIRef) and str(node).startswith(str(DATA)):
            return pseudonym(salt, node)
        return node

    view = Graph()
    for prefix, ns in PREFIXES.items():
        view.bind(prefix, ns)
    for g in (facts.asserted, facts.inferred):
        for s, p, o in g:
            if p in denied or (allowed is not None and p not in allowed):
                continue
            if isinstance(o, URIRef) and ontology is not None and (o in ontology.concepts or p in _CONCEPT_PREDICATES):
                if not policy.object_allowed(principal, o):
                    continue
            view.add((mask(s), p, mask(o)))
    return view
