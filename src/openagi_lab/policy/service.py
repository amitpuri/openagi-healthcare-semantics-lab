"""Policy Plane: RBAC + ABAC access decisions and semantic security labels."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from rdflib import URIRef

from ..ns import UNCLASSIFIED, curie, expand  # noqa: F401  (UNCLASSIFIED re-exported)


@dataclass(frozen=True)
class Principal:
    user_id: str
    role: str
    purpose: str = "treatment"


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str
    rule: str = ""


class PolicyService:
    def __init__(self, config: dict, ontology=None):
        self.config = config
        self.ontology = ontology

    @classmethod
    def from_file(cls, path: str | Path, ontology=None) -> "PolicyService":
        return cls(json.loads(Path(path).read_text()), ontology)

    def bind_ontology(self, ontology) -> None:
        self.ontology = ontology

    # ------------------------------------------------------------ principals
    def principal(self, user_id: str) -> Principal:
        u = self.config["users"][user_id]
        return Principal(user_id, u["role"], u["purpose"])

    def _role(self, principal: Principal) -> dict | None:
        return self.config["roles"].get(principal.role)

    # ------------------------------------------------------- RBAC + ABAC
    def authorize(self, principal: Principal, action: str, care_team: Iterable[str] | None = None) -> Decision:
        role = self._role(principal)
        if role is None:
            return Decision(False, f"unknown role '{principal.role}'", "rbac.unknown_role")
        if principal.purpose not in role["purposes"]:
            return Decision(False, f"purpose '{principal.purpose}' is not permitted for role '{principal.role}'",
                            "abac.purpose")
        if action not in role["actions"]:
            return Decision(False, f"role '{principal.role}' may not perform '{action}'", "rbac.action")
        if action in role.get("requires_care_relationship", []):
            if principal.user_id not in set(care_team or []):
                return Decision(False, "no active care relationship with this patient", "abac.care_relationship")
        return Decision(True, "allowed", "rbac+abac")

    # ---------------------------------------------------- semantic labels
    def label_allowed(self, principal: Principal, label: str) -> bool:
        role = self._role(principal)
        return bool(role) and label in role["label_clearance"]

    def concept_allowed(self, principal: Principal, concept: URIRef | str) -> bool:
        """Deny by default: no bound ontology, an unknown concept or an unlabelled concept all mean "no"."""
        if self.ontology is None:
            return False
        uri = expand(concept)
        if not self.ontology.has(uri):
            return False
        return self.label_allowed(principal, self.ontology.get(uri).security_label)

    def object_allowed(self, principal: Principal, concept: URIRef | str) -> bool:
        """Like concept_allowed, but a medication is also withheld when every indication it treats is restricted."""
        if not self.concept_allowed(principal, concept):
            return False
        uri = expand(concept)
        if self.ontology.get(uri).facet == "Medication":
            treated = [e.target for e in self.ontology.edges(uri) if e.predicate == "treats"]
            if treated and not any(self.concept_allowed(principal, t) for t in treated):
                return False
        return True

    def predicate_label(self, pred_curie: str) -> str:
        return self.config["predicate_labels"].get(pred_curie, UNCLASSIFIED)

    def denied_predicates(self, principal: Principal) -> set[URIRef]:
        role = self._role(principal) or {}
        denied = set(role.get("denied_field_labels", []))
        return {expand(p) for p, lab in self.config["predicate_labels"].items() if lab in denied}

    def is_restricted(self, principal: Principal) -> bool:
        """A role with any denied field label is restricted: unknown predicates are denied for it."""
        return bool((self._role(principal) or {}).get("denied_field_labels"))

    def field_allowed(self, principal: Principal, pred_curie: str) -> bool:
        role = self._role(principal)
        if role is None:
            return False
        label = self.predicate_label(pred_curie)
        if label in role.get("denied_field_labels", []):
            return False
        return label != UNCLASSIFIED or not self.is_restricted(principal)

    def allowed_predicates(self, principal: Principal) -> set[URIRef] | None:
        """Per-role predicate allowlist for SPARQL. None means the role is not restricted."""
        if not self.is_restricted(principal):
            return None
        denied = self.denied_predicates(principal)
        vocab = {expand(p) for p in self.config.get("sparql_vocabulary", [])}
        return {p for p in vocab if p not in denied and self.field_allowed(principal, curie(p))}

    def sparql_mode(self, principal: Principal) -> str:
        return (self._role(principal) or {}).get("sparql_mode", "none")

    def min_cell_size(self, principal: Principal) -> int:
        return (self._role(principal) or {}).get("min_cell_size", 1)

    def suppress(self, count: int, principal: Principal) -> int | str:
        k = self.min_cell_size(principal)
        return count if (count == 0 or count >= k) else f"<{k}"

    # ------------------------------------------------------------- governance
    def is_steward(self, user_id: str) -> bool:
        return user_id in set(self.config.get("ontology_stewards", []))

