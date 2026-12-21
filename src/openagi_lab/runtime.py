"""Runtime: wires the four planes together from the bundled (or a custom) data directory."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .agent.grounding import GroundingChecker
from .agent.services import ActionService, PatientService, PlanValidator, SparqlGateway
from .evaluation import load_cases, resolution_failures
from .facts.ingest import IngestReport, ShaclGate, ingest, materialize
from .facts.store import FactStore
from .feedback.backlog import FeedbackBacklog
from .meaning.authoring import AuthoringService
from .meaning.ontology import Ontology
from .meaning.registry import Registry
from .policy.audit import ActionLog, ProvReceipts
from .policy.service import PolicyService
from .sensegraph.pipeline import SenseGraphPipeline
from .sensegraph.retrieval import KnowledgeBase
from .textutil import HashingEmbedder

DEFAULT_DATA = Path(__file__).parent / "data"


class OntologyUpgradeError(RuntimeError):
    pass


@dataclass
class Runtime:
    data_dir: Path
    # Meaning plane
    ontology: Ontology
    registry: Registry
    authoring: AuthoringService
    # Facts plane
    facts: FactStore
    ingest_report: IngestReport
    # Policy plane
    policy: PolicyService
    audit: ActionLog
    receipts: ProvReceipts
    # Agent plane
    kb: KnowledgeBase
    backlog: FeedbackBacklog
    pipeline: SenseGraphPipeline
    sparql: SparqlGateway
    patients: PatientService
    plans: PlanValidator
    actions: ActionService
    grounding: GroundingChecker
    shacl_gate: ShaclGate

    @classmethod
    def build(cls, data_dir: str | Path | None = None, log_path: str | Path | None = None,
              backlog_path: str | Path | None = None, ontology: Ontology | None = None) -> "Runtime":
        d = Path(data_dir) if data_dir else DEFAULT_DATA
        onto = ontology or Ontology.from_file(d / "ontology" / "healthcare_core.ttl")
        registry = Registry()
        registry.pin(onto)
        cases = load_cases(d / "eval" / "test_queries.json")
        policy = PolicyService.from_file(d / "policies" / "policies.json", onto)
        audit = ActionLog(log_path)
        authoring = AuthoringService(registry, evaluator=lambda cand: resolution_failures(cand, cases),
                                     approvers=set(policy.config.get("ontology_stewards", [])), audit=audit,
                                     known_labels=set(policy.config.get("labels", [])))

        backlog = FeedbackBacklog(backlog_path)
        records = json.loads((d / "facts" / "ehr_extract.json").read_text())
        gate = ShaclGate(d / "shapes" / "facts_shapes.ttl")
        facts, report = ingest(records["records"], onto, gate,
                               backlog=backlog, source_system=records.get("source_system", "ehr"))
        kb = KnowledgeBase.load(d / "documents" / "clinical_knowledge.json", onto)
        rt = cls.__new__(cls)
        rt.data_dir, rt.ontology, rt.registry, rt.authoring = d, onto, registry, authoring
        rt.facts, rt.ingest_report, rt.policy, rt.audit = facts, report, policy, audit
        rt.receipts, rt.kb, rt.backlog, rt.shacl_gate = ProvReceipts(), kb, backlog, gate
        rt._wire()
        return rt

    def _wire(self) -> None:
        emb = HashingEmbedder()
        self.pipeline = SenseGraphPipeline(self.ontology, self.kb, self.facts, self.policy, self.audit,
                                           emb, self.backlog)
        self.sparql = SparqlGateway(self.facts, self.policy, self.audit)
        self.patients = PatientService(self.facts, self.ontology, self.policy, self.audit)
        self.plans = PlanValidator(self.ontology, self.policy, self.facts, self.audit)
        self.actions = ActionService(self.plans, self.audit)
        vocab = set(self.policy.config.get("predicate_labels", {})) | set(self.policy.config.get("sparql_vocabulary", []))
        self.grounding = GroundingChecker(self.ontology, vocab)

    def upgrade_ontology(self, new_ontology: Ontology) -> None:
        """Adopt a released ontology version. Policy and pipeline are rebound; facts keep their original stamps.

        Only the currently pinned release is accepted (Registry.verify), the stored facts must still validate
        against it, and the inferred (broader-concept) graph is rebuilt, so the facts plane never lags the meaning plane.
        """
        if not self.registry.verify(new_ontology):
            raise OntologyUpgradeError("ontology is not the currently pinned release; release it through AuthoringService")
        problems = self.shacl_gate.check(self.facts.asserted, new_ontology)
        if problems:
            raise OntologyUpgradeError("stored facts no longer validate against the new ontology: " + "; ".join(problems))
        self.ontology = new_ontology
        materialize(self.facts, new_ontology)
        self.kb = KnowledgeBase.load(self.data_dir / "documents" / "clinical_knowledge.json", new_ontology)
        self.policy.bind_ontology(new_ontology)
        self._wire()
