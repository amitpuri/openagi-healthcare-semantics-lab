"""Agent Plane: tool handlers and MCP endpoints over the semantics layer.

The principal (who is asking, and for what purpose) is bound when the server/toolset is built,
NOT supplied by the model, so the model can never escalate its own privileges by passing a different user.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..policy.service import Principal
from ..sensegraph.pipeline import AccessDenied

if TYPE_CHECKING:
    from ..runtime import Runtime

SERVER_NAME = "semantics"
TOOL_NAMES = ["resolve_concepts", "get_grounded_context", "get_patient_summary", "run_sparql",
              "validate_plan", "propose_lab_order"]
ALLOWED_TOOLS = [f"mcp__{SERVER_NAME}__{n}" for n in TOOL_NAMES]

TOOL_DESCRIPTIONS = {
    "resolve_concepts": (
        "Resolve free text to governed ontology concepts (stages 1-3: normalize, resolve, confidence). "
        "Returns concept URIs with auto/assume/ask state. Use to check what the user means."
    ),
    "get_grounded_context": (
        "Run the full SenseGraph 6-stage pipeline and return a grounded, provenance-carrying context package "
        "with citable evidence ids ([G1], [F1], [C-001]); ids keep counting across calls. ALWAYS call this before answering a clinical or "
        "knowledge question. If clarifications_needed is non-empty, ask the user and stop. After the user "
        "answers, call again passing clarifications, e.g. {\"ms\": \"hc:MultipleSclerosis\"}."
    ),
    "get_patient_summary": (
        "Get a policy-filtered summary of ONE patient by id (e.g. P0001). Requires an active care relationship. "
        "Cite the returned evidence_id. If denied, report the denial; do not attempt workarounds."
    ),
    "run_sparql": (
        "Run a read-only SPARQL SELECT over the validated facts. Prefixes hc:, skos:, prov:, xsd:, rdf:, rdfs: "
        "are predefined. Patients: hc:Patient with hc:hasCondition (concept), hc:prescribed, hc:birthYear, hc:name. "
        "Some roles are restricted to aggregate queries and may not touch identifying predicates."
    ),
    "validate_plan": (
        "Validate a multi-step plan BEFORE acting. steps is a list of objects with an 'action' "
        "(read_knowledge, read_aggregate, read_patient, run_sparql, order_lab_test) plus its parameters "
        "(patient_id, lab_test, concept, query)."
    ),
    "propose_lab_order": (
        "Propose a lab test order for a patient (SIMULATED; validated, policy-gated and logged). "
        "lab_test must be a governed LabTest concept such as hc:HbA1c."
    ),
}


@dataclass
class AgentSession:
    """Per-run state: which evidence ids the tools actually returned (used for grounding checks)."""
    principal: Principal
    evidence_ids: set[str] = field(default_factory=set)
    evidence_text: dict[str, str] = field(default_factory=dict)   # id -> what the tool actually returned
    tool_calls: list[tuple[str, dict]] = field(default_factory=list)
    clarifications_asked: list[str] = field(default_factory=list)
    next_graph_id: int = 1       # G / F ids keep counting across get_grounded_context calls, so a citation
    next_fact_id: int = 1        # such as [G1] can never mean two different things in one session
    sparql_calls: int = 0

    def add_evidence(self, evidence_id: str, text: str) -> None:
        self.evidence_ids.add(evidence_id)
        self.evidence_text[evidence_id] = self.evidence_text.get(evidence_id, "") + "\n" + text


def _ok(payload) -> dict:
    return {"content": [{"type": "text", "text": json.dumps(payload, indent=2, default=str)}]}


def _err(message: str) -> dict:
    return {"content": [{"type": "text", "text": message}], "is_error": True}


def _dump(payload) -> str:
    return json.dumps(payload, indent=2, default=str)


class SemanticsToolkit:
    """Provider-agnostic tool handlers bound to a fixed Runtime, Principal, and AgentSession."""

    def __init__(self, rt: Runtime, principal: Principal, session: AgentSession):
        self.rt = rt
        self.principal = principal
        self.session = session

    def resolve_concepts(self, text: str) -> tuple[bool, str]:
        self.session.tool_calls.append(("resolve_concepts", {"text": text}))
        r = self.rt.pipeline.run(text, self.principal)
        decisions = []
        for d in r.decisions:
            if d.chosen is not None and not self.rt.policy.concept_allowed(self.principal, d.chosen):
                # restricted concept: say only that something was withheld, never its identity
                decisions.append({"mention": d.mention.text, "state": "withheld", "concept": None, "score": None,
                                  "assumption": None, "question": None})
                continue
            decisions.append({
                "mention": d.mention.text,
                "state": d.state.value,
                "concept": (d.chosen and self.rt.ontology.get(d.chosen).curie),
                "score": d.score,
                "assumption": d.assumption,
                "question": d.question,
            })
        return False, _dump({"normalized": r.nq.text, "decisions": decisions, "unmapped_phrases": r.resolution.unmapped})

    def get_grounded_context(self, query: str, clarifications: dict[str, str] | None = None) -> tuple[bool, str]:
        args: dict = {"query": query}
        if clarifications is not None:
            args["clarifications"] = clarifications
        self.session.tool_calls.append(("get_grounded_context", args))
        try:
            r = self.rt.pipeline.run(query, self.principal, clarifications,
                                     first_graph_id=self.session.next_graph_id,
                                     first_fact_id=self.session.next_fact_id)
        except AccessDenied as exc:
            return True, f"Access denied: {exc}"
        for item in r.package.items:
            self.session.add_evidence(item.id, f"{item.meta.get('title', '')} {item.text}")
        self.session.next_graph_id = r.package.next_graph_id
        self.session.next_fact_id = r.package.next_fact_id
        self.session.clarifications_asked += r.package.clarifications
        return False, r.package.to_prompt()

    def get_patient_summary(self, patient_id: str, **_: object) -> tuple[bool, str]:
        self.session.tool_calls.append(("get_patient_summary", {"patient_id": patient_id}))
        out = self.rt.patients.summary(self.principal, patient_id)
        if out.get("allowed"):
            text = _dump(out)
            self.session.add_evidence(out["evidence_id"], text)
            return False, text
        return True, f"Access denied: {out['reason']}"

    def run_sparql(self, query: str) -> tuple[bool, str]:
        self.session.tool_calls.append(("run_sparql", {"query": query}))
        out = self.rt.sparql.query(self.principal, query)
        if not out["allowed"]:
            return True, f"Access denied: {out['reason']}"
        self.session.sparql_calls += 1
        eid = "F-sparql" if self.session.sparql_calls == 1 else f"F-sparql-{self.session.sparql_calls}"
        text = _dump({"evidence_id": eid, **out})
        self.session.add_evidence(eid, text)
        return False, text

    def validate_plan(self, steps: list[dict]) -> tuple[bool, str]:
        self.session.tool_calls.append(("validate_plan", {"steps": steps}))
        res = self.rt.plans.validate(self.principal, steps)
        return False, _dump([{"step": r.index, "action": r.action, "ok": r.ok, "problems": r.problems} for r in res])

    def propose_lab_order(self, patient_id: str, lab_test: str) -> tuple[bool, str]:
        self.session.tool_calls.append(("propose_lab_order", {"patient_id": patient_id, "lab_test": lab_test}))
        out = self.rt.actions.order_lab_test(self.principal, patient_id, lab_test)
        if out["executed"]:
            return False, _dump(out)
        return True, "Order rejected: " + "; ".join(out["problems"])


def _mcp_response(is_error: bool, text: str) -> dict:
    return _err(text) if is_error else {"content": [{"type": "text", "text": text}]}


def build_semantics_server(rt: Runtime, principal: Principal, session: AgentSession):
    """Returns (server_config, tools_by_name). tools_by_name lets tests call handlers without an LLM."""
    from claude_agent_sdk import create_sdk_mcp_server, tool  # optional extra: pip install ...[anthropic]
    tk = SemanticsToolkit(rt, principal, session)

    @tool("resolve_concepts", TOOL_DESCRIPTIONS["resolve_concepts"],
          {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]})
    async def resolve_concepts(args):
        return _mcp_response(*tk.resolve_concepts(args["text"]))

    @tool("get_grounded_context", TOOL_DESCRIPTIONS["get_grounded_context"],
          {"type": "object",
           "properties": {"query": {"type": "string"},
                          "clarifications": {"type": "object", "additionalProperties": {"type": "string"}}},
           "required": ["query"]})
    async def get_grounded_context(args):
        return _mcp_response(*tk.get_grounded_context(args["query"], args.get("clarifications")))

    @tool("get_patient_summary", TOOL_DESCRIPTIONS["get_patient_summary"],
          {"type": "object", "properties": {"patient_id": {"type": "string"}}, "required": ["patient_id"]})
    async def get_patient_summary(args):
        return _mcp_response(*tk.get_patient_summary(args["patient_id"]))

    @tool("run_sparql", TOOL_DESCRIPTIONS["run_sparql"],
          {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]})
    async def run_sparql(args):
        return _mcp_response(*tk.run_sparql(args["query"]))

    @tool("validate_plan", TOOL_DESCRIPTIONS["validate_plan"],
          {"type": "object",
           "properties": {"steps": {"type": "array", "items": {"type": "object"}}}, "required": ["steps"]})
    async def validate_plan(args):
        return _mcp_response(*tk.validate_plan(args["steps"]))

    @tool("propose_lab_order", TOOL_DESCRIPTIONS["propose_lab_order"],
          {"type": "object",
           "properties": {"patient_id": {"type": "string"}, "lab_test": {"type": "string"}},
           "required": ["patient_id", "lab_test"]})
    async def propose_lab_order(args):
        return _mcp_response(*tk.propose_lab_order(args["patient_id"], args["lab_test"]))

    tools = [resolve_concepts, get_grounded_context, get_patient_summary, run_sparql, validate_plan, propose_lab_order]
    server = create_sdk_mcp_server(name=SERVER_NAME, version="1.0.0", tools=tools)
    return server, {t.name: t for t in tools}
