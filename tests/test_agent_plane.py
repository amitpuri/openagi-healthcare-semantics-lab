import json

import pytest

from openagi_lab.agent.tools import ALLOWED_TOOLS, AgentSession, SemanticsToolkit, _mcp_response
from openagi_lab.meaning.authoring import ChangeSet
from openagi_lab.sensegraph.pipeline import AccessDenied


def call(rt, user, name, args):
    """Invoke a tool handler through the provider-agnostic toolkit; returns the MCP-shaped response."""
    pr = rt.policy.principal(user)
    session = AgentSession(pr)
    return _mcp_response(*getattr(SemanticsToolkit(rt, pr, session), name)(**args)), session


# ---------------------------------------------------------------- MCP tools
def test_server_registers_all_tools(rt):
    pytest.importorskip("claude_agent_sdk")
    from openagi_lab.agent.tools import build_semantics_server
    pr = rt.policy.principal("dr_rao")
    server, tools = build_semantics_server(rt, pr, AgentSession(pr))
    assert set(tools) == {n.split("__")[-1] for n in ALLOWED_TOOLS}


def test_grounded_context_tool_registers_evidence_ids(rt):
    res, session = call(rt, "dr_rao", "get_grounded_context", {"query": "HbA1c target type 2 diabetes"})
    assert "C-001" in session.evidence_ids and "<grounded_context" in res["content"][0]["text"]


def test_grounded_context_asks_instead_of_guessing(rt):
    res, session = call(rt, "dr_rao", "get_grounded_context", {"query": "first-line therapy for MS"})
    assert "<clarifications_needed>" in res["content"][0]["text"] and session.clarifications_asked
    res2, _ = call(rt, "dr_rao", "get_grounded_context",
                   {"query": "first-line therapy for MS", "clarifications": {"ms": "hc:MultipleSclerosis"}})
    assert "C-012" in res2["content"][0]["text"] and "<clarifications_needed>" not in res2["content"][0]["text"]


def test_principal_is_bound_not_model_supplied(rt):
    res, _ = call(rt, "nurse_kim", "get_patient_summary", {"patient_id": "P0002", "user": "dr_rao"})
    assert res.get("is_error") and "care relationship" in res["content"][0]["text"]


def test_patient_summary_redacts_sensitive_indication_for_nurse(rt):
    res, _ = call(rt, "nurse_kim", "get_patient_summary", {"patient_id": "P0003"})
    out = json.loads(res["content"][0]["text"])
    labels = [c["label"] for c in out["conditions"]] + [m["label"] for m in out["medications"]]
    assert "Asthma" in labels and "Albuterol" in labels
    assert not any(x in labels for x in ("Major depressive disorder", "Sertraline"))
    assert len(out["redactions"]) == 2


def test_physician_sees_everything_for_own_patient(rt):
    res, _ = call(rt, "dr_chen", "get_patient_summary", {"patient_id": "P0003"})
    labels = {c["label"] for c in json.loads(res["content"][0]["text"])["conditions"]}
    assert "Major depressive disorder" in labels


def test_lab_order_flow_and_denials(rt):
    ok, _ = call(rt, "dr_rao", "propose_lab_order", {"patient_id": "P0002", "lab_test": "hc:HbA1c"})
    assert not ok.get("is_error") and "ORD-0001" in ok["content"][0]["text"]
    for user, pid in (("dr_chen", "P0002"), ("nurse_kim", "P0001")):
        bad, _ = call(rt, user, "propose_lab_order", {"patient_id": pid, "lab_test": "hc:HbA1c"})
        assert bad.get("is_error")
    wrong, _ = call(rt, "dr_rao", "propose_lab_order", {"patient_id": "P0002", "lab_test": "hc:Metformin"})
    assert wrong.get("is_error") and "not a LabTest" in wrong["content"][0]["text"]
    assert [e["allowed"] for e in rt.audit.find("order_lab_test")] == [True, False, False, False]
    assert rt.audit.verify()[0]


def test_validate_plan_reports_per_step(rt):
    res, _ = call(rt, "dr_rao", "validate_plan", {"steps": [
        {"action": "read_patient", "patient_id": "P0001"},
        {"action": "read_patient", "patient_id": "P0002"},
        {"action": "delete_everything"},
        {"action": "order_lab_test", "patient_id": "P0001"}]})
    ok = [s["ok"] for s in json.loads(res["content"][0]["text"])]
    assert ok == [True, True, False, False]


# ---------------------------------------------------------------- SPARQL gateway
def test_sparql_physician_full_read_only(rt, who):
    out = rt.sparql.query(who("dr_rao"), "SELECT ?n WHERE { ?p hc:name ?n } ORDER BY ?n")
    assert out["allowed"] and out["rows"][0] == ["Alice Mehta"]


@pytest.mark.parametrize("q,why", [
    ("SELECT ?n WHERE { ?p hc:name ?n }", "denied semantic labels"),
    ("SELECT ?p WHERE { ?p a hc:Patient }", "aggregate"),
    ("SELECT ?s ?p ?o WHERE { ?s ?p ?o }", "variable predicates"),
    ("DELETE WHERE { ?s ?p ?o }", "SELECT"),
])
def test_sparql_researcher_guards(rt, who, q, why):
    out = rt.sparql.query(who("res_lee"), q)
    assert not out["allowed"] and why in out["reason"]


def test_sparql_researcher_aggregate_ok(rt, who):
    out = rt.sparql.query(who("res_lee"),
                          "SELECT (COUNT(DISTINCT ?p) AS ?n) WHERE { ?p hc:hasCondition hc:Type2Diabetes }")
    assert out["allowed"] and out["rows"] == [["2"]]


def test_sparql_blocks_updates_and_federation_for_everyone(rt, who):
    assert not rt.sparql.query(who("dr_rao"), "INSERT DATA { <a:b> <a:c> <a:d> }")["allowed"]
    assert not rt.sparql.query(who("dr_rao"), "SELECT * WHERE { SERVICE <http://x/> { ?s ?p ?o } }")["allowed"]
    assert not rt.sparql.query(who("nurse_kim"), "SELECT ?p WHERE { ?p a hc:Patient }")["allowed"]


# ---------------------------------------------------------------- pipeline policy
def test_guest_cannot_see_internal_policy_or_counts(rt, who):
    res = rt.pipeline.run("HbA1c testing frequency in diabetes", who("visitor"))
    assert "C-002" not in {s.chunk.id for s in res.retrieved}          # internal-labelled chunk
    assert not res.package.by_kind("cohort")


def test_researcher_gets_suppressed_small_cells(rt, who):
    res = rt.pipeline.run("how many patients have type 1 diabetes", who("res_lee"))
    assert "<2" in res.package.by_kind("cohort")[0].text


def test_denied_role_raises_and_is_logged(rt):
    from openagi_lab.policy.service import Principal
    with pytest.raises(AccessDenied):
        rt.pipeline.run("anything", Principal("res_lee", "researcher", "treatment"))
    assert rt.audit.find("read_knowledge", allowed=False)


# ---------------------------------------------------------------- grounding
def test_grounding_accepts_valid_citations(rt):
    r = rt.grounding.check_evidence("Goal is below 7% [C-001]. Use metformin [C-003].", {"C-001", "C-003"})
    assert r.ok and r.cited == ["C-001", "C-003"]


def test_grounding_rejects_invented_citations_and_concepts(rt):
    r = rt.grounding.check_evidence("Take hc:Fakeomycin [C-999].", {"C-001"})
    assert not r.ok and len(r.violations) == 2


def test_grounding_requires_citations_unless_asking(rt):
    assert not rt.grounding.check_evidence("Metformin is first line.", {"C-003"}).ok
    assert rt.grounding.check_evidence("Did you mean multiple sclerosis or mitral stenosis?", {"C-003"}).ok


# ---------------------------------------------------------------- continuous feedback loop
def test_feedback_loop_unmapped_phrase_to_released_vocabulary(rt, who):
    dr = who("dr_rao")
    q = "What should I monitor for sugar sickness?"
    assert rt.pipeline.run(q, dr).seeds == []
    item = rt.backlog.items("unmapped_phrase")[0]
    assert item.text == "sugar sickness" and item.status == "draft" and item.suggestion
    assert rt.backlog.draft_change_set() is None                   # weak machine hint (cosine 0.14) is not auto-drafted
    assert rt.backlog.draft_change_set(min_cosine=0.0) is not None  # ...but it is available to the steward as a hint

    cs = ChangeSet("Add colloquial synonym", rationale="seen in backlog FB-xxxx").add_alt_label("hc:Diabetes", "sugar sickness")
    report = rt.authoring.release(rt.ontology, cs, approved_by="steward.jane")   # ...human decides
    assert report.ok
    rt.upgrade_ontology(report.ontology)
    rt.backlog.mark_resolved(["sugar sickness"])

    res = rt.pipeline.run(q, dr)
    assert res.resolved_curies == ["hc:Diabetes"]
    assert res.package.ontology_version == "1.3.0"
    assert rt.backlog.items("unmapped_phrase", "draft") == []
