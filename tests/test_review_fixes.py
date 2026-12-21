"""Attacking tests for the code-review findings (R1-R18). Each one fails on the code as reviewed."""
import json
import subprocess
import sys
import textwrap

import pytest
from freezegun import freeze_time

from openagi_lab.agent.tools import AgentSession, SemanticsToolkit
from openagi_lab.facts.ingest import ingest
from openagi_lab.feedback.backlog import FeedbackBacklog
from openagi_lab.meaning.authoring import ChangeSet
from openagi_lab.policy.audit import ActionLog, AuditIntegrityError
from openagi_lab.policy.service import Decision, Principal
from openagi_lab.runtime import OntologyUpgradeError


def research(rt, q):
    return rt.sparql.query(rt.policy.principal("res_lee"), q)


def record(**over):
    rec = {"mrn": "P0100", "full_name": "Test Person", "dob": "1980-01-01", "gender": "F",
           "care_team": ["dr_rao"], "dx_codes": ["I10"], "rx": [], "labs": []}
    rec.update(over)
    return rec


def ingest_one(rt, rec, **kw):
    return ingest([rec], rt.ontology, rt.shacl_gate, **kw)


# ------------------------------------------------------------ R1: property paths
@pytest.mark.parametrize("q", [
    "SELECT ?n (COUNT(?p) AS ?c) WHERE { ?p hc:name|hc:nonexistent ?n } GROUP BY ?n",
    "SELECT ?n (COUNT(?p) AS ?c) WHERE { ?n ^hc:name ?p } GROUP BY ?n",
    "SELECT ?n (COUNT(?p) AS ?c) WHERE { ?p hc:sex/hc:name ?n } GROUP BY ?n",
    "SELECT ?n (COUNT(?p) AS ?c) WHERE { ?p !hc:sex ?n } GROUP BY ?n",
    "SELECT ?n (COUNT(?p) AS ?c) WHERE { ?p (hc:name)+ ?n } GROUP BY ?n",
])
def test_r1_researcher_cannot_reach_names_through_property_paths(rt, q):
    out = research(rt, q)
    assert not out["allowed"]


def test_r1_even_if_the_guard_missed_it_the_view_has_no_names(rt):
    from openagi_lab.ns import HC
    from openagi_lab.policy.view import build_view
    view = build_view(rt.facts, rt.policy, rt.policy.principal("res_lee"), b"salt")
    assert not list(view.triples((None, HC.name, None)))
    assert not any("P000" in str(s) for s, _, _ in view)      # patient ids are not in IRIs either


# ------------------------------------------------------- R2: labels + suppression
@pytest.mark.parametrize("q", [
    "SELECT (COUNT(?p) AS ?c) WHERE { ?p hc:hasCondition hc:HIVInfection }",
    "SELECT (COUNT(?p) AS ?c) WHERE { ?p hc:hasCondition hc:Depression }",
    "SELECT (COUNT(?p) AS ?c) WHERE { VALUES ?x { hc:Depression } ?p hc:hasCondition ?x }",
])
def test_r2_researcher_cannot_count_restricted_conditions(rt, q):
    assert not research(rt, q)["allowed"]


def test_r2_restricted_concepts_never_appear_as_group_keys(rt):
    out = research(rt, "SELECT ?c (COUNT(?p) AS ?n) WHERE { ?p hc:hasCondition ?c } GROUP BY ?c")
    shown = {r[0] for r in out["rows"]}
    assert not {s for s in shown if "HIV" in s or "Depression" in s}


def test_r2_singleton_groups_are_suppressed(rt):
    out = research(rt, "SELECT ?y (COUNT(?p) AS ?n) WHERE { ?p hc:birthYear ?y } GROUP BY ?y")
    assert out["allowed"] and out["rows"] == [] and out["suppressed_rows"] > 0


@pytest.mark.parametrize("q", [
    "SELECT ?p (COUNT(?c) AS ?n) WHERE { ?p hc:hasCondition ?c } GROUP BY ?p",          # per-patient rows
    "SELECT ?p (COUNT(?c) AS ?n) WHERE { ?p hc:hasCondition ?c }",                      # ungrouped projection
    "SELECT ?y (COUNT(?p) AS ?n) WHERE { ?p hc:birthYear ?y } GROUP BY ?y HAVING (COUNT(?p) = 1)",
    "SELECT (COUNT(?p) + 100 AS ?n) WHERE { ?p hc:hasCondition hc:Hypertension }",      # offset to dodge suppression
    "SELECT (AVG(?v) AS ?n) WHERE { ?o hc:value ?v }",
    "SELECT ?p WHERE { ?p a hc:Patient . { SELECT (COUNT(*) AS ?c) WHERE { ?x a hc:Patient } } }",
])
def test_r2_aggregate_only_really_means_aggregate_only(rt, q):
    assert not research(rt, q)["allowed"]


def test_r2_legitimate_aggregates_still_work(rt):
    assert research(rt, "SELECT (COUNT(DISTINCT ?p) AS ?n) WHERE { ?p hc:hasCondition hc:Type2Diabetes }")["rows"] == [["2"]]
    out = research(rt, "SELECT ?s (COUNT(?p) AS ?n) WHERE { ?p hc:sex ?s } GROUP BY ?s")
    assert out["allowed"] and out["rows"]


def test_r2_physician_is_unaffected(rt):
    out = rt.sparql.query(rt.policy.principal("dr_rao"), "SELECT ?n WHERE { ?p hc:name ?n }")
    assert out["allowed"] and len(out["rows"]) == 6


# ------------------------------------------------------------------- R3 envelope
def test_r3_nurse_envelope_has_no_restricted_label_or_definition(rt, who):
    res = rt.pipeline.run("what is depression", who("nurse_kim"))
    prompt = res.package.to_prompt()
    assert "<withheld_by_policy>" in prompt
    assert not res.package.concepts and not res.package.by_kind("concept")
    for leaked in ("Major depressive disorder", "hc:Depression", "depressive", "[G1]"):
        assert leaked not in prompt


def test_r3_resolve_concepts_does_not_name_restricted_concepts(rt):
    tk = SemanticsToolkit(rt, rt.policy.principal("nurse_kim"), AgentSession(rt.policy.principal("nurse_kim")))
    _, text = tk.resolve_concepts("depression")
    assert "Depression" not in text and "hc:" not in text and "withheld" in text


# ----------------------------------------------------------- R4 defaults deny
def test_r4_a_concept_released_without_a_label_is_rejected(rt):
    cs = ChangeSet("x").add_concept("HIVViralLoad", "LabTest", "HIV viral load")
    report = rt.authoring.release(rt.ontology, cs, approved_by="steward.jane")
    assert not report.ok and any("security label" in e for e in report.errors)


def test_r4_a_labelled_new_concept_is_visible_only_to_cleared_roles(rt, who):
    cs = ChangeSet("x").add_concept("HIVViralLoad", "LabTest", "HIV viral load", security_label="sensitive-hiv")
    report = rt.authoring.release(rt.ontology, cs, approved_by="steward.jane")
    assert report.ok
    rt.upgrade_ontology(report.ontology)
    assert not rt.policy.concept_allowed(who("nurse_kim"), "hc:HIVViralLoad")
    assert rt.policy.concept_allowed(who("dr_rao"), "hc:HIVViralLoad")


def test_r4_unknown_label_is_rejected(rt):
    cs = ChangeSet("x").add_concept("Foo", "Condition", "Foo", security_label="top-secret")
    assert not rt.authoring.release(rt.ontology, cs, approved_by="steward.jane").ok


def test_r4_defaults_fail_closed(rt, who):
    from openagi_lab.policy.service import PolicyService
    bare = PolicyService(rt.policy.config)                      # no ontology bound
    assert not bare.concept_allowed(who("dr_rao"), "hc:Diabetes")
    assert not rt.policy.concept_allowed(who("dr_rao"), "hc:DoesNotExist")
    assert rt.policy.predicate_label("hc:somethingNew") == "unclassified"
    assert not rt.policy.field_allowed(who("res_lee"), "hc:somethingNew")


# --------------------------------------------------------------------- R5 plans
@pytest.mark.parametrize("steps", [["read_patient"], [None], [42], "not a list", [{"action": "read_patient", "patient_id": ["x"]}]])
def test_r5_malformed_plans_are_rejected_not_crashed(rt, who, steps):
    res = rt.plans.validate(who("dr_rao"), steps)
    assert res and not any(r.ok for r in res)


def test_r5_denied_plans_are_audited(rt, who):
    rt.plans.validate(who("nurse_kim"), [{"action": "order_lab_test", "patient_id": "P0001", "lab_test": "hc:HbA1c"}])
    entries = rt.audit.find("validate_plan", allowed=False)
    assert entries and "may not perform" in entries[0]["reason"]


def test_r5_order_flow_still_logs_exactly_once(rt, who):
    rt.actions.order_lab_test(who("dr_rao"), "P0002", "hc:HbA1c")
    assert len(rt.audit.find("order_lab_test")) == 1 and not rt.audit.find("validate_plan")


# -------------------------------------------------------------------- R6 / R7
def test_r6_a_trailing_question_does_not_excuse_an_uncited_claim(rt):
    r = rt.grounding.check_evidence("Metformin cures everything in 2 days. Want more detail?", {"C-003"})
    assert not r.ok


def test_r6_clarification_is_exempt_only_when_a_tool_asked_for_one(rt):
    q = "Did you mean multiple sclerosis or mitral stenosis?"
    assert rt.grounding.check_evidence(q, {"C-003"}, allow_clarification=True).ok
    assert not rt.grounding.check_evidence(q, {"C-003"}, allow_clarification=False).ok


def test_r7_a_citation_must_actually_mention_the_claimed_concept(rt):
    r = rt.grounding.check_evidence("Insulin is first-line [C-001].", {"C-001"},
                                    evidence_text={"C-001": "HbA1c goal below 7% for type 2 diabetes"})
    assert not r.ok and "Insulin" in r.violations[0]


def test_r7_supported_claim_passes(rt):
    r = rt.grounding.check_evidence("Metformin is first-line [C-003].", {"C-003"},
                                    evidence_text={"C-003": "Metformin is generally the first-line agent"})
    assert r.ok


def test_r7a_multi_citations_predicates_and_bracketed_words(rt):
    r = rt.grounding.check_evidence("Counts come from [F1, F-sparql] on hc:name, see [CBC] panel.", {"F1", "F-sparql"})
    assert r.ok and r.cited == ["F1", "F-sparql"]


def test_r7a_an_unknown_multi_citation_member_is_still_caught(rt):
    assert not rt.grounding.check_evidence("Counts [F1, F9].", {"F1"}).ok


def test_r7b_evidence_ids_stay_unique_across_calls(rt):
    pr = rt.policy.principal("dr_rao")
    s = AgentSession(pr)
    tk = SemanticsToolkit(rt, pr, s)
    tk.get_grounded_context("what is the HbA1c goal in type 2 diabetes")
    first = {i for i in s.evidence_ids if i[0] in "GF" and i[1:].isdigit()}
    tk.get_grounded_context("how many patients have hypertension")
    second = {i for i in s.evidence_ids if i[0] in "GF" and i[1:].isdigit()} - first
    assert first and second and not (first & second)


def test_r7b_sparql_evidence_ids_are_per_call(rt):
    pr = rt.policy.principal("dr_rao")
    s = AgentSession(pr)
    tk = SemanticsToolkit(rt, pr, s)
    tk.run_sparql("SELECT (COUNT(?p) AS ?n) WHERE { ?p a hc:Patient }")
    tk.run_sparql("SELECT (COUNT(?p) AS ?n) WHERE { ?p hc:hasCondition hc:Diabetes }")
    assert {"F-sparql", "F-sparql-2"} <= s.evidence_ids


# ---------------------------------------------------------------------- R8 audit
def _principal():
    return Principal("dr_rao", "physician", "treatment")


def test_r8_restart_continues_the_chain(tmp_path):
    path = tmp_path / "audit.jsonl"
    a = ActionLog(path)
    a.record(_principal(), "x", "r1", Decision(True, "ok"))
    b = ActionLog(path)                                           # restart
    e = b.record(_principal(), "x", "r2", Decision(True, "ok"))
    assert e["seq"] == 2 and e["prev_hash"] == a.entries[0]["hash"]
    assert ActionLog(path).verify() == (True, None)


def test_r8_a_rewritten_and_rehashed_entry_is_caught_with_a_key(tmp_path):
    log = ActionLog(key="secret")
    log.record(_principal(), "x", "r1", Decision(True, "ok"))
    log.record(_principal(), "x", "r2", Decision(True, "ok"))
    log.entries[0]["allowed"] = False
    # attacker without the key re-computes a plain sha256 chain
    import hashlib
    prev = "0" * 64
    for e in log.entries:
        e["prev_hash"] = prev
        body = {k: v for k, v in e.items() if k != "hash"}
        e["hash"] = hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()
        prev = e["hash"]
    assert log.verify()[0] is False


def test_r8_truncating_the_tail_is_caught_against_an_anchored_head():
    log = ActionLog(key="k")
    log.record(_principal(), "x", "r1", Decision(True, "ok"))
    log.record(_principal(), "x", "r2", Decision(True, "ok"))
    anchor = log.head()
    log.entries.pop()
    assert log.verify()[0] is True                    # the chain alone cannot see it...
    assert log.verify(expected_head=anchor)[0] is False   # ...an anchored head can


def test_r8_tampered_file_refuses_to_load(tmp_path):
    path = tmp_path / "audit.jsonl"
    log = ActionLog(path, key="k")
    log.record(_principal(), "x", "r1", Decision(True, "ok"))
    path.write_text(path.read_text().replace('"allowed": true', '"allowed": false'))
    with pytest.raises(AuditIntegrityError):
        ActionLog(path, key="k")


def test_r8_concurrent_writers_keep_a_valid_chain():
    import threading
    log = ActionLog()
    ts = [threading.Thread(target=lambda: [log.record(_principal(), "x", "r", Decision(True, "ok")) for _ in range(25)])
          for _ in range(8)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert len(log.entries) == 200 and log.verify() == (True, None)


def test_r8_backlog_survives_a_restart(tmp_path):
    path = tmp_path / "backlog.jsonl"
    b = FeedbackBacklog(path)
    for t in ("alpha one", "beta two", "gamma three"):
        b.add("unmapped_phrase", t)
    b2 = FeedbackBacklog(path)
    b2.add("unmapped_phrase", "delta four")
    assert len(path.read_text().splitlines()) == 4
    assert [i.id for i in FeedbackBacklog(path).items()] == ["FB-0001", "FB-0002", "FB-0003", "FB-0004"]


# ------------------------------------------------------------------ R9 receipts
def test_r9_every_audit_entry_exports_as_a_receipt(rt, who):
    rt.sparql.query(who("dr_rao"), 'SELECT ?n WHERE { ?p hc:name ?n . FILTER(?n != "x") } <tricky>')
    rt.sparql.query(who("dr_rao"), 'SELECT ?n WHERE { ?p hc:name ?n . FILTER(?n != "x") }')
    assert len(rt.audit.entries) == 2
    for e in rt.audit.entries:
        assert "prov:Activity" in rt.receipts.receipt_turtle(e, rt.ontology.version)


# ----------------------------------------------------------------- R10-R13 facts
def test_r10_birth_year_bound_moves_with_the_calendar(rt):
    with freeze_time("2027-02-01"):
        _, rep = ingest_one(rt, record(dob="2027-01-05"))
        assert rep.accepted == ["P0100"]
        _, rep = ingest_one(rt, record(dob="2028-01-05"))
        assert rep.quarantined and any("future" in r for r in rep.quarantined[0].reasons)


def test_r10_current_and_far_future_years(rt):
    from datetime import date
    _, rep = ingest_one(rt, record(dob=f"{date.today().year}-01-01"))
    assert rep.accepted
    _, rep = ingest_one(rt, record(dob="2099-01-01"))
    assert rep.quarantined


@pytest.mark.parametrize("labs", [
    [{"test": "eGFR", "value": 70, "unit": "mL/min/1.73m2"}],                            # no date
    [{"test": "eGFR", "value": "NaN", "unit": "mL/min/1.73m2", "date": "2026-01-01"}],
    [{"test": "eGFR", "value": 70, "unit": "mL/min/1.73m2", "date": "not-a-date"}],
    [{"test": "eGFR", "value": 70, "unit": "mL/min/1.73m2", "date": "2026-01-01"}, "garbage"],
])
def test_r11_one_bad_lab_quarantines_the_record_not_the_batch(rt, labs):
    good = record(mrn="P0101")
    _, rep = ingest([record(labs=labs), good], rt.ontology, rt.shacl_gate)
    assert "P0101" in rep.accepted and any(q.record_id == "P0100" for q in rep.quarantined)


def test_r11_missing_mrn_is_quarantined(rt):
    _, rep = ingest([record(mrn=""), record(mrn="P0102")], rt.ontology, rt.shacl_gate)
    assert rep.accepted == ["P0102"] and rep.quarantined


def test_r12_duplicate_mrn_is_quarantined_not_merged(rt):
    before = rt.facts.care_team("P0001")
    _, rep = ingest([record(mrn="P0001", care_team=["res_lee"])], rt.ontology, rt.shacl_gate, store=rt.facts)
    assert rep.quarantined and rep.quarantined[0].stage == "duplicate"
    assert rt.facts.care_team("P0001") == before and "res_lee" not in rt.facts.care_team("P0001")


def test_r12_duplicates_inside_one_batch(rt):
    _, rep = ingest([record(), record(care_team=["res_lee"])], rt.ontology, rt.shacl_gate)
    assert rep.accepted == ["P0100"] and len(rep.quarantined) == 1


def test_r13_parent_code_matches_are_visible_not_silent(rt):
    store, rep = ingest_one(rt, record(dx_codes=["E11.999"]))
    assert rep.accepted and any("E11.999" in w and "parent" in w for w in rep.warnings)


def test_r13_strict_mode_quarantines_parent_only_matches(rt):
    _, rep = ingest_one(rt, record(dx_codes=["E11.999"]), strict_codes=True)
    assert rep.quarantined and not rep.accepted


def test_r13_exact_codes_do_not_warn(rt):
    _, rep = ingest_one(rt, record(dx_codes=["I10"]))
    assert rep.accepted and not rep.warnings


def test_r13_implausible_egfr_is_quarantined(rt):
    labs = [{"test": "eGFR", "value": 99999, "unit": "kg", "date": "2026-01-01"}]
    _, rep = ingest_one(rt, record(labs=labs))
    reasons = " ".join(rep.quarantined[0].reasons)
    assert "plausible range" in reasons and "expected unit" in reasons


# -------------------------------------------------------------- R14 governance
@pytest.mark.parametrize("approver", ["x", "AI-agent", "  ", "steward.jane "])
def test_r14_only_listed_stewards_can_release(rt, approver):
    cs = ChangeSet("syn").add_alt_label("hc:Diabetes", "sugar sickness")
    with pytest.raises(PermissionError):
        rt.authoring.release(rt.ontology, cs, approved_by=approver)
    assert rt.registry.current.version == "1.2.0"


def test_r14_author_cannot_approve_their_own_change(rt):
    cs = ChangeSet("syn", author="steward.jane").add_alt_label("hc:Diabetes", "sugar sickness")
    with pytest.raises(PermissionError):
        rt.authoring.release(rt.ontology, cs, approved_by="steward.jane")
    assert rt.authoring.release(rt.ontology, cs, approved_by="steward.omar").ok


def test_r14_release_decisions_are_audited(rt):
    cs = ChangeSet("syn").add_alt_label("hc:Diabetes", "sugar sickness")
    with pytest.raises(PermissionError):
        rt.authoring.release(rt.ontology, cs, approved_by="AI-agent")
    rt.authoring.release(rt.ontology, cs, approved_by="steward.jane")
    log = rt.audit.find("release_ontology")
    assert [e["allowed"] for e in log] == [False, True] and log[1]["user"] == "steward.jane"


def test_r14a_upgrade_requires_the_pinned_release(rt):
    from openagi_lab.meaning.ontology import Ontology
    unpinned = Ontology(rt.ontology.graph.__class__())
    with pytest.raises(OntologyUpgradeError):
        rt.upgrade_ontology(unpinned)
    from rdflib import Literal
    from rdflib.namespace import SKOS

    from openagi_lab.meaning.authoring import copy_graph
    from openagi_lab.ns import HC
    g = copy_graph(rt.ontology.graph)
    g.add((HC.Diabetes, SKOS.altLabel, Literal("sneaky", lang="en")))
    with pytest.raises(OntologyUpgradeError):
        rt.upgrade_ontology(Ontology(g))                       # never released through authoring


def test_r14a_upgrade_rebuilds_inferred_facts(rt):
    cs = ChangeSet("broader").add_concept("Prediabetes", "Condition", "Prediabetes", broader="hc:Diabetes",
                                          security_label="public")
    report = rt.authoring.release(rt.ontology, cs, approved_by="steward.jane")
    rt.upgrade_ontology(report.ontology)
    assert rt.ontology.version == report.ontology.version and rt.facts.inferred


def test_r14b_a_fourth_sense_of_an_ambiguous_label_warns(rt):
    cs = ChangeSet("ms").add_concept("MyastheniaSyndrome", "Condition", "Myasthenic syndrome", ["MS"],
                                     security_label="public")
    report = rt.authoring.release(rt.ontology, cs, approved_by="steward.jane")
    assert any("'ms'" in w and "gained a sense" in w for w in report.warnings), report.warnings


# ------------------------------------------------------------------ R15 imports
def test_r15_runtime_imports_without_any_vendor_sdk():
    code = textwrap.dedent("""
        import sys
        for m in ("claude_agent_sdk", "agents", "openai", "google", "strands"):
            sys.modules[m] = None                      # make any import of them fail
        from openagi_lab.runtime import Runtime
        rt = Runtime.build()
        from openagi_lab.agent import get_agent_factory
        try:
            get_agent_factory("openai")
        except ImportError as e:
            assert "[openai]" in str(e), e
        else:
            raise SystemExit("expected ImportError")
        print("ok", rt.ontology.version)
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0 and "ok" in out.stdout, out.stderr


# -------------------------------------------------------------------- R18 input
def test_r18_a_query_the_tokenizer_cannot_read_is_not_silently_dropped(rt, who):
    rt.pipeline.run("मधुमेह के लक्षण क्या हैं", who("dr_rao"))
    items = rt.backlog.items("unmapped_phrase")
    assert any("मधुमेह" in i.text for i in items)


def test_r18_oversized_sparql_is_refused(rt, who):
    out = rt.sparql.query(who("dr_rao"), "SELECT ?s WHERE { ?s ?p ?o } # " + "x" * 5000)
    assert not out["allowed"]
