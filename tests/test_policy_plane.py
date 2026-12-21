
from openagi_lab.policy.service import Principal


def test_physician_needs_care_relationship(rt, who):
    rao = who("dr_rao")
    assert rt.policy.authorize(rao, "read_patient", {"dr_rao"}).allowed
    d = rt.policy.authorize(rao, "read_patient", {"dr_chen"})
    assert not d.allowed and d.rule == "abac.care_relationship"


def test_rbac_blocks_actions_outside_role(rt, who):
    assert rt.policy.authorize(who("nurse_kim"), "order_lab_test", {"nurse_kim"}).rule == "rbac.action"
    assert rt.policy.authorize(who("visitor"), "read_patient", {"visitor"}).rule == "rbac.action"


def test_abac_purpose_must_match_role(rt):
    d = rt.policy.authorize(Principal("res_lee", "researcher", "treatment"), "read_knowledge")
    assert not d.allowed and d.rule == "abac.purpose"


def test_unknown_role_is_denied(rt):
    assert not rt.policy.authorize(Principal("x", "wizard", "treatment"), "read_knowledge").allowed


def test_semantic_label_clearance(rt, who):
    assert rt.policy.concept_allowed(who("dr_rao"), "hc:Depression")
    assert not rt.policy.concept_allowed(who("nurse_kim"), "hc:Depression")
    assert not rt.policy.concept_allowed(who("res_lee"), "hc:HIVInfection")
    assert rt.policy.concept_allowed(who("res_lee"), "hc:Diabetes")


def test_min_cell_size_suppression(rt, who):
    assert rt.policy.suppress(1, who("res_lee")) == "<2"
    assert rt.policy.suppress(0, who("res_lee")) == 0
    assert rt.policy.suppress(3, who("res_lee")) == 3
    assert rt.policy.suppress(3, who("visitor")) == "<5"


def test_action_log_is_hash_chained_and_tamper_evident(rt, who):
    rt.patients.summary(who("dr_rao"), "P0001")
    rt.patients.summary(who("dr_chen"), "P0001")        # denied, still logged
    assert len(rt.audit.entries) == 2
    assert rt.audit.verify() == (True, None)
    rt.audit.entries[0]["allowed"] = False               # attacker edits history
    ok, idx = rt.audit.verify()
    assert not ok and idx == 0


def test_denials_are_logged_too(rt, who):
    rt.patients.summary(who("dr_chen"), "P0002")
    assert rt.audit.find("read_patient", allowed=False)


def test_prov_receipt_is_valid_rdf_with_decision_and_hash(rt, who):
    rt.patients.summary(who("dr_rao"), "P0001")
    ttl = rt.receipts.receipt_turtle(rt.audit.entries[0], rt.ontology.version)
    assert "prov:Activity" in ttl and "allow" in ttl and rt.audit.entries[0]["hash"] in ttl
