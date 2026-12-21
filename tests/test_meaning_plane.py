import pytest

from openagi_lab.meaning.authoring import ChangeError, ChangeSet
from openagi_lab.ns import HC


def test_ontology_loads_with_version_and_facets(rt):
    o = rt.ontology
    assert o.version == "1.2.0"
    assert len(o.concepts) >= 20
    assert o.get("hc:Metformin").facet == "Medication"
    assert o.get("hc:HbA1c").facet == "LabTest"
    assert o.get("hc:Depression").security_label == "sensitive-mental-health"


def test_ambiguous_labels_are_modelled_not_hidden(rt):
    hits = rt.ontology.find_by_label("MS")
    assert {str(u).split("#")[-1] for u in hits} == {"MultipleSclerosis", "MitralStenosis", "MorphineSulfate"}
    assert len(rt.ontology.find_by_label("PT")) == 2


def test_code_lookup_falls_back_to_parent_code(rt):
    assert rt.ontology.lookup_code("icd10", "E11.65") == HC.Type2Diabetes
    assert rt.ontology.lookup_code("icd10", "Z99.99X") is None


def test_hierarchy_helpers(rt):
    o = rt.ontology
    assert HC.Diabetes in o.ancestors(HC.Type2Diabetes)
    assert {HC.Type1Diabetes, HC.Type2Diabetes, HC.Diabetes} <= o.narrower_closure(HC.Diabetes)


def test_registry_pin_and_verify_detects_drift(rt):
    assert rt.registry.verify(rt.ontology)
    rt.ontology.graph.add((HC.Diabetes, HC.securityLabel, __import__("rdflib").Literal("tampered")))
    assert not rt.registry.verify(rt.ontology)


def test_release_requires_a_named_human_approver(rt):
    cs = ChangeSet("add synonym").add_alt_label("hc:Diabetes", "sugar sickness")
    with pytest.raises(PermissionError):
        rt.authoring.release(rt.ontology, cs, approved_by="")


def test_release_bumps_version_and_pins(rt):
    cs = ChangeSet("add synonym").add_alt_label("hc:Diabetes", "sugar sickness")
    report = rt.authoring.release(rt.ontology, cs, approved_by="steward.jane")
    assert report.ok and report.ontology.version == "1.3.0"
    assert rt.registry.current.version == "1.3.0"
    assert rt.ontology.version == "1.2.0"        # base is untouched until the runtime adopts the release


def test_regression_gate_blocks_a_change_that_breaks_existing_behaviour(rt):
    # Making 't2dm' also mean Type 1 would turn Q02 from AUTO into ASK -> release must be refused.
    cs = ChangeSet("bad synonym").add_alt_label("hc:Type1Diabetes", "T2DM")
    report = rt.authoring.release(rt.ontology, cs, approved_by="steward.jane")
    assert not report.ok
    assert "Q02" in report.regression_failures
    assert rt.registry.current.version == "1.2.0"


def test_add_concept_and_validation_errors(rt):
    cs = ChangeSet("new concept").add_concept("Gout", "Condition", "Gout", ["podagra"], "Crystal arthritis.",
                                                 security_label="public")
    report = rt.authoring.release(rt.ontology, cs, approved_by="steward.jane")
    assert report.ok and report.ontology.has("hc:Gout")
    with pytest.raises(ChangeError):
        rt.authoring.release(rt.ontology, ChangeSet("bad").add_alt_label("hc:Nope", "x"), approved_by="steward.jane")
