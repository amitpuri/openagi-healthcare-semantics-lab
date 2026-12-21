from rdflib.namespace import PROV

from openagi_lab.ns import DATA, HC


def test_good_records_are_accepted_and_bad_ones_quarantined(rt):
    assert rt.ingest_report.accepted == ["P0001", "P0002", "P0003", "P0004", "P0005", "P0006"]
    assert {q.record_id: q.stage for q in rt.ingest_report.quarantined} == {
        "P0007": "shacl", "P0008": "mapping", "P9": "shacl"}


def test_shacl_gate_reasons_are_specific(rt):
    q = {x.record_id: x.reasons for x in rt.ingest_report.quarantined}
    assert any("birthYear" in r for r in q["P0007"])
    assert any("HbA1c must be between" in r for r in q["P0007"])
    assert any("patientId" in r for r in q["P9"])


def test_unmapped_codes_are_quarantined_never_guessed(rt):
    reasons = [x.reasons for x in rt.ingest_report.quarantined if x.record_id == "P0008"][0]
    assert "unmapped icd10 code: Z99.99X" in reasons
    assert "unmapped medication: Quantumcillin 5mg" in reasons
    assert rt.facts.patient_node("P0008") is None


def test_quarantine_feeds_the_backlog(rt):
    kinds = {i.kind for i in rt.backlog.items()}
    assert {"unmapped_code", "quarantined_record"} <= kinds


def test_dose_stripping_and_brand_names_map_to_concepts(rt):
    meds = set(rt.facts.asserted.objects(DATA["patient/P0001"], HC.prescribed))
    assert meds == {HC.Metformin, HC.Lisinopril}       # "Glucophage 500mg", "Zestril 10mg"


def test_audit_stamps_carry_ontology_version(rt):
    node = DATA["patient/P0001"]
    assert str(rt.facts.asserted.value(node, HC.ontologyVersion)) == "1.2.0"
    assert rt.facts.asserted.value(node, PROV.generatedAtTime) is not None
    assert rt.facts.asserted.value(node, PROV.wasGeneratedBy) is not None


def test_materializer_infers_broader_concepts_separately(rt):
    node = DATA["patient/P0001"]
    assert (node, HC.hasCondition, HC.Diabetes) in rt.facts.inferred
    assert (node, HC.hasCondition, HC.Diabetes) not in rt.facts.asserted


def test_counts_use_narrower_closure(rt):
    o = rt.ontology
    assert rt.facts.count_patients_with(o.narrower_closure(HC.Diabetes)) == 3     # P0001, P0002, P0005
    assert rt.facts.count_patients_with({HC.Type2Diabetes}, include_inferred=False) == 2
