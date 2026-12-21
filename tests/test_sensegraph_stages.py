import pytest

from openagi_lab.ns import HC
from openagi_lab.sensegraph.confidence import ConfidencePolicy, State
from openagi_lab.sensegraph.expansion import BoundedExpander
from openagi_lab.sensegraph.normalize import normalize
from openagi_lab.sensegraph.resolver import ConceptResolver
from openagi_lab.textutil import HashingEmbedder, cosine


# ---- stage 1
def test_normalize_unicode_punctuation_case_and_lemmas():
    nq = normalize("  Patients’ HbA1c  levels??!! Café ")
    assert nq.tokens == ["patients", "hba1c", "levels", "cafe"]
    assert nq.lemmas == ["patient", "hba1c", "level", "cafe"]
    assert "??" not in nq.cleaned


def test_lemmatizer_protects_diabetes():
    assert normalize("diabetes").lemmas == ["diabetes"]


# ---- stage 2
@pytest.fixture
def resolver(rt):
    return ConceptResolver(rt.ontology)


def test_exact_and_synonym_scores(resolver):
    m = {x.text: x for x in resolver.resolve(normalize("asthma and T2DM")).mentions}
    assert m["asthma"].best.method == "exact" and m["asthma"].best.score == 1.0
    assert m["t2dm"].best.method == "synonym" and m["t2dm"].best.score == 0.95


def test_longest_span_wins(resolver):
    mentions = resolver.resolve(normalize("high blood pressure")).mentions
    assert len(mentions) == 1 and mentions[0].best.uri == HC.Hypertension      # not BloodPressure


def test_fuzzy_and_unmapped(resolver):
    r = resolver.resolve(normalize("haemoglobin a1c and quantum sugar sickness"))
    assert any("sugar sickness" in u for u in r.unmapped)
    assert {m.best.uri for m in r.mentions} == {HC.HbA1c}


def test_ambiguous_abbreviation_returns_all_candidates(resolver):
    (m,) = resolver.resolve(normalize("MS")).mentions
    assert len(m.candidates) == 3 and len({c.score for c in m.candidates}) == 1


def test_hashing_embedder_is_deterministic_and_similar_for_typos():
    e = HashingEmbedder()
    assert e.embed("diabetes") == e.embed("diabetes")
    assert cosine(e.embed("hypertension"), e.embed("hypertention")) > 0.6
    assert cosine(e.embed("hypertension"), e.embed("asthma")) < 0.2


# ---- stage 3
def test_confidence_tristate(rt, resolver):
    pol = ConfidencePolicy(rt.ontology)
    state = lambda q: pol.decide(resolver.resolve(normalize(q)).mentions[0]).state
    assert state("metformin") is State.AUTO
    assert state("high blod pressure") is State.ASSUME
    assert state("MS") is State.ASK


def test_ask_question_lists_options_with_facets(rt, resolver):
    d = ConfidencePolicy(rt.ontology).decide(resolver.resolve(normalize("MS")).mentions[0])
    assert "Multiple sclerosis" in d.question and "Mitral stenosis" in d.question and "Morphine sulfate" in d.question
    assert "[Medication]" in d.question


# ---- stage 4
def test_expansion_never_exceeds_two_hops_and_rejects_bad_caps(rt):
    with pytest.raises(ValueError):
        BoundedExpander(rt.ontology, max_hops=3)
    ex = BoundedExpander(rt.ontology).expand([HC.HbA1c])
    assert ex and all(x.hops <= 2 for x in ex)


def test_expansion_only_follows_whitelisted_paths(rt):
    ex = {x.uri: x for x in BoundedExpander(rt.ontology).expand([HC.Type2Diabetes])}
    assert HC.Metformin in ex and ex[HC.Metformin].predicates == ("treatedBy",)
    assert HC.Type1Diabetes not in ex        # broader -> narrower (sibling hop) is NOT a whitelisted path


def test_expansion_paths_are_explicit(rt):
    ex = {x.uri: x for x in BoundedExpander(rt.ontology).expand([HC.HbA1c])}
    assert ex[HC.Metformin].predicates == ("monitors", "treatedBy")
    assert [n for _, n in ex[HC.Metformin].path] == [HC.Type2Diabetes, HC.Metformin]


# ---- stage 5
def test_empty_scope_returns_nothing_not_the_whole_corpus(rt):
    chunks, _ = rt.pipeline.retriever.retrieve(normalize("anything"), set(), lambda _l: True)
    assert chunks == []


def test_graph_boundary_filters_before_ranking(rt, who):
    res = rt.pipeline.run("metformin", who("dr_rao"))
    for s in res.retrieved:
        assert set(s.chunk.concepts) & ({HC.Metformin} | {x.uri for x in res.expansions})


# ---- stage 6
def test_package_carries_provenance_and_version(rt, who):
    pkg = rt.pipeline.run("HbA1c target in type 2 diabetes", who("dr_rao")).package
    prompt = pkg.to_prompt()
    assert 'ontology_version="1.2.0"' in prompt and "generated_at=" in prompt
    assert {"C-001"} <= pkg.evidence_ids
    assert "prov:wasGeneratedBy" in pkg.prov_graph().serialize(format="turtle")


def test_token_budget_drops_least_important_items_first(rt, who):
    rt.pipeline.packager.budget = 330
    pkg = rt.pipeline.run("HbA1c target in type 2 diabetes", who("dr_rao")).package
    assert pkg.used_tokens <= 330 and pkg.dropped
    assert any(i.kind == "concept" for i in pkg.items)       # priority-0 concept facts are never dropped
