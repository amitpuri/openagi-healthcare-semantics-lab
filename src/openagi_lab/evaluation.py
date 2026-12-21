"""Golden-case evaluation harness (offline, deterministic)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .meaning.ontology import Ontology
from .ns import curie
from .sensegraph.confidence import ConfidencePolicy
from .sensegraph.normalize import normalize
from .sensegraph.resolver import ConceptResolver

DATA = Path(__file__).parent / "data"


def load_cases(path: Path | None = None) -> list[dict]:
    return json.loads((path or DATA / "eval" / "test_queries.json").read_text())["cases"]


def resolution_failures(ontology: Ontology, cases: list[dict]) -> list[str]:
    """Used by the Meaning Plane as its regression gate before releasing a new ontology version."""
    resolver, policy = ConceptResolver(ontology), ConfidencePolicy(ontology)
    failed = []
    for c in cases:
        exp = c["expect"]
        if "states" not in exp:
            continue
        nq = normalize(c["query"])
        decisions = {d.mention.text.lower(): d for d in (policy.decide(m) for m in resolver.resolve(nq).mentions)}
        for text, state in exp["states"].items():
            d = decisions.get(text.lower())
            if d is None or d.state.value != state or (exp.get("resolved") and state != "ask"
                                                       and curie(d.chosen) not in exp["resolved"]):
                failed.append(c["id"])
                break
    return failed


@dataclass
class CaseResult:
    id: str
    passed: bool
    problems: list[str] = field(default_factory=list)


def run_case(runtime, case: dict) -> CaseResult:
    principal = runtime.policy.principal(case.get("user", "dr_rao"))
    res = runtime.pipeline.run(case["query"], principal, case.get("clarifications"))
    e, problems = case["expect"], []
    got_curies = set(res.resolved_curies)
    for r in e.get("resolved", []):
        if r not in got_curies:
            problems.append(f"expected resolved {r}, got {sorted(got_curies)}")
    for text, state in e.get("states", {}).items():
        d = res.decision_for(text)
        if d is None or d.state.value != state:
            problems.append(f"state for {text!r}: expected {state}, got {d.state.value if d else 'missing'}")
    exp_curies = {curie(x.uri) for x in res.expansions}
    for x in e.get("expanded_includes", []):
        if x not in exp_curies:
            problems.append(f"expected expansion to include {x}")
    if "max_hops" in e and any(x.hops > e["max_hops"] for x in res.expansions):
        problems.append("expansion exceeded max_hops")
    ids = [s.chunk.id for s in res.retrieved]
    if "top_chunk" in e and (not ids or ids[0] != e["top_chunk"]):
        problems.append(f"top chunk expected {e['top_chunk']}, got {ids[:3]}")
    for cid in e.get("must_not_include_chunks", []):
        if cid in ids:
            problems.append(f"chunk {cid} must not be retrieved")
    if "unmapped" in e and res.resolution.unmapped != e["unmapped"]:
        problems.append(f"unmapped expected {e['unmapped']}, got {res.resolution.unmapped}")
    if e.get("clarification_needed") and not res.package.clarifications:
        problems.append("expected a clarification question")
    if e.get("no_retrieval") and ids:
        problems.append(f"expected empty retrieval, got {ids}")
    if e.get("withheld") and not res.package.withheld:
        problems.append("expected something withheld by policy")
    return CaseResult(case["id"], not problems, problems)


def run_suite(runtime, cases: list[dict] | None = None) -> list[CaseResult]:
    return [run_case(runtime, c) for c in (cases or load_cases())]
