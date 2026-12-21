"""Agent Plane services: SPARQL gateway, patient service, plan validation, action layer."""
from __future__ import annotations

import itertools
import re
import secrets
from dataclasses import dataclass, field

from rdflib import BNode, Literal, URIRef, Variable
from rdflib.paths import NegatedPath, Path
from rdflib.plugins.sparql import prepareQuery
from rdflib.plugins.sparql.parserutils import CompValue

from ..facts.store import FactStore
from ..meaning.ontology import Ontology
from ..ns import DATA, HC, PREFIXES, curie
from ..policy.audit import ActionLog
from ..policy.service import Decision, PolicyService, Principal
from ..policy.view import build_view

ROW_CAP = 100


# --------------------------------------------------------------------- SPARQL
MAX_QUERY_CHARS = 4000
_TERM = (URIRef, Variable, Literal, BNode)
_TOP_CHAIN = {"Project", "Distinct", "Reduced", "Slice", "OrderBy", "Extend", "Filter"}


@dataclass
class _Scan:
    """What a parsed query touches: predicate IRIs, every IRI constant, and whether any predicate is a wildcard."""
    preds: set = field(default_factory=set)
    iris: set = field(default_factory=set)
    wildcard: bool = False


def _scan_path(path: Path, scan: _Scan) -> None:
    if isinstance(path, NegatedPath):          # "anything except ..." is a wildcard predicate
        scan.wildcard = True
    for attr in ("args", "arg", "path"):
        sub = getattr(path, attr, None)
        for item in (sub if isinstance(sub, (list, tuple)) else [sub]):
            if isinstance(item, Path):
                _scan_path(item, scan)
            elif isinstance(item, URIRef):
                scan.preds.add(item)


def _is_triple(node) -> bool:
    return (isinstance(node, tuple) and len(node) == 3 and isinstance(node[0], _TERM)
            and isinstance(node[1], (URIRef, Variable, Path)) and isinstance(node[2], _TERM))


def _scan(node, scan: _Scan) -> None:
    if _is_triple(node):
        pred = node[1]
        if isinstance(pred, URIRef):
            scan.preds.add(pred)
        elif isinstance(pred, Variable):
            scan.wildcard = True
        else:
            _scan_path(pred, scan)
    if isinstance(node, URIRef):
        scan.iris.add(node)
    elif isinstance(node, Path):
        _scan_path(node, scan)
    elif isinstance(node, dict):
        for v in node.values():
            _scan(v, scan)
    elif isinstance(node, (list, tuple, set)):
        for x in node:
            _scan(x, scan)


def _vars_in(node) -> set:
    out: set = set()
    if isinstance(node, Variable):
        out.add(node)
    elif isinstance(node, dict):
        for v in node.values():
            out |= _vars_in(v)
    elif isinstance(node, (list, tuple, set)):
        for x in node:
            out |= _vars_in(x)
    return out


@dataclass
class _AggregatePlan:
    count_cols: list[int]            # projected columns that are a plain COUNT
    key_cols: list[int]              # projected columns that are GROUP BY keys


def _aggregate_plan(algebra, projected: list, strict: bool) -> tuple[_AggregatePlan | None, str | None]:
    """The top-level query must BE an aggregation; when `strict`, only COUNT and group keys may be projected."""
    cur, extends, having = algebra["p"], {}, False
    while isinstance(cur, CompValue) and cur.name in _TOP_CHAIN:
        if cur.name == "Extend":
            extends[cur["var"]] = cur["expr"]
        elif cur.name == "Filter":
            having = True
        cur = cur["p"]
    if not (isinstance(cur, CompValue) and cur.name == "AggregateJoin"):
        return None, ("this role may only run aggregate queries (COUNT with GROUP BY, or a single COUNT); "
                      "the top level of the query must be the aggregation")
    if not strict:
        return _AggregatePlan([], []), None
    if having:
        return None, "HAVING is not allowed for roles with small-cell suppression"
    aggs = {a["res"]: a for a in cur["A"]}
    group = cur["p"]
    group_vars = _vars_in(group["expr"]) if isinstance(group, CompValue) and group.name == "Group" else set()
    for a in aggs.values():
        if a.name == "Aggregate_Count":
            continue
        if a.name == "Aggregate_Sample" and _vars_in(a["vars"]) <= group_vars and group_vars:
            continue
        return None, "only COUNT aggregates and GROUP BY keys may be projected for roles with small-cell suppression"
    plan = _AggregatePlan([], [])
    for i, var in enumerate(projected):
        expr = extends.get(var)
        agg = aggs.get(expr) if isinstance(expr, Variable) else None
        if agg is not None and agg.name == "Aggregate_Count":
            plan.count_cols.append(i)
        elif agg is not None:
            plan.key_cols.append(i)
        else:
            return None, ("COUNT results must be projected directly (no arithmetic on them) and every other "
                          "projected variable must be a GROUP BY key")
    if not plan.count_cols:
        return None, "the query must project a COUNT so that small cells can be suppressed"
    return plan, None


class SparqlGateway:
    """Read-only, policy-checked SPARQL endpoint.

    Defence in depth: (1) a guard that rejects queries which name denied predicates (including inside property
    paths), unknown predicates, or withheld concepts, and (2) execution against a policy-filtered view of the
    graph, so anything the guard misses is still not there to be read. Small cells are suppressed in the result.
    Production deployments should prefer named, parameterised query templates over free-form SPARQL.
    """

    def __init__(self, facts: FactStore, policy: PolicyService, audit: ActionLog):
        self.facts, self.policy, self.audit = facts, policy, audit
        self._salt = secrets.token_bytes(16)

    def query(self, principal: Principal, sparql: str) -> dict:
        gate = self.policy.authorize(principal, "run_sparql")
        if not gate.allowed:
            self.audit.record(principal, "run_sparql", sparql[:200], gate)
            return {"allowed": False, "reason": gate.reason}
        pq, plan, denial = self._guard(principal, sparql)
        if denial:
            d = Decision(False, denial, "sparql.guard")
            self.audit.record(principal, "run_sparql", sparql[:200], d)
            return {"allowed": False, "reason": denial}
        view = build_view(self.facts, self.policy, principal, self._salt)
        projected = list(pq.algebra["PV"])
        rows = [list(r) for r in itertools.islice(view.query(pq), ROW_CAP + 1)]
        truncated = len(rows) > ROW_CAP
        rows = rows[:ROW_CAP]
        if any(isinstance(c, (URIRef, BNode)) and (isinstance(c, BNode) or str(c).startswith(str(DATA)))
               for r in rows for c in r):
            d = Decision(False, "result rows may not contain record identifiers", "sparql.identifiers")
            self.audit.record(principal, "run_sparql", sparql[:200], d)
            return {"allowed": False, "reason": d.reason}
        rows, suppressed = self._suppress(principal, rows, plan)
        self.audit.record(principal, "run_sparql", sparql[:200], gate, {"rows": len(rows), "suppressed_rows": suppressed})
        out = {"allowed": True, "vars": [str(v) for v in projected],
               "rows": [[("" if c is None else str(c)) for c in r] for r in rows], "truncated": truncated}
        if suppressed:
            out["suppressed_rows"] = suppressed
            out["note"] = f"{suppressed} row(s) with a count below {self.policy.min_cell_size(principal)} were suppressed"
        return out

    def _guard(self, principal: Principal, sparql: str):
        if len(sparql) > MAX_QUERY_CHARS:
            return None, None, f"query is longer than {MAX_QUERY_CHARS} characters"
        if re.search(r"\bSERVICE\b", sparql, re.I):
            return None, None, "SERVICE (federated) clauses are not allowed"
        try:
            pq = prepareQuery(sparql, initNs=PREFIXES)
        except Exception as exc:  # parse error, or UPDATE which is not a query
            return None, None, f"only valid read-only SELECT queries are accepted ({type(exc).__name__})"
        if pq.algebra.name != "SelectQuery":
            return None, None, "only SELECT queries are accepted"
        mode = self.policy.sparql_mode(principal)
        if mode == "none":
            return None, None, f"role '{principal.role}' has no SPARQL access"
        scan = _Scan()
        _scan(pq.algebra, scan)
        if self.policy.is_restricted(principal):
            if scan.wildcard:
                return None, None, "variable predicates are not allowed for restricted roles (nor are negated property paths)"
            hit = [curie(p) for p in scan.preds if p in self.policy.denied_predicates(principal)]
            if hit:
                return None, None, f"query touches predicates with denied semantic labels: {', '.join(sorted(hit))}"
            allowed = self.policy.allowed_predicates(principal) or set()
            unknown = [curie(p) for p in scan.preds if p not in allowed]
            if unknown:
                return None, None, f"predicates outside the allowed vocabulary for this role: {', '.join(sorted(unknown))}"
        onto = self.policy.ontology
        withheld = [curie(u) for u in scan.iris
                    if onto is not None and onto.has(u) and not self.policy.object_allowed(principal, u)]
        if withheld:
            return None, None, f"query references concepts withheld by semantic label policy: {', '.join(sorted(withheld))}"
        plan = None
        if mode == "aggregate_only":
            strict = self.policy.min_cell_size(principal) > 1
            plan, why = _aggregate_plan(pq.algebra, list(pq.algebra["PV"]), strict)
            if why:
                return None, None, why
            if not strict:
                plan = None
        return pq, plan, None

    def _suppress(self, principal: Principal, rows: list[list], plan: _AggregatePlan | None):
        k = self.policy.min_cell_size(principal)
        if plan is None or k <= 1:
            return rows, 0
        kept, dropped = [], 0
        for r in rows:
            counts = []
            for i in plan.count_cols:
                try:
                    counts.append(int(r[i]))
                except (TypeError, ValueError):
                    counts.append(0)
            small = any(0 < n < k for n in counts)
            if small and plan.key_cols:
                dropped += 1                      # a group with fewer than k members must not be shown at all
                continue
            kept.append([self.policy.suppress(counts[plan.count_cols.index(i)], principal)
                         if i in plan.count_cols else c for i, c in enumerate(r)])
        return kept, dropped


# --------------------------------------------------------------------- patients
class PatientService:
    def __init__(self, facts: FactStore, ontology: Ontology, policy: PolicyService, audit: ActionLog):
        self.facts, self.onto, self.policy, self.audit = facts, ontology, policy, audit

    def summary(self, principal: Principal, patient_id: str) -> dict:
        gate = self.policy.authorize(principal, "read_patient", self.facts.care_team(patient_id))
        self.audit.record(principal, "read_patient", patient_id, gate)
        if not gate.allowed:
            return {"allowed": False, "reason": gate.reason}
        g, node, o = self.facts.asserted, self.facts.patient_node(patient_id), self.onto
        if node is None:
            return {"allowed": False, "reason": "no active care relationship with this patient"}
        redactions, conditions, meds = [], [], []
        for c in sorted(g.objects(node, HC.hasCondition), key=str):
            if self.policy.object_allowed(principal, c):
                conditions.append({"concept": curie(c), "label": o.label(c)})
            else:
                redactions.append("1 condition withheld by semantic label policy")
        for m in sorted(g.objects(node, HC.prescribed), key=str):
            if self.policy.object_allowed(principal, m):
                meds.append({"concept": curie(m), "label": o.label(m)})
            else:
                redactions.append("1 medication withheld (its indication is restricted)")
        latest: dict[str, dict] = {}
        for obs in g.objects(node, HC.hasObservation):
            test = g.value(obs, HC.labTest)
            row = {"test": o.label(test), "value": float(g.value(obs, HC.value)),
                   "unit": str(g.value(obs, HC.unit)), "date": str(g.value(obs, HC.observedOn))}
            if str(test) not in latest or row["date"] > latest[str(test)]["date"]:
                latest[str(test)] = row
        out = {"allowed": True, "evidence_id": f"F-{patient_id}", "patient_id": patient_id,
               "birth_year": int(g.value(node, HC.birthYear)), "sex": str(g.value(node, HC.sex)),
               "conditions": conditions, "medications": meds,
               "latest_observations": sorted(latest.values(), key=lambda r: r["test"]),
               "redactions": sorted(set(redactions)), "ontology_version": o.version,
               "as_of": str(g.value(node, URIRef("http://www.w3.org/ns/prov#generatedAtTime")))}
        if self.policy.field_allowed(principal, "hc:name"):
            out["name"] = str(g.value(node, HC.name))
        return out


# ------------------------------------------------------------------- plans/acts
ACTION_SCHEMA = {
    "read_knowledge": ["query"],
    "read_aggregate": ["concept"],
    "read_patient": ["patient_id"],
    "run_sparql": ["query"],
    "order_lab_test": ["patient_id", "lab_test"],
}


@dataclass
class StepResult:
    index: int
    action: str
    ok: bool
    problems: list[str]


MAX_PLAN_STEPS = 20


class PlanValidator:
    """Grounding (plan checks): every step must be a known action, with governed concepts, and authorised."""

    def __init__(self, ontology: Ontology, policy: PolicyService, facts: FactStore, audit: ActionLog | None = None):
        self.onto, self.policy, self.facts, self.audit = ontology, policy, facts, audit

    def validate(self, principal: Principal, steps: list[dict], log: bool = True) -> list[StepResult]:
        """Check each step. With `log`, the outcome is written to the audit log: denials must leave a trace too.
        (ActionService passes log=False because it records its own, more specific entry.)"""
        if not isinstance(steps, list):
            results = [StepResult(0, "", False, ["steps must be a list of objects"])]
        elif len(steps) > MAX_PLAN_STEPS:
            results = [StepResult(0, "", False, [f"a plan may have at most {MAX_PLAN_STEPS} steps"])]
        else:
            results = [self._validate_step(principal, i, s) for i, s in enumerate(steps, 1)]
        if log and self.audit is not None:
            bad = [f"step {r.index} {r.action or '?'}: {'; '.join(r.problems)}" for r in results if not r.ok]
            self.audit.record(principal, "validate_plan", f"{len(results)} step(s)",
                              Decision(not bad, "; ".join(bad) or "allowed", "plan.validation"),
                              {"actions": [r.action for r in results]})
        return results

    def _validate_step(self, principal: Principal, i: int, step) -> StepResult:
        if not isinstance(step, dict):
            return StepResult(i, "", False, ["step must be an object with an 'action'"])
        action, problems = str(step.get("action", "")), []
        if action not in ACTION_SCHEMA:
            return StepResult(i, action, False, [f"unknown action '{action}'"])
        problems += [f"missing parameter '{p}'" for p in ACTION_SCHEMA[action] if not step.get(p)]
        for pname in ("concept", "lab_test"):
            ref = step.get(pname)
            if ref:
                if not isinstance(ref, str) or not self.onto.has(ref):
                    problems.append(f"{pname} '{ref}' is not a governed concept")
                elif pname == "lab_test" and self.onto.get(ref).facet != "LabTest":
                    problems.append(f"{ref} is a {self.onto.get(ref).facet}, not a LabTest")
                elif not self.policy.concept_allowed(principal, ref):
                    problems.append(f"{pname} '{ref}' is restricted for role '{principal.role}'")
        if not problems:
            pid = step.get("patient_id")
            team = self.facts.care_team(pid) if isinstance(pid, str) else None
            d = self.policy.authorize(principal, action, team)
            if not d.allowed:
                problems.append(d.reason)
        return StepResult(i, action, not problems, problems)


class ActionService:
    """Action Layer (simulated): validated, policy-gated, logged. No real orders are placed."""

    def __init__(self, validator: PlanValidator, audit: ActionLog):
        self.validator, self.audit, self._seq = validator, audit, itertools.count(1)

    def order_lab_test(self, principal: Principal, patient_id: str, lab_test: str) -> dict:
        step = {"action": "order_lab_test", "patient_id": patient_id, "lab_test": lab_test}
        res = self.validator.validate(principal, [step], log=False)[0]
        if not res.ok:
            self.audit.record(principal, "order_lab_test", f"{patient_id}:{lab_test}",
                              Decision(False, "; ".join(res.problems), "plan.validation"))
            return {"executed": False, "problems": res.problems}
        order_id = f"ORD-{next(self._seq):04d}"
        self.audit.record(principal, "order_lab_test", f"{patient_id}:{lab_test}", Decision(True, "allowed", "plan.validation"),
                          {"order_id": order_id})
        return {"executed": True, "order_id": order_id, "status": "SIMULATED - pending clinician signature",
                "patient_id": patient_id, "lab_test": lab_test}
