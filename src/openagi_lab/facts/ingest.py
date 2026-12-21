"""Facts Plane: Mapping & Ingestion, SHACL gates, audit stamps, materializer."""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

from pyshacl import validate
from rdflib import Graph, Literal
from rdflib.namespace import PROV, RDF, SH, XSD

from ..feedback.backlog import FeedbackBacklog
from ..meaning.ontology import Ontology
from ..ns import DATA, HC, curie
from .store import FactStore, QuarantineItem

_DOSE = re.compile(r"\s+\d+(\.\d+)?\s*(mg|mcg|g|ml|units?)\b.*$", re.I)
_SEX = {"f": "female", "m": "male", "o": "other"}


@dataclass
class IngestReport:
    run_id: str
    accepted: list[str] = field(default_factory=list)
    quarantined: list[QuarantineItem] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)      # accepted, but a reviewer should look (e.g. parent-code match)


class MappingService:
    """Maps raw EHR records to governed concepts. Unknown codes/names are reported, never guessed.

    A code that is only matched through its parent (E11.999 -> E11) is accepted but reported in `warnings`
    and stamped on the patient (hc:codeMappedViaParent); with `strict_codes` it is quarantined instead.
    """

    def __init__(self, ontology: Ontology, strict_codes: bool = False):
        self.onto, self.strict_codes = ontology, strict_codes
        self.warnings: list[str] = []          # of the record most recently mapped

    def map_record(self, rec: dict) -> tuple[Graph, list[str]]:
        self.warnings = []
        o, issues, g = self.onto, [], Graph()
        pid = str(rec.get("mrn", "") or "")
        if not pid:
            return g, ["mrn: missing"]
        p = DATA[f"patient/{pid}"]
        g.add((p, RDF.type, HC.Patient))
        g.add((p, HC.patientId, Literal(pid)))
        if rec.get("full_name"):
            g.add((p, HC.name, Literal(rec["full_name"])))
        try:
            g.add((p, HC.birthYear, Literal(int(str(rec["dob"])[:4]), datatype=XSD.integer)))
        except (KeyError, ValueError):
            issues.append("dob: cannot parse birth year")
        g.add((p, HC.sex, Literal(_SEX.get(str(rec.get("gender", "")).lower()[:1], "unknown"))))
        for member in rec.get("care_team", []):
            g.add((p, HC.careTeamMember, Literal(member)))
        for code in rec.get("dx_codes", []):
            uri, matched = o.lookup_code_match("icd10", code)
            if uri is None:
                issues.append(f"unmapped icd10 code: {code}")
            elif matched != str(code).strip().upper():
                note = f"icd10 code {code} is not in the vocabulary; mapped via parent {matched} to {curie(uri)}"
                if self.strict_codes:
                    issues.append(f"unmapped icd10 code: {code} (only its parent {matched} is known)")
                else:
                    self.warnings.append(f"{rec.get('mrn')}: {note}")
                    g.add((p, HC.hasCondition, uri))
                    g.add((p, HC.codeMappedViaParent, Literal(f"{code}->{curie(uri)}")))
            else:
                g.add((p, HC.hasCondition, uri))
        for rx in rec.get("rx", []):
            name = _DOSE.sub("", rx).strip()
            hits = o.find_by_label(name, facet="Medication")
            if len(hits) == 1:
                g.add((p, HC.prescribed, hits[0]))
            else:
                issues.append(f"unmapped medication: {rx}")
        for i, lab in enumerate(rec.get("labs", []), 1):
            hits = o.find_by_label(lab.get("test", ""), facet="LabTest")
            if len(hits) != 1:
                issues.append(f"unmapped lab test: {lab.get('test')}")
                continue
            obs = DATA[f"observation/{pid}-{i}"]
            g.add((p, HC.hasObservation, obs))
            g.add((obs, RDF.type, HC.Observation))
            g.add((obs, HC.labTest, hits[0]))
            try:
                value = Decimal(str(lab["value"]))
                if not value.is_finite():
                    raise InvalidOperation
                g.add((obs, HC.value, Literal(value, datatype=XSD.decimal)))
            except (KeyError, InvalidOperation):
                issues.append(f"lab value invalid for {lab.get('test')}")
            if lab.get("unit"):
                g.add((obs, HC.unit, Literal(lab["unit"])))
            try:
                g.add((obs, HC.observedOn, Literal(date.fromisoformat(str(lab["date"])), datatype=XSD.date)))
            except (KeyError, ValueError):
                issues.append(f"lab date missing or invalid for {lab.get('test')}")
        return g, issues


class ShaclGate:
    def __init__(self, shapes_path: str | Path):
        self.shapes = Graph().parse(str(shapes_path), format="turtle")

    def check(self, data: Graph, ontology: Ontology) -> list[str]:
        merged = Graph()
        for t in data:
            merged.add(t)
        merged += ontology.graph
        conforms, rg, _ = validate(merged, shacl_graph=self.shapes, inference="none")
        if conforms:
            return []
        out = []
        for r in rg.subjects(RDF.type, SH.ValidationResult):
            path, msg = rg.value(r, SH.resultPath), rg.value(r, SH.resultMessage)
            out.append(f"{curie(path) if path else 'node'}: {msg}")
        return sorted(set(out))


def materialize(store: FactStore, ontology: Ontology) -> int:
    """Materializer: add inferred triples (broader concepts) to a separate graph."""
    store.inferred.remove((None, None, None))
    n = 0
    for pred in (HC.hasCondition, HC.prescribed):
        for s, o in list(store.asserted.subject_objects(pred)):
            for anc in ontology.ancestors(o):
                if (s, pred, anc) not in store.asserted:
                    store.inferred.add((s, pred, anc)); n += 1
    return n


def ingest(records: list[dict], ontology: Ontology, gate: ShaclGate, store: FactStore | None = None,
           backlog: FeedbackBacklog | None = None, source_system: str = "ehr",
           strict_codes: bool = False) -> tuple[FactStore, IngestReport]:
    store = store or FactStore()
    mapper = MappingService(ontology, strict_codes=strict_codes)
    report = IngestReport(run_id=uuid.uuid4().hex[:8])
    seen: set[str] = set()
    run_iri = DATA[f"run/{report.run_id}"]
    stamp = Literal(datetime.now(timezone.utc).isoformat(timespec="seconds"), datatype=XSD.dateTime)
    for rec in records:
        rid = str(rec.get("mrn", "?") or "?")
        if rid in seen or store.patient_node(rid) is not None:
            # A second record under an existing MRN is a conflict to resolve by a human, never a silent merge:
            # merging would let it add care-team members, which drive who may read and order for the patient.
            issues = [f"duplicate MRN {rid}: a record with this MRN was already ingested; conflicts are quarantined, not merged"]
            item = QuarantineItem(rid, "duplicate", issues, rec)
            store.quarantine.append(item); report.quarantined.append(item)
            if backlog:
                backlog.add("quarantined_record", f"{rid}: {issues[0]}", {"record": rid})
            continue
        seen.add(rid)
        try:
            g, issues = mapper.map_record(rec)
        except Exception as exc:                     # one malformed record must never abort the batch
            g, issues = Graph(), [f"unexpected mapping error: {type(exc).__name__}: {exc}"]
        if issues:
            item = QuarantineItem(rid, "mapping", issues, rec)
            store.quarantine.append(item); report.quarantined.append(item)
            if backlog:
                for msg in issues:
                    kind = "unmapped_code" if msg.startswith("unmapped") else "quarantined_record"
                    backlog.add(kind, msg, {"record": rid})
            continue
        problems = gate.check(g, ontology)
        if problems:
            item = QuarantineItem(rid, "shacl", problems, rec)
            store.quarantine.append(item); report.quarantined.append(item)
            if backlog:
                for msg in problems:
                    backlog.add("quarantined_record", f"{rid}: {msg}", {"record": rid})
            continue
        node = DATA[f"patient/{rid}"]
        g.add((node, PROV.generatedAtTime, stamp))                   # audit stamps
        g.add((node, PROV.wasGeneratedBy, run_iri))
        g.add((node, HC.ontologyVersion, Literal(ontology.version)))
        g.add((node, HC.sourceSystem, Literal(source_system)))
        for t in g:
            store.asserted.add(t)
        report.accepted.append(rid)
        report.warnings.extend(mapper.warnings)
    materialize(store, ontology)
    return store, report
