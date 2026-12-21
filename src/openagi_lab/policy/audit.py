"""Policy Plane: hash-chained Action Log and PROV-O receipts."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import PROV, RDF, XSD

from ..ns import DATA, HC, PREFIXES

GENESIS = "0" * 64
KEY_ENV = "OPENAGI_AUDIT_KEY"


class AuditIntegrityError(RuntimeError):
    """The on-disk audit log does not verify (edited, truncated, reordered, or written with another key)."""


class ActionLog:
    """Append-only log. Each entry commits to the previous hash, so edits are detectable.

    With a `key` (or $OPENAGI_AUDIT_KEY) each hash is an HMAC, so an attacker who can edit the file but does not
    hold the key cannot re-compute a consistent chain. Without a key the chain only catches accidental or naive
    edits: anyone can re-hash. Deleting the *last* entries is invisible to the chain itself; anchor `head()`
    somewhere the log writer cannot reach and pass it to `verify(expected_head=...)`.
    """

    def __init__(self, path: str | Path | None = None, key: bytes | str | None = None):
        self.path = Path(path) if path else None
        raw = key if key is not None else os.environ.get(KEY_ENV)
        self._key = raw.encode() if isinstance(raw, str) else raw
        self._lock = threading.Lock()
        self.entries: list[dict] = []
        if self.path and self.path.exists():
            self._load()

    # ------------------------------------------------------------------ hashing
    def _digest(self, entry: dict) -> str:
        body = {k: v for k, v in entry.items() if k != "hash"}
        data = json.dumps(body, sort_keys=True, default=str).encode()
        if self._key:
            return hmac.new(self._key, data, hashlib.sha256).hexdigest()
        return hashlib.sha256(data).hexdigest()

    _hash = _digest                      # kept for callers that used the old private name

    def _load(self) -> None:
        for n, line in enumerate(self.path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                self.entries.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise AuditIntegrityError(f"{self.path}: line {n} is not valid JSON") from exc
        ok, idx = self.verify()
        if not ok:
            raise AuditIntegrityError(f"{self.path}: log does not verify at entry index {idx}")

    # ------------------------------------------------------------------ writing
    def record(self, principal, action: str, resource: str, decision, detail: dict | None = None) -> dict:
        with self._lock:                  # seq and prev_hash must be assigned atomically
            entry = {
                "seq": len(self.entries) + 1,
                "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "user": principal.user_id, "role": principal.role, "purpose": principal.purpose,
                "action": action, "resource": resource,
                "allowed": decision.allowed, "reason": decision.reason,
                "detail": detail or {},
                "prev_hash": self.entries[-1]["hash"] if self.entries else GENESIS,
            }
            entry["hash"] = self._digest(entry)
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a") as fh:
                    fh.write(json.dumps(entry, default=str) + "\n")
            self.entries.append(entry)
        return entry

    # ---------------------------------------------------------------- verifying
    def head(self) -> dict:
        """The (seq, hash) of the last entry: the value to anchor outside the log."""
        return {"seq": len(self.entries), "hash": self.entries[-1]["hash"] if self.entries else GENESIS}

    def verify(self, expected_head: dict | None = None) -> tuple[bool, int | None]:
        prev = GENESIS
        for i, e in enumerate(self.entries):
            if e.get("seq") != i + 1 or e.get("prev_hash") != prev or e.get("hash") != self._digest(e):
                return False, i
            prev = e["hash"]
        if expected_head is not None and self.head() != {"seq": expected_head["seq"], "hash": expected_head["hash"]}:
            return False, len(self.entries)          # truncated, extended or replaced relative to the anchor
        return True, None

    def find(self, action: str | None = None, allowed: bool | None = None) -> list[dict]:
        return [e for e in self.entries
                if (action is None or e["action"] == action) and (allowed is None or e["allowed"] == allowed)]


def _iri_part(value: str) -> str:
    """Percent-encode anything that is not legal inside an IRI (SPARQL text contains { } " < > and spaces)."""
    return quote(str(value), safe="")


class ProvReceipts:
    """Audit & PROV-O Receipt Service."""

    def receipt(self, entry: dict, ontology_version: str) -> Graph:
        g = Graph()
        for p, ns in PREFIXES.items():
            g.bind(p, ns)
        activity = DATA[f"activity/{entry['seq']}"]
        agent = DATA[f"agent/{_iri_part(entry['user'])}"]
        g.add((activity, RDF.type, PROV.Activity))
        g.add((activity, HC.action, Literal(entry["action"])))
        g.add((activity, HC.decision, Literal("allow" if entry["allowed"] else "deny")))
        g.add((activity, HC.reason, Literal(entry["reason"])))
        g.add((activity, PROV.startedAtTime, Literal(entry["ts"], datatype=XSD.dateTime)))
        g.add((activity, PROV.wasAssociatedWith, agent))
        g.add((activity, PROV.used, URIRef(DATA[f"resource/{_iri_part(entry['resource'])}"])))
        g.add((activity, HC.ontologyVersion, Literal(ontology_version)))
        g.add((activity, HC.logHash, Literal(entry["hash"])))
        g.add((agent, RDF.type, PROV.Agent))
        g.add((agent, HC.role, Literal(entry["role"])))
        g.add((agent, HC.purpose, Literal(entry["purpose"])))
        return g

    def receipt_turtle(self, entry: dict, ontology_version: str) -> str:
        return self.receipt(entry, ontology_version).serialize(format="turtle")
