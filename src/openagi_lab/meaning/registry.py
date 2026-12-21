"""Meaning Plane: Registry & Release Service (version pinning)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from .ontology import Ontology


@dataclass(frozen=True)
class ReleaseManifest:
    version: str
    sha256: str
    concept_count: int
    pinned_at: str


class Registry:
    def __init__(self) -> None:
        self.history: list[ReleaseManifest] = []

    def pin(self, ontology: Ontology) -> ReleaseManifest:
        manifest = ReleaseManifest(
            version=ontology.version,
            sha256=ontology.canonical_hash(),
            concept_count=len(ontology.concepts),
            pinned_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        self.history.append(manifest)
        return manifest

    @property
    def current(self) -> ReleaseManifest | None:
        return self.history[-1] if self.history else None

    def verify(self, ontology: Ontology) -> bool:
        """True only if the live ontology is byte-for-byte the pinned release (meaning never drifts)."""
        cur = self.current
        return bool(cur and cur.version == ontology.version and cur.sha256 == ontology.canonical_hash())
