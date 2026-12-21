"""Agent Plane: Continuous Feedback Backlog.

Failures and unmapped phrases are queued as *drafts*. They never change the ontology on their own.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..meaning.authoring import ChangeSet


@dataclass
class FeedbackItem:
    id: str
    kind: str          # unmapped_phrase | ambiguous_term | low_confidence | unmapped_code | quarantined_record | grounding_failure
    text: str
    count: int = 1
    status: str = "draft"
    context: dict = field(default_factory=dict)
    suggestion: dict | None = None


class FeedbackBacklog:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self._items: dict[tuple[str, str], FeedbackItem] = {}
        if self.path and self.path.exists():          # a restart must continue the backlog, not overwrite it
            for line in self.path.read_text().splitlines():
                if line.strip():
                    item = FeedbackItem(**json.loads(line))
                    self._items[(item.kind, item.text.strip().lower())] = item

    def add(self, kind: str, text: str, context: dict | None = None, suggestion: dict | None = None) -> FeedbackItem:
        k = (kind, text.strip().lower())
        if k in self._items:
            item = self._items[k]
            item.count += 1
            item.suggestion = item.suggestion or suggestion
        else:
            item = FeedbackItem(self._next_id(), kind, text.strip(), context=context or {},
                                suggestion=suggestion)
            self._items[k] = item
        self._flush()
        return item

    def _next_id(self) -> str:
        highest = max((int(i.id.split("-")[1]) for i in self._items.values()), default=0)
        return f"FB-{highest + 1:04d}"

    def items(self, kind: str | None = None, status: str | None = None) -> list[FeedbackItem]:
        return [i for i in self._items.values()
                if (kind is None or i.kind == kind) and (status is None or i.status == status)]

    def draft_change_set(self, min_cosine: float = 0.3) -> ChangeSet | None:
        """Turn unmapped phrases with a *confident* nearest-concept suggestion into a DRAFT change set.

        Weak suggestions (cosine below min_cosine) are left for a steward to map by hand.
        """
        cs = ChangeSet(title="Draft from feedback backlog", source="feedback-backlog",
                       rationale="Unmapped phrases observed in live traffic; steward must confirm each mapping.")
        for item in self.items("unmapped_phrase", "draft"):
            s = item.suggestion
            if s and s.get("cosine", 0) >= min_cosine:
                cs.add_alt_label(s["concept"], item.text)
        return cs if cs.ops else None

    def mark_resolved(self, texts: list[str]) -> None:
        wanted = {t.strip().lower() for t in texts}
        for (_, t), item in self._items.items():
            if t in wanted:
                item.status = "resolved"
        self._flush()

    def _flush(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")      # write-then-rename: never leave a half file
            tmp.write_text("\n".join(json.dumps(asdict(i)) for i in self._items.values()))
            tmp.replace(self.path)
