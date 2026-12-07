"""Stand-in retriever until changelog scraping exists: returns the rule table's note."""

from __future__ import annotations

from ..baseline.rules import RuleTable
from ..schemas import ChangelogEntry, Finding


class RuleNoteRetriever:
    """Implements the `Retriever` protocol from the rule table's `note` field."""

    def __init__(self, table: RuleTable | None = None):
        self.table = table or RuleTable.load()

    def retrieve(self, finding: Finding, k: int = 3) -> list[ChangelogEntry]:
        m = self.table.by_old_api.get(finding.old_api)
        if m is None or not m.note:
            return []
        version = m.removed_in or m.deprecated_in or ""
        apis = [m.old_api] + ([m.new_api] if m.new_api else [])
        return [ChangelogEntry(library=m.library, version=version, text=m.note, apis=apis)][:k]
