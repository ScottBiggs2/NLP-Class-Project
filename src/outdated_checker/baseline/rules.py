"""Rule-based baseline: match parsed API references against an old -> new table."""

from __future__ import annotations

import json
from pathlib import Path

from ..config import DEFAULT_RULES
from ..parsing.calls import Reference, extract_references
from ..schemas import ApiMapping, Finding


class RuleTable:
    def __init__(self, mappings: list[ApiMapping]):
        self.by_old_api: dict[str, ApiMapping] = {m.old_api: m for m in mappings}

    @classmethod
    def load(cls, path: Path = DEFAULT_RULES) -> RuleTable:
        return cls([ApiMapping.model_validate(m) for m in json.loads(path.read_text())])

    def lookup(self, ref: Reference) -> ApiMapping | None:
        """Exact qualname match, or `<callable>.<kwarg>` match for removed keyword arguments."""
        if ref.qualname in self.by_old_api:
            return self.by_old_api[ref.qualname]
        if ref.is_call:
            for kw in ref.keywords:
                hit = self.by_old_api.get(f"{ref.qualname}.{kw}")
                if hit:
                    return hit
        return None


class RuleDetector:
    """Implements the `Detector` protocol using the rule table."""

    def __init__(self, table: RuleTable | None = None):
        self.table = table or RuleTable.load()

    def predict(self, code: str) -> list[Finding]:
        try:
            refs = extract_references(code)
        except SyntaxError:
            return []
        findings = []
        for ref in refs:
            m = self.table.lookup(ref)
            if m:
                msg = m.note or f"{m.old_api} is outdated"
                if m.new_api:
                    msg += f" Use {m.new_api}."
                findings.append(
                    Finding(
                        old_api=m.old_api,
                        new_api=m.new_api,
                        line=ref.line,
                        col=ref.col,
                        end_line=ref.end_line,
                        end_col=ref.end_col,
                        message=msg,
                    )
                )
        return findings
