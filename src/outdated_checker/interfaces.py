"""Protocols that model-backed components will implement later (no model code here)."""

from __future__ import annotations

from typing import Protocol

from .schemas import ChangelogEntry, Finding


class Detector(Protocol):
    """Flags outdated spans in a source file. The rule baseline and CodeBERT both fit this."""

    def predict(self, code: str) -> list[Finding]: ...


class Retriever(Protocol):
    """Finds changelog entries relevant to a finding."""

    def retrieve(self, finding: Finding, k: int = 3) -> list[ChangelogEntry]: ...


class Fixer(Protocol):
    """Rewrites code to use the current API, given retrieved changelog context."""

    def fix(self, code: str, finding: Finding, context: list[ChangelogEntry]) -> str: ...
