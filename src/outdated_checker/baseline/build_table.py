"""Build the rule table from changelogs and benchmark mappings. (Stub.)"""

from __future__ import annotations

from pathlib import Path

from ..schemas import ApiMapping


def scrape_changelog(library: str) -> list[ApiMapping]:
    """Fetch the official changelog / release notes for `library` and extract
    deprecation + removal entries as ApiMapping rows (with deprecated_in/removed_in/date).

    Sources: pandas whatsnew, NumPy release notes, scikit-learn changelog, PyTorch release notes.
    """
    raise NotImplementedError


def build_rule_table(mappings: list[ApiMapping], out: Path) -> None:
    """Merge benchmark mappings (Wang et al., EDAPIBench) with scraped changelog entries,
    dedupe by old_api (prefer entries with a known new_api), and write JSON to `out`."""
    raise NotImplementedError
