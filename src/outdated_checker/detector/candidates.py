"""Find the spots in a file that the CodeBERT detector should judge."""

from __future__ import annotations

import ast
import builtins
import re
from dataclasses import dataclass

from ..baseline.rules import RuleTable
from ..parsing.calls import extract_references

MARK = "# >>> "
BUILTINS = set(dir(builtins))

Span = tuple[int, int, int, int]


@dataclass(frozen=True)
class Candidate:
    """A name in the code that matches the last part of a known deprecated API."""

    api: str  # resolved name like "pandas.DataFrame.append", or "?.append" if the owner is unknown
    name: str  # last part only, e.g. "append"
    line: int
    col: int
    end_line: int
    end_col: int
    resolved: bool


def deprecated_names(table: RuleTable) -> set[str]:
    """Last part of every old API in the table, e.g. "append" or "error_bad_lines"."""
    return {old_api.rsplit(".", 1)[-1] for old_api in table.by_old_api}


def find_candidates(code: str, names: set[str]) -> list[Candidate]:
    """Return every spot in `code` whose name is in `names`, sorted by position."""
    if not names:
        return []
    try:
        found = _ast_candidates(code, names)
    except SyntaxError:
        found = _regex_candidates(code, names)
    return sorted(found, key=lambda c: (c.line, c.col))


def context_window(code: str, line: int, before: int = 6, after: int = 2) -> str:
    """Lines around `line` (1-indexed), with the target line marked for the model."""
    lines = code.splitlines()
    start = max(0, line - 1 - before)
    end = min(len(lines), line + after)
    window = []
    for i in range(start, end):
        window.append(MARK + lines[i] if i == line - 1 else lines[i])
    return "\n".join(window)


def _span(node: ast.AST) -> Span:
    end_line = getattr(node, "end_lineno", None) or node.lineno
    end_col = getattr(node, "end_col_offset", None)
    return node.lineno, node.col_offset, end_line, node.col_offset if end_col is None else end_col


def _make(qualname: str | None, name: str, span: Span) -> Candidate:
    api = qualname or f"?.{name}"
    return Candidate(api, name, *span, resolved=qualname is not None)


def _ast_candidates(code: str, names: set[str]) -> list[Candidate]:
    tree = ast.parse(code)
    # Scott's parser does the import and type resolution, we only look up its answers by position
    refs = extract_references(code)
    resolved = {(r.line, r.col, r.end_line, r.end_col): r.qualname for r in refs}
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in names:
            span = _span(node)
            found.append(_make(resolved.get(span), node.attr, span))
        elif isinstance(node, ast.Name) and node.id in names and isinstance(node.ctx, ast.Load):
            qualname = resolved.get(_span(node))
            # snippets often lack imports, so only Python's own names like float() are skipped
            if qualname or node.id not in BUILTINS:
                found.append(_make(qualname, node.id, _span(node)))
        elif isinstance(node, ast.Call):
            func_qualname = resolved.get(_span(node.func))
            for kw in node.keywords:
                if kw.arg in names:
                    qualname = f"{func_qualname}.{kw.arg}" if func_qualname else None
                    found.append(_make(qualname, kw.arg, _span(kw)))
    return found


def _regex_candidates(code: str, names: set[str]) -> list[Candidate]:
    """Fallback for code that does not parse, so half-typed files still get checked."""
    alternatives = "|".join(sorted(map(re.escape, names), key=len, reverse=True))
    attr_re = re.compile(rf"[\w.]*\.({alternatives})\b")
    kwarg_re = re.compile(rf"[(,]\s*({alternatives})\s*=(?!=)")
    found = []
    for i, text in enumerate(code.splitlines(), start=1):
        if text.lstrip().startswith("#"):
            continue
        for m in attr_re.finditer(text):
            found.append(_make(None, m.group(1), (i, m.start(), i, m.end())))
        for m in kwarg_re.finditer(text):
            found.append(_make(None, m.group(1), (i, m.start(1), i, m.end(1))))
    return found
