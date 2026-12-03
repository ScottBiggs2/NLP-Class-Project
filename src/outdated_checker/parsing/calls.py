"""Extract fully qualified API references (calls and attribute accesses) from Python source."""

from __future__ import annotations

import ast
from dataclasses import dataclass

from .imports import resolve_imports


@dataclass(frozen=True)
class Reference:
    qualname: str  # e.g. "pandas.DataFrame.append"
    line: int
    col: int
    end_line: int
    end_col: int
    is_call: bool = False
    keywords: tuple[str, ...] = ()  # keyword argument names, for calls


def _dotted(node: ast.AST) -> list[str] | None:
    """`a.b.c` -> ["a", "b", "c"]; None if the root is not a plain Name."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return parts[::-1]
    return None


def _infer_var_types(tree: ast.AST, imports: dict[str, str]) -> dict[str, str]:
    """Very small type inference: `df = pd.DataFrame(...)` / `pd.read_*()` -> df is a DataFrame.

    Only handles `name = <call to a resolvable constructor>`. Everything else is unknown.
    """
    types: dict[str, str] = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)):
            continue
        parts = _dotted(node.value.func)
        if not parts or parts[0] not in imports:
            continue
        qual = ".".join([imports[parts[0]], *parts[1:]])
        if qual.startswith("pandas.read_"):
            qual = "pandas.DataFrame"
        if qual in {"pandas.DataFrame", "pandas.Series"}:
            for target in node.targets:
                if isinstance(target, ast.Name):
                    types[target.id] = qual
    return types


class _Collector(ast.NodeVisitor):
    def __init__(self, imports: dict[str, str], var_types: dict[str, str]):
        self.imports = imports
        self.var_types = var_types
        self.refs: list[Reference] = []

    def _qualify(self, parts: list[str]) -> str | None:
        root = parts[0]
        if root in self.imports:
            return ".".join([self.imports[root], *parts[1:]])
        if root in self.var_types and len(parts) > 1:
            return ".".join([self.var_types[root], *parts[1:]])
        return None

    def _record(self, node: ast.AST, parts: list[str], call: ast.Call | None) -> bool:
        qual = self._qualify(parts)
        if qual is None:
            return False
        end_line = getattr(node, "end_lineno", node.lineno)
        end_col = getattr(node, "end_col_offset", node.col_offset)
        self.refs.append(
            Reference(
                qualname=qual,
                line=node.lineno,
                col=node.col_offset,
                end_line=end_line,
                end_col=end_col,
                is_call=call is not None,
                keywords=tuple(k.arg for k in call.keywords if k.arg) if call else (),
            )
        )
        return True

    def visit_Call(self, node: ast.Call) -> None:
        parts = _dotted(node.func)
        if parts and self._record(node.func, parts, node):
            for child in [*node.args, *node.keywords]:
                self.visit(child)
        else:
            self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        parts = _dotted(node)
        if parts and self._record(node, parts, None):
            return  # maximal chain recorded; do not record its prefixes
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load) and node.id in self.imports:
            self._record(node, [node.id], None)


def extract_references(source: str) -> list[Reference]:
    """Parse `source` and return resolvable API references, sorted by position.

    Raises SyntaxError if the source does not parse.
    """
    tree = ast.parse(source)
    imports = resolve_imports(tree)
    collector = _Collector(imports, _infer_var_types(tree, imports))
    collector.visit(tree)
    return sorted(collector.refs, key=lambda r: (r.line, r.col))
