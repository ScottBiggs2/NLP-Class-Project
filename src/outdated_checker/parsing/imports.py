"""Resolve import aliases so `pd.DataFrame` becomes `pandas.DataFrame`."""

from __future__ import annotations

import ast


def resolve_imports(tree: ast.AST) -> dict[str, str]:
    """Map each locally bound name to its fully qualified origin.

    import pandas as pd            -> {"pd": "pandas"}
    import os.path                 -> {"os": "os"}
    from sklearn.datasets import load_boston as lb -> {"lb": "sklearn.datasets.load_boston"}

    Relative imports and star imports are ignored.
    """
    names: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    names[alias.asname] = alias.name
                else:
                    root = alias.name.split(".")[0]
                    names[root] = root
        elif isinstance(node, ast.ImportFrom):
            if node.level or not node.module:
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                names[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return names
