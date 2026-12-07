"""Turn Wang et al. (ICSE 2025) probing inputs into parseable snippets with a target line."""

from __future__ import annotations

import json
import re
import textwrap
from dataclasses import dataclass
from pathlib import Path

# Wang folder name -> library name used in our rule tables
LIBRARY_NAMES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "sklearn": "scikit-learn",
    "pytorch": "torch",
    "scipy": "scipy",
    "seaborn": "seaborn",
    "tensorflow": "tensorflow",
    "transformers": "transformers",
}
IN_SCOPE = ("numpy", "pandas", "sklearn", "pytorch")


@dataclass(frozen=True)
class WangSnippet:
    """One Wang function, made parseable, with the line that uses the old or new API."""

    library: str
    code: str  # import lines + the function
    line: int  # 1-indexed line in `code` that uses the API
    deprecated: tuple[str, ...]
    replacement: str
    outdated: bool
    group: str  # copies of the same function from different forks share a group


def import_header(alias_dict: dict[str, str]) -> list[str]:
    """Rebuild import lines from Wang's alias dict, so `np.prod` becomes `import numpy as np`."""
    roots: dict[str, str] = {}
    for short, full in alias_dict.items():
        short_parts, full_parts = short.split("."), full.split(".")
        n_tail = len(short_parts) - 1
        cut = len(full_parts) - n_tail
        # the alias only tells us something when its tail matches the end of the full name
        if cut < 1 or full_parts[cut:] != short_parts[1:]:
            continue
        roots[short_parts[0]] = ".".join(full_parts[:cut])
    lines = []
    for alias, module in sorted(roots.items()):
        if "." not in module:
            lines.append(f"import {module}" if module == alias else f"import {module} as {alias}")
        else:
            parent, last = module.rsplit(".", 1)
            suffix = "" if last == alias else f" as {alias}"
            lines.append(f"from {parent} import {last}{suffix}")
    return lines


def _function_as_module(function: str) -> tuple[str, int]:
    """Dedent a function so it parses on its own; returns the code and how many lines were added."""
    code = textwrap.dedent(function)
    # dedent gives up when a multi-line string sits at column 0, so wrap the method in a class
    if code[:1] in (" ", "\t"):
        return "class _Snippet:\n" + code, 1
    return code, 0


def _mentions(line: str, api: str) -> bool:
    name = api.rsplit(".", 1)[-1]
    return re.search(rf"\b{re.escape(name)}\b", line) is not None


def to_snippet(library: str, sample: dict) -> WangSnippet | None:
    """Build a snippet from one raw sample, or None if its target line cannot be found."""
    function = sample["function"]
    target_index = sample["probing input"].count("\n")
    lines = function.splitlines()
    if target_index >= len(lines):
        return None
    outdated = sample["category"] == "outdated"
    deprecated = tuple(sample["deprecated api"])
    replacement = sample["replacement api"]
    expected = deprecated if outdated else (replacement,)
    target = lines[target_index]
    if not any(_mentions(target, api) for api in expected):
        return None

    body, added = _function_as_module(function)
    header = import_header(sample.get("alias dict") or {})
    code = "\n".join([*header, "", body]) if header else body
    line = len(header) + (1 if header else 0) + added + target_index + 1
    group = f"{library}|{lines[0].strip()}|{''.join(target.split())}"
    return WangSnippet(library, code, line, deprecated, replacement, outdated, group)


def load_wang(raw_dir: Path, folders: tuple[str, ...] = IN_SCOPE) -> tuple[list[WangSnippet], int]:
    """Read probing-inputs/<folder>/samples.json; returns the snippets and how many were dropped."""
    snippets, dropped = [], 0
    for folder in folders:
        path = raw_dir / "probing-inputs" / folder / "samples.json"
        for sample in json.loads(path.read_text(encoding="utf-8")):
            snippet = to_snippet(LIBRARY_NAMES[folder], sample)
            if snippet is None:
                dropped += 1
            else:
                snippets.append(snippet)
    return snippets, dropped
