"""Near-duplicate removal."""

from __future__ import annotations

import ast
import hashlib
import re
from collections.abc import Iterable

from ..schemas import CodeSample


def normalize(code: str) -> str:
    """Canonical form via ast.unparse (drops comments/formatting); whitespace-collapse fallback."""
    try:
        return ast.unparse(ast.parse(code))
    except SyntaxError:
        return re.sub(r"\s+", " ", code).strip()


def exact_dedupe(samples: Iterable[CodeSample]) -> list[CodeSample]:
    """Drop samples whose normalized code is identical. Keeps the first occurrence."""
    seen: set[str] = set()
    out = []
    for s in samples:
        h = hashlib.sha1(normalize(s.code).encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            out.append(s)
    return out


def minhash_dedupe(samples: Iterable[CodeSample], threshold: float = 0.85) -> list[CodeSample]:
    """Near-duplicate removal via MinHash/LSH over token shingles. (Stub.)"""
    raise NotImplementedError
