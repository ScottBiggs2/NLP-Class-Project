"""Question preparation: find each question's entry point, filter, and sample deterministically."""

from __future__ import annotations

import ast
import builtins
import hashlib
import heapq
from collections import Counter
from collections.abc import Iterable

from ..schemas import Question

MAX_QUESTION_CHARS = 2000
MIN_TESTS = 3
_BUILTINS = frozenset(dir(builtins))


def find_entry_point(tests: list[str]) -> str | None:
    """The function the asserts call most often (ignoring builtins and names the tests define).

    Generated code is only checked by these asserts, so it must define this exact name.
    """
    calls: Counter[str] = Counter()
    defined: set[str] = set()
    for t in tests:
        try:
            tree = ast.parse(t)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                calls[node.func.id] += 1
            elif isinstance(node, ast.FunctionDef | ast.ClassDef):
                defined.add(node.name)
    for name, _ in calls.most_common():
        if name not in _BUILTINS and name not in defined:
            return name
    return None


def prepare(q: Question) -> Question | None:
    """Fill `entry_point` and drop questions we cannot verify reliably."""
    if len(q.text) > MAX_QUESTION_CHARS or len(q.tests) < MIN_TESTS:
        return None
    entry = find_entry_point(q.tests)
    if entry is None:
        return None
    return q.model_copy(update={"entry_point": entry})


def sample_questions(questions: Iterable[Question], n: int, seed: int = 0) -> list[Question]:
    """Deterministic uniform sample of up to `n` prepared questions.

    Selection depends only on (seed, question id), so it is stable across runs and input order,
    and streams without holding the whole dataset in memory.
    """

    def key(q: Question) -> str:
        return hashlib.sha1(f"{seed}:{q.id}".encode()).hexdigest()

    prepared = (p for q in questions if (p := prepare(q)) is not None)
    return sorted(heapq.nsmallest(n, prepared, key=key), key=key)
