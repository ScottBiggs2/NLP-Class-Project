"""Build generator prompts: a plain and a library-nudged variant for each question."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable

from ..config import Nudge
from ..schemas import PromptRecord, Question

SYSTEM = (
    "You are an expert Python programmer. Reply with one ```python code block containing the "
    "complete solution (imports included) and nothing else."
)
MAX_EXAMPLES = 2
MAX_EXAMPLE_CHARS = 300


def pick_nudge(question_id: str, nudges: list[Nudge], seed: int = 0) -> Nudge:
    """Deterministic, roughly uniform nudge choice per question."""
    h = int(hashlib.sha1(f"{seed}:{question_id}".encode()).hexdigest(), 16)
    return nudges[h % len(nudges)]


def _examples(tests: list[str]) -> list[str]:
    """Single-line asserts shown to the model so it matches the expected call signature."""
    one_line = [t.strip() for t in tests if "\n" not in t.strip() and len(t) <= MAX_EXAMPLE_CHARS]
    return one_line[:MAX_EXAMPLES]


def user_message(q: Question, nudge: Nudge | None) -> str:
    parts = [q.text.strip(), f"The solution must define a function named `{q.entry_point}`."]
    ex = _examples(q.tests)
    if ex:
        parts.append("It will be checked with calls such as:\n" + "\n".join(ex))
    if nudge:
        parts.append(nudge.text)
    return "\n\n".join(parts)


def build_prompts(q: Question, nudges: list[Nudge], seed: int = 0) -> list[PromptRecord]:
    """[plain, nudged] prompts for one prepared question (`entry_point` must be set)."""
    if not q.entry_point:
        raise ValueError(f"question {q.id} has no entry_point; run data.questions.prepare first")
    nudge = pick_nudge(q.id, nudges, seed)
    out = []
    for variant, n in (("plain", None), ("nudged", nudge)):
        out.append(
            PromptRecord(
                prompt_id=f"{q.id}:{variant}",
                question_id=q.id,
                variant=variant,
                nudge_id=n.id if n else None,
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": user_message(q, n)},
                ],
            )
        )
    return out


def build_all(questions: Iterable[Question], nudges: list[Nudge], seed: int = 0):
    for q in questions:
        yield from build_prompts(q, nudges, seed)
