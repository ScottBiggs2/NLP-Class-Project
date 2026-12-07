"""Turn raw generations into labeled samples, then into DPO preference pairs."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterable

from ..schemas import (
    CodeSample,
    Generation,
    Label,
    PreferencePair,
    PromptRecord,
    Question,
    VerifierResult,
)
from ..verifier.harness import run_many
from ..verifier.label import label_run
from ..verifier.runner import Sandbox
from .dedupe import exact_dedupe
from .extract import extract_code_blocks


def to_samples(
    generations: Iterable[Generation],
    prompts: dict[str, PromptRecord],
    source: str = "harvested",
) -> list[CodeSample]:
    """Pull the first Python block out of each answer. Answers without one are dropped."""
    out = []
    for g in generations:
        p = prompts.get(g.prompt_id)
        blocks = extract_code_blocks(g.text) if p else []
        if not blocks:
            continue
        out.append(
            CodeSample(
                id=f"{g.prompt_id}:{g.sample_idx}",
                source=source,
                prompt=g.prompt_id,
                code=blocks[0].code,
                question_id=p.question_id,
                variant=p.variant,
            )
        )
    return out


_SANDBOX_DOWN = (
    "failed to connect to the docker api",
    "cannot connect to the docker daemon",
    "error during connect",
    "docker: command not found",
)


def sandbox_failed(r: VerifierResult) -> bool:
    """The sandbox itself did not start (e.g. Docker Desktop not running), so the sample never
    ran. Such runs must not be labeled: they would all silently become BROKEN."""
    if r.exit_code == 0 or r.timed_out or r.error_type:
        return False
    err = r.stderr.lower()
    return any(s in err for s in _SANDBOX_DOWN)


def check_sandbox(sandbox: Sandbox, timeout: float = 60.0) -> None:
    """Fail fast if the sandbox cannot run a trivial program."""
    from ..verifier.harness import run_sample

    r = run_sample("print('sandbox-ok')", sandbox, timeout)
    if r.exit_code != 0 or r.timed_out:
        raise RuntimeError(f"sandbox is not working (is Docker running?): {r.stderr[-300:]}")


def label_samples(
    samples: list[CodeSample],
    questions: dict[str, Question],
    sandbox: Sandbox,
    workers: int = 8,
    timeout: float = 30.0,
) -> list[CodeSample]:
    """Dedupe, run each sample with its question's asserts, and attach label + warnings."""
    check_sandbox(sandbox)
    # Dedupe within a question only: identical code answering two different questions is two
    # legitimate samples (different asserts), and a global dedupe would drop one from its pairs.
    by_q: dict[str | None, list[CodeSample]] = defaultdict(list)
    for s in samples:
        by_q[s.question_id].append(s)
    samples = [s for group in by_q.values() for s in exact_dedupe(group)]
    items = [("\n".join(questions[s.question_id].tests), s) for s in samples if s.question_id]
    results = run_many([(s.code, t) for t, s in items], sandbox, workers, timeout)
    down = sum(sandbox_failed(r) for r in results)
    if down:
        raise RuntimeError(
            f"{down} of {len(results)} runs could not start the sandbox (Docker stopped?); "
            "nothing was written, fix the sandbox and rerun"
        )
    out = []
    for (_, s), r in zip(items, results, strict=True):
        out.append(
            s.model_copy(update={"label": label_run(r, code=s.code), "warnings": r.warnings})
        )
    return out


def _assistant(code: str) -> list[dict[str, str]]:
    return [{"role": "assistant", "content": f"```python\n{code.strip()}\n```"}]


def make_pairs(
    samples: Iterable[CodeSample],
    prompts: dict[str, PromptRecord],
    max_pairs_per_question: int = 2,
    seed: int = 0,
) -> list[PreferencePair]:
    """chosen = CURRENT, rejected = OUTDATED, same question. BROKEN samples are ignored.

    Chosen and rejected may come from different prompt variants (plain vs nudged); the prompt
    recorded is the *plain* one when available so the model is trained on the neutral request,
    otherwise the chosen sample's own prompt."""
    by_q: dict[str, dict[Label, list[CodeSample]]] = defaultdict(lambda: defaultdict(list))
    for s in samples:
        if s.question_id and s.label in (Label.CURRENT, Label.OUTDATED):
            by_q[s.question_id][s.label].append(s)
    rng = random.Random(seed)
    pairs = []
    for qid in sorted(by_q):
        good, bad = by_q[qid][Label.CURRENT], by_q[qid][Label.OUTDATED]
        if not good or not bad:
            continue
        good, bad = sorted(good, key=lambda s: s.id), sorted(bad, key=lambda s: s.id)
        rng.shuffle(good)
        rng.shuffle(bad)
        for c, r in list(zip(good, bad, strict=False))[:max_pairs_per_question]:
            prompt = prompts.get(f"{qid}:plain") or prompts[c.prompt or ""]
            pairs.append(
                PreferencePair(
                    question_id=qid,
                    prompt=prompt.messages,
                    chosen=_assistant(c.code),
                    rejected=_assistant(r.code),
                    chosen_id=c.id,
                    rejected_id=r.id,
                    rejected_warnings=r.warnings,
                )
            )
    return pairs


def split_pairs(
    pairs: list[PreferencePair],
    fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 0,
) -> tuple[list[PreferencePair], list[PreferencePair], list[PreferencePair]]:
    """Group-by-question split: every pair of a question lands in the same part.

    The hash is salted with "split:" because `select_questions` keeps the questions with the
    smallest sha1(f"{seed}:{id}"): reusing that exact hash here put every selected question in
    train."""
    import hashlib

    parts: tuple[list[PreferencePair], ...] = ([], [], [])
    for p in pairs:
        key = f"split:{seed}:{p.question_id}".encode()
        u = int(hashlib.sha1(key).hexdigest()[:8], 16) / 0xFFFFFFFF
        parts[0 if u < fractions[0] else 1 if u < fractions[0] + fractions[1] else 2].append(p)
    return parts
