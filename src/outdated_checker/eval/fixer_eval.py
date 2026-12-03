"""Evaluate fixers. (Stub: needs the verifier backend and task tests.)"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from ..schemas import CodeSample


@dataclass
class FixerReport:
    runs_clean: float  # share of fixes that run with no error/warning on the newest version
    passes_task_tests: float  # share of fixes that still pass the original task's tests
    n: int


def evaluate_fixer(fix: Callable[[CodeSample], str], samples: Iterable[CodeSample]) -> FixerReport:
    """For each outdated sample: produce a fix, run it through verifier.harness.run_sample on
    the newest library, and run the task's own tests against it."""
    raise NotImplementedError


def outdated_api_rate(generate: Callable[[str], str], prompts: Iterable[str]) -> float:
    """Share of generated answers whose code is labeled OUTDATED. Run for the base model and the
    LoRA model on the same prompts to get the before/after comparison."""
    raise NotImplementedError
