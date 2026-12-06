"""Shared data models. All on-disk datasets are JSONL of these models."""

from __future__ import annotations

from datetime import date
from enum import Enum

from pydantic import BaseModel, Field


class Label(str, Enum):
    CURRENT = "current"  # runs clean on the newest library version
    OUTDATED = "outdated"  # warns or fails on the newest version because of a changed API
    BROKEN = "broken"  # fails for reasons unrelated to API evolution (or timed out)


class ApiMapping(BaseModel):
    """A known old -> new API replacement (Wang et al., EDAPIBench, changelogs, ...)."""

    old_api: str  # fully qualified, e.g. "pandas.DataFrame.append"
    new_api: str | None = None
    library: str
    note: str = ""
    deprecated_in: str | None = None  # library version
    removed_in: str | None = None
    deprecated_on: date | None = None  # release date, used for the leakage split


class CodeSample(BaseModel):
    id: str
    source: str  # key from data/sources.md, e.g. "wang_icse25"
    library: str | None = None
    prompt: str | None = None
    code: str
    label: Label | None = None  # filled in by the verifier
    outdated_apis: list[str] = Field(default_factory=list)  # gold old_api names, if known
    question_id: str | None = None  # groups samples answering the same question (for pairing)
    variant: str | None = None  # "plain" | "nudged" (generation prompt variant)
    warnings: list[str] = Field(default_factory=list)  # sample-located warnings, for audits


class Finding(BaseModel):
    """A flagged span in a file. Lines are 1-indexed, columns 0-indexed (ast convention)."""

    old_api: str
    new_api: str | None = None
    line: int
    col: int
    end_line: int
    end_col: int
    message: str = ""
    score: float = 1.0  # rules emit 1.0; the ML detector emits a probability


class VerifierResult(BaseModel):
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    warnings: list[str] = Field(default_factory=list)  # Deprecation/FutureWarning from the sample
    other_warnings: list[str] = Field(default_factory=list)  # same, raised elsewhere (audit only)
    error_type: str | None = None  # last exception class seen in stderr
    error_message: str | None = None
    timed_out: bool = False


class ChangelogEntry(BaseModel):
    library: str
    version: str
    text: str
    apis: list[str] = Field(default_factory=list)


class Question(BaseModel):
    """A coding question with executable asserts (from AceCode)."""

    id: str
    source: str
    text: str
    tests: list[str]
    entry_point: str | None = None  # function the tests call, e.g. "find_palindromes"


class PromptRecord(BaseModel):
    """One chat prompt sent to the generator. Plain and nudged variants share `question_id`."""

    prompt_id: str  # f"{question_id}:{variant}"
    question_id: str
    variant: str  # "plain" | "nudged"
    nudge_id: str | None = None
    messages: list[dict[str, str]]


class Generation(BaseModel):
    """One raw model answer. Key is (prompt_id, sample_idx); the generator resumes on it."""

    prompt_id: str
    sample_idx: int
    text: str
    model: str = ""


class PreferencePair(BaseModel):
    """DPO pair in TRL's conversational format: shared prompt, assistant-turn chosen/rejected.

    chosen = verified CURRENT answer, rejected = OUTDATED answer, same question."""

    question_id: str
    prompt: list[dict[str, str]]
    chosen: list[dict[str, str]]
    rejected: list[dict[str, str]]
    chosen_id: str
    rejected_id: str
    rejected_warnings: list[str] = Field(default_factory=list)
