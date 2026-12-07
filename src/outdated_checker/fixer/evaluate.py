"""Evaluate the fixer on the hand-written cases (fixer/cases.py) with the verifier sandbox.

    python -m outdated_checker.fixer.evaluate --validate-only     # check the test set itself
    python -m outdated_checker.fixer.evaluate --model qwen2.5-coder:3b

Per case: give the fixer the outdated code, the gold finding (the "!!" line) and the case note
as changelog context, then run the fixed code + the case's asserts on the newest libraries.

Metrics (shares of cases):
- changed:      the fixer returned different code
- api_fixed:    the run is not labeled OUTDATED (no deprecation warning / API-removal error)
- passes_tests: the program and its asserts exit 0
- clean:        label CURRENT, i.e. both of the above. This is the headline number.

Only validated cases are scored: the original must be OUTDATED and the reference solution
CURRENT on the sandbox image, otherwise the case says nothing about the fixer.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated

import typer

from ..config import DATA_DIR
from ..interfaces import Fixer
from ..schemas import ChangelogEntry, Finding, Label, VerifierResult
from ..verifier.harness import run_many
from ..verifier.label import label_run
from ..verifier.runner import Sandbox
from .cases import CASES, FixCase, unpack

# Libraries now raise custom errors for removed APIs that verifier/label.py does not recognize:
#   AttributeError: `np.alltrue` was removed in the NumPy 2.0 release. Use `np.all` instead.
#   RuntimeError: This function was deprecated since version 1.9 and is now removed. ...
# Without this, those runs are BROKEN, so the case is skipped and a fix that still uses the
# removed API would count as api_fixed. (Worth upstreaming into label.py.)
_REMOVED_MSG = re.compile(r"\b(?:was|were|is now|has been|have been) removed\b", re.I)


def fixer_label(result: VerifierResult, code: str) -> Label:
    label = label_run(result, code=code)
    if label == Label.BROKEN and _REMOVED_MSG.search(result.error_message or ""):
        return Label.OUTDATED
    return label


def case_inputs(case: FixCase) -> tuple[str, Finding, list[ChangelogEntry]]:
    """What the fixer sees, built the same way as in production (rule finding + note)."""
    code, line = unpack(case)
    text = code.splitlines()[line - 1]
    finding = Finding(
        old_api=case.old_api,
        new_api=case.new_api,
        line=line,
        col=len(text) - len(text.lstrip()),
        end_line=line,
        end_col=len(text),
        message=f"{case.note} Use {case.new_api}.",
    )
    context = [ChangelogEntry(library=case.library, version="", text=case.note)]
    return code, finding, context


@dataclass
class Validation:
    id: str
    original: str  # label of the outdated code + tests
    solution: str  # label of the reference fix + tests
    detail: str  # error/warning summary when the case is invalid

    @property
    def valid(self) -> bool:
        return self.original == Label.OUTDATED.value and self.solution == Label.CURRENT.value


def validate(
    cases: Sequence[FixCase], sandbox: Sandbox, workers: int = 8, timeout: float = 60.0
) -> list[Validation]:
    items = []
    for c in cases:
        items += [(unpack(c)[0], c.tests), (c.solution, c.tests)]
    runs = run_many(items, sandbox, workers, timeout)
    out = []
    for i, c in enumerate(cases):
        orig, sol = runs[2 * i], runs[2 * i + 1]
        lo = fixer_label(orig, items[2 * i][0])
        ls = fixer_label(sol, c.solution)
        detail = ""
        if ls != Label.CURRENT:
            detail = f"solution: {sol.error_type}: {sol.error_message} {sol.warnings[:1]}"
        elif lo != Label.OUTDATED:
            detail = f"original: exit={orig.exit_code} {orig.error_type}: {orig.error_message}"
        out.append(Validation(c.id, lo.value, ls.value, detail.strip()))
    return out


@dataclass
class CaseResult:
    id: str
    old_api: str
    hard: bool
    changed: bool
    label: str
    api_fixed: bool
    passes_tests: bool
    clean: bool
    error: str | None
    seconds: float
    fixed_code: str


def evaluate(
    fixer: Fixer,
    cases: Sequence[FixCase],
    sandbox: Sandbox,
    workers: int = 8,
    timeout: float = 60.0,
    progress: Callable[[str], None] | None = None,
) -> list[CaseResult]:
    """Generate fixes one by one (the LLM is the bottleneck), then verify them in parallel."""
    fixes, secs = [], []
    for c in cases:
        code, finding, context = case_inputs(c)
        t = time.perf_counter()
        fixes.append(fixer.fix(code, finding, context))
        secs.append(time.perf_counter() - t)
        if progress:
            progress(f"{c.id}: {secs[-1]:.1f}s")
    runs = run_many(
        [(f, c.tests) for f, c in zip(fixes, cases, strict=True)], sandbox, workers, timeout
    )
    results = []
    for c, fixed, r, s in zip(cases, fixes, runs, secs, strict=True):
        label = fixer_label(r, fixed)
        results.append(
            CaseResult(
                id=c.id,
                old_api=c.old_api,
                hard=c.hard,
                changed=fixed != unpack(c)[0],
                label=label.value,
                api_fixed=label != Label.OUTDATED,
                passes_tests=r.exit_code == 0 and not r.timed_out,
                clean=label == Label.CURRENT,
                error=f"{r.error_type}: {r.error_message}" if r.error_type else None,
                seconds=round(s, 2),
                fixed_code=fixed,
            )
        )
    return results


def summarize(results: Sequence[CaseResult]) -> dict[str, dict[str, float]]:
    """Shares per metric, for all cases and split into easy / hard."""
    groups = {
        "all": list(results),
        "easy": [r for r in results if not r.hard],
        "hard": [r for r in results if r.hard],
    }
    out = {}
    for name, rs in groups.items():
        n = len(rs)
        out[name] = {
            "n": n,
            **{
                m: round(sum(getattr(r, m) for r in rs) / n, 3) if n else 0.0
                for m in ("changed", "api_fixed", "passes_tests", "clean")
            },
        }
    if results:
        out["all"]["mean_seconds"] = round(sum(r.seconds for r in results) / len(results), 2)
    return out


def _sandbox(backend: str, image: str) -> Sandbox:
    from ..verifier.runner import ApptainerSandbox, DockerSandbox

    if backend == "docker":
        return DockerSandbox(image)
    if backend == "apptainer":
        return ApptainerSandbox(Path(image))
    raise typer.BadParameter(f"unknown backend {backend!r} (docker | apptainer)")


def main(
    model: Annotated[str, typer.Option(help="Ollama tag, or hf / hf:<repo>")] = "qwen2.5-coder:3b",
    host: Annotated[str, typer.Option(help="Ollama server URL")] = "http://localhost:11434",
    backend: Annotated[str, typer.Option(help="docker | apptainer")] = "docker",
    image: Annotated[str, typer.Option(help="Docker image tag or .sif path")] = "verifier:new",
    workers: int = 8,
    validate_only: Annotated[bool, typer.Option("--validate-only")] = False,
    only: Annotated[str | None, typer.Option(help="Comma-separated case ids")] = None,
    out: Annotated[Path | None, typer.Option(help="Results JSONL")] = None,
) -> None:
    """Validate the fixer test set, then score a fixer model on the valid cases."""
    from .llm import LLMFixer, make_client

    sandbox = _sandbox(backend, image)
    cases = [c for c in CASES if not only or c.id in only.split(",")]

    checks = validate(cases, sandbox, workers)
    for v in checks:
        if not v.valid:
            typer.echo(f"skip {v.id}: original={v.original} solution={v.solution} {v.detail}")
    valid_ids = {v.id for v in checks if v.valid}
    cases = [c for c in cases if c.id in valid_ids]
    typer.echo(f"{len(cases)} of {len(checks)} cases are valid")
    if validate_only or not cases:
        return

    fixer = LLMFixer(make_client(model, host))
    results = evaluate(fixer, cases, sandbox, workers, progress=lambda m: typer.echo(m, err=True))
    for r in results:
        mark = "ok  " if r.clean else "FAIL"
        typer.echo(f"{mark} {r.id:28} label={r.label:8} {r.error or ''}")
    summary = summarize(results)
    typer.echo(json.dumps(summary, indent=2))

    safe = model.replace(":", "_").replace("/", "_")
    out = out or DATA_DIR / "interim" / "fixer_eval" / f"{safe}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in results:
            f.write(json.dumps(asdict(r)) + "\n")
    typer.echo(f"wrote {out}")


if __name__ == "__main__":
    typer.run(main)
