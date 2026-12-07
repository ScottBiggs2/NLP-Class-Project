"""Command line demo: `python -m outdated_checker.fixer FILE`.

Detects outdated calls with the rule baseline, fixes them one at a time with Qwen (Ollama) and
prints a diff. Kept here instead of cli.py so this branch does not touch shared files.
"""

from __future__ import annotations

import difflib
from pathlib import Path
from typing import Annotated

import typer

from ..baseline.rules import RuleDetector, RuleTable
from ..config import DEFAULT_RULES
from .llm import DEFAULT_HOST, DEFAULT_MODEL, LLMFixer, make_client
from .retrieve import RuleNoteRetriever


def fix_file(
    file: Path,
    model: Annotated[str, typer.Option(help="Ollama tag, or hf / hf:<repo>")] = DEFAULT_MODEL,
    host: Annotated[str, typer.Option(help="Ollama server URL")] = DEFAULT_HOST,
    rules: Annotated[Path, typer.Option(help="Rule table JSON")] = DEFAULT_RULES,
    out: Annotated[Path | None, typer.Option(help="Write the fixed file here")] = None,
) -> None:
    """Fix every outdated call the rule baseline finds in FILE and print a diff."""
    table = RuleTable.load(rules)
    detector, retriever = RuleDetector(table), RuleNoteRetriever(table)
    fixer = LLMFixer(make_client(model, host))

    original = code = file.read_text()
    attempted: set[tuple[str, str]] = set()  # (old_api, flagged line text) already tried
    while True:
        # Re-detect after every fix: line numbers shift and one rewrite can fix several spots.
        lines = code.splitlines()
        todo = [
            f for f in detector.predict(code) if (f.old_api, lines[f.line - 1]) not in attempted
        ]
        if not todo:
            break
        f = todo[0]
        attempted.add((f.old_api, lines[f.line - 1]))
        typer.echo(f"fixing line {f.line}: {f.old_api} -> {f.new_api or '?'}", err=True)
        code = fixer.fix(code, f, retriever.retrieve(f))

    diff = difflib.unified_diff(
        original.splitlines(keepends=True),
        code.splitlines(keepends=True),
        fromfile=str(file),
        tofile=f"{file} (fixed)",
    )
    typer.echo("".join(diff) or "no changes")
    if out:
        out.write_text(code)
    remaining = detector.predict(code)
    for f in remaining:
        typer.echo(f"still flagged: line {f.line}: {f.old_api}", err=True)
    raise typer.Exit(1 if remaining else 0)


if __name__ == "__main__":
    typer.run(fix_file)
