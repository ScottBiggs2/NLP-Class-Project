"""JSON bridge for the VS Code extension's fix action (same pattern as vscode-extension/checker.py).

Run: `python -m outdated_checker.fixer.bridge`, with one JSON request on stdin.

Request:
    {"code": "<whole file>",
     "finding": {<a Finding exactly as checker.py returned it>},
     "model": "qwen2.5-coder:3b",            # optional
     "host": "http://localhost:11434"}       # optional

Response (stdout, one JSON object):
    {"fixed_code": "<whole fixed file>",
     "changed": true,                        # false: the model gave no usable change
     "edit": {"start_line": 3, "end_line": 3, "new_text": "df = pd.concat(...)\\n"}  # or null
     "resolved": true,                       # fewer rule-detector hits for this API than before;
                                             # null if the rule table does not cover the API
     "notes": ["DataFrame.append removed in pandas 2.0; use pd.concat([df, other])."],
     "model": "qwen2.5-coder:3b"}

`edit` replaces lines start_line..end_line (1-indexed, inclusive, in the ORIGINAL file) with
new_text. If start_line > end_line, it is a pure insertion before start_line. Applying `edit` or
replacing the whole file with `fixed_code` gives the same result; `edit` is the smaller preview.

On failure (Ollama not running, bad request) it prints the error on stderr and exits 1, like
checker.py. Nothing is printed to stdout except the response.
"""

from __future__ import annotations

import difflib
import json
import sys
from typing import Any

from ..baseline.rules import RuleDetector
from ..interfaces import Detector, Fixer, Retriever
from ..schemas import Finding
from .llm import DEFAULT_HOST, DEFAULT_MODEL, LLMFixer, OllamaClient
from .retrieve import RuleNoteRetriever


def line_edit(original: str, fixed: str) -> dict[str, Any] | None:
    """The single line range that covers every change between two versions of a file."""
    a, b = original.splitlines(keepends=True), fixed.splitlines(keepends=True)
    ops = [
        op
        for op in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes()
        if op[0] != "equal"
    ]
    if not ops:
        return None
    i1, j1 = ops[0][1], ops[0][3]
    i2, j2 = ops[-1][2], ops[-1][4]
    return {"start_line": i1 + 1, "end_line": i2, "new_text": "".join(b[j1:j2])}


def handle(
    request: dict[str, Any],
    fixer: Fixer,
    retriever: Retriever,
    detector: Detector,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    code = request["code"]
    finding = Finding.model_validate(request["finding"])
    context = retriever.retrieve(finding)
    fixed = fixer.fix(code, finding, context)
    still = [f for f in detector.predict(fixed) if f.old_api == finding.old_api]
    before = [f for f in detector.predict(code) if f.old_api == finding.old_api]
    return {
        "fixed_code": fixed,
        "changed": fixed != code,
        "edit": line_edit(code, fixed),
        # None when the rule table does not know this API (e.g. a CodeBERT-only finding).
        "resolved": len(still) < len(before) if before else None,
        "notes": [e.text for e in context],
        "model": model,
    }


def main() -> None:
    try:
        # utf-8-sig: tolerate a BOM (PowerShell adds one when piping into a process).
        request = json.loads(sys.stdin.buffer.read().decode("utf-8-sig"))
        model = request.get("model") or DEFAULT_MODEL
        client = OllamaClient(model=model, host=request.get("host") or DEFAULT_HOST)
        response = handle(request, LLMFixer(client), RuleNoteRetriever(), RuleDetector(), model)
        sys.stdout.write(json.dumps(response))
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
