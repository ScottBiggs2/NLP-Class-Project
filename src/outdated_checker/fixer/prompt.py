"""Build the chat prompt for the fixer LLM and pull the fixed code out of its reply."""

from __future__ import annotations

from ..data.extract import extract_code_blocks
from ..schemas import ChangelogEntry, Finding

SYSTEM_PROMPT = (
    "You update Python code that uses deprecated or removed library APIs. "
    "Change only what is needed to replace the outdated usage with the current API, "
    "keep everything else exactly the same, and keep the code's behavior. "
    "Reply with the complete updated file in a single ```python code block and nothing else."
)


def build_messages(
    code: str, finding: Finding, context: list[ChangelogEntry]
) -> list[dict[str, str]]:
    """Chat messages (system + user) asking the model to fix one finding."""
    lines = code.splitlines()
    flagged = "\n".join(lines[finding.line - 1 : finding.end_line]).strip()

    issue = f"Line {finding.line} uses `{finding.old_api}`, which is outdated."
    if finding.new_api:
        issue += f" The current replacement is `{finding.new_api}`."
    parts = [issue, f"Flagged code:\n```python\n{flagged}\n```"]
    if finding.message:
        parts.append(f"Detector note: {finding.message}")
    if context:
        notes = "\n".join(
            f"- {' '.join(filter(None, [e.library, e.version]))}: {e.text}" for e in context
        )
        parts.append(f"Relevant changelog entries:\n{notes}")
    parts.append(f"Full file:\n```python\n{code.rstrip()}\n```")

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def parse_fixed_code(reply: str) -> str | None:
    """The fixed file from the model's reply: the longest Python code block, or the whole reply
    if it has no fences but looks like bare code. None if nothing usable came back."""
    blocks = [b for b in extract_code_blocks(reply) if b.code.strip()]
    if blocks:
        return max(blocks, key=lambda b: len(b.code)).code
    text = reply.strip()
    if text and "```" not in text:
        return text + "\n"
    return None
