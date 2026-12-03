"""Extract fenced code blocks from LLM answers."""

from __future__ import annotations

import re
from dataclasses import dataclass

_FENCE = re.compile(r"^```[ \t]*([\w+-]*)[^\n]*\n(.*?)^```[ \t]*$", re.DOTALL | re.MULTILINE)
_PY_LANGS = {"", "python", "py", "python3"}


@dataclass(frozen=True)
class CodeBlock:
    code: str
    lang: str
    index: int  # position among all fenced blocks in the answer


def extract_code_blocks(answer: str, python_only: bool = True) -> list[CodeBlock]:
    blocks = []
    for i, m in enumerate(_FENCE.finditer(answer)):
        lang = m.group(1).lower()
        if python_only and lang not in _PY_LANGS:
            continue
        blocks.append(CodeBlock(code=m.group(2), lang=lang, index=i))
    return blocks
