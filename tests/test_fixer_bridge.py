"""Tests for the extension-facing JSON bridge (no Ollama needed)."""

import json
import os
import subprocess
import sys
from pathlib import Path

from outdated_checker.baseline.rules import RuleDetector
from outdated_checker.fixer.bridge import handle, line_edit
from outdated_checker.fixer.llm import LLMFixer
from outdated_checker.fixer.retrieve import RuleNoteRetriever

SRC = Path(__file__).resolve().parents[1] / "src"

HEAD = 'import pandas as pd\ndf = pd.DataFrame({"a": [1]})\n'
CODE = HEAD + 'df = df.append({"a": 2}, ignore_index=True)\nprint(df)\n'
NEW_LINE = 'df = pd.concat([df, pd.DataFrame({"a": [2]})], ignore_index=True)\n'
FIXED = HEAD + NEW_LINE + "print(df)\n"


class FakeClient:
    def __init__(self, reply):
        self.reply = reply

    def chat(self, messages):
        return self.reply


def run(reply, code=CODE):
    # The finding as the extension receives it from checker.py (Finding.model_dump()).
    finding = RuleDetector().predict(code)[0].model_dump()
    req = json.loads(json.dumps({"code": code, "finding": finding}))  # survives a JSON round trip
    return handle(req, LLMFixer(FakeClient(reply)), RuleNoteRetriever(), RuleDetector())


def test_successful_fix_response():
    resp = run(f"```python\n{FIXED}```")
    assert resp["fixed_code"] == FIXED
    assert resp["changed"] is True
    assert resp["edit"] == {"start_line": 3, "end_line": 3, "new_text": NEW_LINE}
    assert resp["resolved"] is True
    assert "pd.concat" in resp["notes"][0]
    json.dumps(resp)  # serializable


def test_unusable_reply_means_no_change():
    resp = run("I cannot do that.\n```\n```")
    assert resp["fixed_code"] == CODE
    assert resp["changed"] is False and resp["edit"] is None and resp["resolved"] is False


def test_line_edit_applies_back_to_fixed():
    original = "a\nb\nc\nd\n"
    variants = [
        "a\nB\nc\nd\n",
        "a\nb\nX\nY\nc\nd\n",
        "a\nd\n",
        "Z\na\nb\nc\nd\n",
        "a\nb\nc\nd\nE\n",
    ]
    for fixed in variants:
        e = line_edit(original, fixed)
        lines = original.splitlines(keepends=True)
        rebuilt = lines[: e["start_line"] - 1] + [e["new_text"]] + lines[e["end_line"] :]
        assert "".join(rebuilt) == fixed
    assert line_edit(original, original) is None


def test_bridge_reports_errors_on_stderr():
    # Port 9 is unused: the bridge must fail cleanly (exit 1, message on stderr, stdout empty).
    finding = RuleDetector().predict(CODE)[0].model_dump()
    req = {
        "code": CODE,
        "finding": finding,
        "model": "qwen2.5-coder:3b",  # pin Ollama: the default now loads the real HF model
        "host": "http://127.0.0.1:9",
    }
    proc = subprocess.run(
        [sys.executable, "-m", "outdated_checker.fixer.bridge"],
        input=json.dumps(req),
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(SRC)},
    )
    assert proc.returncode == 1
    assert proc.stdout == ""
    assert "Ollama" in proc.stderr
