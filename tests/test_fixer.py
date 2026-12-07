"""Fixer tests with a fake chat client: no Ollama or model needed."""

from pathlib import Path

from outdated_checker.baseline.rules import RuleDetector
from outdated_checker.fixer.llm import LLMFixer
from outdated_checker.fixer.prompt import build_messages, parse_fixed_code
from outdated_checker.fixer.retrieve import RuleNoteRetriever
from outdated_checker.schemas import ChangelogEntry, Finding

FIX = Path(__file__).parent / "fixtures"

HEAD = 'import pandas as pd\ndf = pd.DataFrame({"a": [1]})\n'
CODE = HEAD + 'df = df.append({"a": 2}, ignore_index=True)\n'
FINDING = Finding(
    old_api="pandas.DataFrame.append",
    new_api="pandas.concat",
    line=3,
    col=5,
    end_line=3,
    end_col=14,
    message="DataFrame.append removed in pandas 2.0.",
)


class FakeClient:
    def __init__(self, reply: str):
        self.reply = reply
        self.calls: list[list[dict[str, str]]] = []

    def chat(self, messages):
        self.calls.append(messages)
        return self.reply


def test_prompt_names_api_line_context_and_file():
    ctx = [ChangelogEntry(library="pandas", version="2.0", text="Use pd.concat.")]
    system, user = build_messages(CODE, FINDING, ctx)
    assert system["role"] == "system" and user["role"] == "user"
    body = user["content"]
    assert "Line 3" in body and "`pandas.DataFrame.append`" in body and "`pandas.concat`" in body
    assert 'df.append({"a": 2}, ignore_index=True)' in body
    assert "- pandas 2.0: Use pd.concat." in body
    assert CODE.rstrip() in body


def test_prompt_without_context_or_version():
    entry = ChangelogEntry(library="pandas", version="", text="x")
    _, user = build_messages(CODE, FINDING, [entry])
    assert "- pandas: x" in user["content"]
    _, user = build_messages(CODE, FINDING, [])
    assert "changelog" not in user["content"]


def test_parse_picks_longest_python_block():
    reply = "Here:\n```python\nx = 1\n```\nFull file:\n```python\nimport a\nx = 1\n```\n"
    assert parse_fixed_code(reply) == "import a\nx = 1\n"


def test_parse_bare_code_and_garbage():
    assert parse_fixed_code("x = 1") == "x = 1\n"
    assert parse_fixed_code("") is None
    assert parse_fixed_code("```bash\nls\n```") is None  # only a non-Python block


def test_fixer_returns_model_code():
    fixed = HEAD + 'df = pd.concat([df, pd.DataFrame({"a": [2]})], ignore_index=True)\n'
    client = FakeClient(f"```python\n{fixed}```")
    fixer = LLMFixer(client)
    assert fixer.fix(CODE, FINDING, []) == fixed
    assert len(client.calls) == 1 and fixer.last_reply is not None
    assert RuleDetector().predict(fixed) == []


def test_fixer_keeps_original_when_reply_unusable():
    assert LLMFixer(FakeClient("Sorry, I can't help.\n```\n```")).fix(CODE, FINDING, []) == CODE


def test_rule_note_retriever():
    findings = RuleDetector().predict((FIX / "sample_old.py").read_text())
    entries = RuleNoteRetriever().retrieve(findings[0])
    assert len(entries) == 1
    assert entries[0].library == "pandas" and "pd.concat" in entries[0].text
    assert entries[0].apis == ["pandas.DataFrame.append", "pandas.concat"]
    unknown = FINDING.model_copy(update={"old_api": "not.in.table"})
    assert RuleNoteRetriever().retrieve(unknown) == []


def test_make_client_routes_by_prefix(monkeypatch):
    from outdated_checker.fixer import llm

    seen = []
    monkeypatch.setattr(llm, "HFChatClient", lambda repo: seen.append(repo) or "hf-client")
    assert llm.make_client("hf") == "hf-client" and seen == [llm.HF_QWEN_REPO]
    assert llm.make_client("hf:me/model") == "hf-client" and seen[-1] == "me/model"
    ollama = llm.make_client("qwen2.5-coder:3b", "http://h:1")
    assert isinstance(ollama, llm.OllamaClient) and ollama.model == "qwen2.5-coder:3b"
