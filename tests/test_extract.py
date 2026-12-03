from pathlib import Path

from outdated_checker.data.extract import extract_code_blocks

FIX = Path(__file__).parent / "fixtures"


def test_python_only_keeps_python_and_untagged():
    blocks = extract_code_blocks((FIX / "sample_answer.md").read_text())
    assert [b.lang for b in blocks] == ["python", ""]
    assert "df.append" in blocks[0].code


def test_all_langs():
    blocks = extract_code_blocks((FIX / "sample_answer.md").read_text(), python_only=False)
    assert [b.lang for b in blocks] == ["python", "bash", ""]
