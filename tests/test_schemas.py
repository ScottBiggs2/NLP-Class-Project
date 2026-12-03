from outdated_checker.config import load_libraries
from outdated_checker.io import read_jsonl, write_jsonl
from outdated_checker.schemas import CodeSample, Label


def test_jsonl_roundtrip(tmp_path):
    p = tmp_path / "x.jsonl"
    items = [CodeSample(id="1", source="t", code="x", label=Label.OUTDATED)]
    assert write_jsonl(p, items) == 1
    assert list(read_jsonl(p, CodeSample)) == items


def test_libraries_config_loads():
    libs = load_libraries()
    assert set(libs) == {"pandas", "numpy", "scikit-learn", "torch"}
    assert libs["pandas"].aliases == {"pd": "pandas"}
