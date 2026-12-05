import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from outdated_checker.config import Nudge, load_nudges
from outdated_checker.data.prompts import build_all, build_prompts, pick_nudge
from outdated_checker.data.questions import find_entry_point, prepare, sample_questions
from outdated_checker.data.sources import AceCode
from outdated_checker.schemas import Question

TESTS = [
    "assert find_palindromes(['radar', 'hello']) == ['radar']",
    "assert find_palindromes([]) == []",
    "assert find_palindromes(['a']) == ['a']",
]


def Q(id="q1", tests=TESTS, text="Write a function that finds palindromes."):
    return Question(id=id, source="oss", text=text, tests=list(tests))


NUDGES = [Nudge(id="a", text="Use numpy."), Nudge(id="b", text="Use pandas.")]


# ---- entry point + filtering ----


def test_entry_point_is_most_called_non_builtin():
    assert find_entry_point(TESTS) == "find_palindromes"
    assert find_entry_point(["assert len(f(1)) == 2", "assert f(2) == 3"]) == "f"


def test_entry_point_ignores_names_the_tests_define():
    tests = ["def helper(x):\n    return x\nassert solve(helper(1)) == 1"]
    assert find_entry_point(tests) == "solve"


def test_entry_point_none_when_unparseable_or_builtin_only():
    assert find_entry_point(["assert (", "assert len([]) == 0"]) is None


def test_prepare_filters():
    assert prepare(Q()).entry_point == "find_palindromes"
    assert prepare(Q(tests=TESTS[:2])) is None  # too few tests
    assert prepare(Q(text="x" * 5000)) is None  # too long
    assert prepare(Q(tests=["assert len([]) == 0"] * 3)) is None  # no entry point


def test_sample_is_deterministic_and_order_independent():
    qs = [Q(id=f"q{i}") for i in range(100)]
    a = sample_questions(qs, 10, seed=1)
    b = sample_questions(list(reversed(qs)), 10, seed=1)
    assert [q.id for q in a] == [q.id for q in b] and len(a) == 10
    assert [q.id for q in sample_questions(qs, 10, seed=2)] != [q.id for q in a]
    assert all(q.entry_point for q in a)


# ---- prompts ----


def test_two_variants_share_question_id():
    plain, nudged = build_prompts(prepare(Q()), NUDGES)
    assert (plain.variant, nudged.variant) == ("plain", "nudged")
    assert plain.question_id == nudged.question_id == "q1"
    assert plain.prompt_id == "q1:plain" and nudged.prompt_id == "q1:nudged"
    assert plain.nudge_id is None and nudged.nudge_id in {"a", "b"}


def test_prompt_content():
    plain, nudged = build_prompts(prepare(Q()), NUDGES)
    u_plain = plain.messages[1]["content"]
    u_nudged = nudged.messages[1]["content"]
    assert "`find_palindromes`" in u_plain and TESTS[0] in u_plain
    assert u_nudged.startswith(u_plain)
    assert u_nudged.endswith("Use numpy.") or u_nudged.endswith("Use pandas.")
    assert plain.messages[0]["role"] == "system"


def test_multiline_tests_not_shown_as_examples():
    q = prepare(Q(tests=["try:\n    assert f(1) == 1\nexcept X:\n    pass", *TESTS]))
    text = build_prompts(q, NUDGES)[0].messages[1]["content"]
    assert "try:" not in text


def test_build_requires_entry_point():
    with pytest.raises(ValueError):
        build_prompts(Q(), NUDGES)


def test_nudge_choice_is_deterministic_and_covers_all():
    assert pick_nudge("q1", NUDGES, 0) == pick_nudge("q1", NUDGES, 0)
    seen = {pick_nudge(f"q{i}", NUDGES, 0).id for i in range(50)}
    assert seen == {"a", "b"}


def test_build_all_two_per_question():
    qs = [prepare(Q(id=f"q{i}")) for i in range(5)]
    assert len(list(build_all(qs, NUDGES))) == 10


# ---- config ----


def test_nudges_config_is_valid():
    nudges = load_nudges()
    assert len(nudges) >= 10
    assert len({n.id for n in nudges}) == len(nudges)  # unique ids
    assert all(n.text.strip().endswith(".") for n in nudges)


# ---- AceCode parquet loader (synthetic file; never touches the network) ----


def test_acecode_load_reads_only_needed_columns(tmp_path, monkeypatch):
    d = tmp_path / "data"
    d.mkdir()
    table = pa.table(
        {
            "id": ["oss_0", "oss_1"],
            "source": ["oss", "oss"],
            "question": ["Q0", "Q1"],
            "test_cases": [["assert f(1)"], ["assert g(2)", "assert g(3)"]],
            "inferences": [[{"completion": "x"}], [{"completion": "y"}]],  # must be ignored
        }
    )
    pq.write_table(table, d / "train-00000-of-00001.parquet")
    src = AceCode()
    monkeypatch.setattr(AceCode, "raw_dir", property(lambda self: tmp_path))
    qs = list(src.load())
    assert [q.id for q in qs] == ["oss_0", "oss_1"]
    assert qs[1].tests == ["assert g(2)", "assert g(3)"] and qs[1].text == "Q1"


def test_acecode_load_missing_files(tmp_path, monkeypatch):
    monkeypatch.setattr(AceCode, "raw_dir", property(lambda self: tmp_path))
    with pytest.raises(FileNotFoundError):
        list(AceCode().load())
