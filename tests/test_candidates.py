from pathlib import Path

from outdated_checker.baseline.rules import RuleTable
from outdated_checker.detector.candidates import (
    MARK,
    context_window,
    deprecated_names,
    find_candidates,
)

FIX = Path(__file__).parent / "fixtures"
NAMES = deprecated_names(RuleTable.load())


def _apis(code: str) -> list[tuple[str, int]]:
    return [(c.api, c.line) for c in find_candidates(code, NAMES)]


def test_names_come_from_last_part_of_old_api():
    assert {"append", "float", "int", "error_bad_lines", "load_boston"} == NAMES


def test_sample_old_resolves_known_calls_and_keeps_list_append_as_unknown():
    assert _apis((FIX / "sample_old.py").read_text()) == [
        ("pandas.DataFrame.append", 6),
        ("numpy.float", 7),
        ("pandas.read_csv.error_bad_lines", 8),
        ("sklearn.datasets.load_boston", 9),
        ("?.append", 11),
    ]


def test_unresolved_root_becomes_candidate():
    code = "class A:\n    def add(self, row):\n        self.df = self.df.append(row)\n"
    [c] = find_candidates(code, NAMES)
    assert (c.api, c.line, c.resolved) == ("?.append", 3, False)


def test_builtin_float_is_skipped_but_method_float_is_kept():
    code = "import torch\nx = float('1.5')\nt = torch.ones(2).float()\n"
    assert _apis(code) == [("?.float", 3)]


def test_unimported_bare_name_is_kept_but_assignment_is_not():
    code = "load_boston = None\ndata = load_boston()\n"
    assert _apis(code) == [("?.load_boston", 2)]


def test_syntax_error_falls_back_to_regex():
    code = "def f(:\n    self.df.append(row)\n    pd.read_csv('a', error_bad_lines=False)\n"
    assert _apis(code) == [("?.append", 2), ("?.error_bad_lines", 3)]


def test_context_window_marks_target_line():
    code = "\n".join(f"line{i}" for i in range(1, 21))
    window = context_window(code, 10).splitlines()
    assert window[0] == "line4"
    assert window[6] == MARK + "line10"
    assert window[-1] == "line12"
