from outdated_checker.baseline.rules import RuleTable
from outdated_checker.detector.candidates import deprecated_names, find_candidates
from outdated_checker.detector.dataset import WANG_RULES
from outdated_checker.detector.evaluate import strip_imports
from outdated_checker.detector.hard_cases import HARD_CASES, unpack


def test_every_hard_case_has_a_candidate_on_its_target_line():
    names = deprecated_names(RuleTable.load(WANG_RULES))
    for case in HARD_CASES:
        code, line = unpack(case)
        assert any(c.line == line for c in find_candidates(code, names)), case.id


def test_hard_cases_have_both_labels_and_unique_ids():
    assert {c.label for c in HARD_CASES} == {0, 1}
    assert len({c.id for c in HARD_CASES}) == len(HARD_CASES)


def test_strip_imports_shifts_the_target_line():
    code = "import torch\nfrom torch import nn\n\nx = torch.svd(a)\n"
    stripped, line = strip_imports(code, 4)
    assert stripped == "x = torch.svd(a)\n"
    assert line == 1
