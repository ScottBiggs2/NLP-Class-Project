"""Fixer test set and evaluation logic, with a fake sandbox (no Docker or model needed)."""

import ast

import pytest

from outdated_checker.fixer.cases import CASES, TARGET, unpack
from outdated_checker.fixer.evaluate import case_inputs, evaluate, summarize, validate
from outdated_checker.verifier.runner import RawRun


@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_case_is_well_formed(case):
    assert case.code.count(TARGET) == 1
    assert TARGET not in case.solution and TARGET not in case.tests
    code, line = unpack(case)
    ast.parse(code)
    ast.parse(case.solution)
    ast.parse(case.tests)
    assert code != case.solution
    # The flagged line mentions the last part of the old API (method, function or kwarg name).
    assert case.old_api.split(".")[-1] in code.splitlines()[line - 1]


def test_case_ids_unique():
    ids = [c.id for c in CASES]
    assert len(ids) == len(set(ids))


def test_case_inputs_point_at_flagged_line():
    case = next(c for c in CASES if c.id == "df_append_row")
    code, finding, context = case_inputs(case)
    line = code.splitlines()[finding.line - 1]
    assert ".append(" in line and line[finding.col :].startswith("return")
    assert finding.old_api == "pandas.DataFrame.append" and finding.new_api == "pandas.concat"
    assert context[0].text == case.note


class FakeSandbox:
    """Code still containing a case's original flagged line fails like a removed API would;
    everything else exits 0."""

    def __init__(self, outdated_lines):
        self.outdated_lines = outdated_lines

    def run(self, code, timeout=30.0):
        if any(line in code for line in self.outdated_lines):
            msg = "AttributeError: module 'x' has no attribute 'old'"
            return RawRun(1, "", f"Traceback...\n{msg}\n")
        return RawRun(0, "", "")


def _sandbox_for(cases):
    lines = set()
    for c in cases:
        code, line = unpack(c)
        lines.add(code.splitlines()[line - 1].strip())
    return FakeSandbox(lines)


class SolutionFixer:
    """Returns the reference solution: a perfect fixer."""

    def __init__(self, cases):
        self.by_code = {unpack(c)[0]: c.solution for c in cases}

    def fix(self, code, finding, context):
        return self.by_code[code]


class NoopFixer:
    def fix(self, code, finding, context):
        return code


CASES_SUBSET = [c for c in CASES if c.id in {"df_append_row", "np_product", "torch_solve"}]


def test_validate_with_fake_sandbox():
    checks = validate(CASES_SUBSET, _sandbox_for(CASES_SUBSET), workers=2)
    assert [v.valid for v in checks] == [True, True, True]


def test_perfect_and_noop_fixers():
    sandbox = _sandbox_for(CASES_SUBSET)
    good = summarize(evaluate(SolutionFixer(CASES_SUBSET), CASES_SUBSET, sandbox, workers=2))
    assert good["all"]["clean"] == 1.0 and good["all"]["changed"] == 1.0
    assert good["hard"]["n"] == 1 and good["easy"]["n"] == 2

    bad = summarize(evaluate(NoopFixer(), CASES_SUBSET, sandbox, workers=2))
    assert bad["all"]["clean"] == 0.0 and bad["all"]["changed"] == 0.0
    assert bad["all"]["api_fixed"] == 0.0


def test_fixer_label_recognizes_removed_api_messages():
    from outdated_checker.fixer.evaluate import fixer_label
    from outdated_checker.schemas import Label, VerifierResult

    def run(err_type, msg):
        return VerifierResult(exit_code=1, error_type=err_type, error_message=msg)

    numpy_msg = "`np.alltrue` was removed in the NumPy 2.0 release. Use `np.all` instead."
    torch_msg = "This function was deprecated since version 1.9 and is now removed."
    assert fixer_label(run("AttributeError", numpy_msg), "") == Label.OUTDATED
    assert fixer_label(run("RuntimeError", torch_msg), "") == Label.OUTDATED
    assert fixer_label(run("AssertionError", ""), "") == Label.BROKEN
    assert fixer_label(run("KeyError", "'x'"), "") == Label.BROKEN


def test_summarize_empty():
    assert summarize([])["all"]["n"] == 0
