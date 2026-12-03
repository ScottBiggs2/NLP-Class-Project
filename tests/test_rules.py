from pathlib import Path

from outdated_checker.baseline.rules import RuleDetector

FIX = Path(__file__).parent / "fixtures"


def test_sample_old_flags_expected_apis_and_not_list_append():
    findings = RuleDetector().predict((FIX / "sample_old.py").read_text())
    assert [(f.old_api, f.line) for f in findings] == [
        ("pandas.DataFrame.append", 6),
        ("numpy.float", 7),
        ("pandas.read_csv.error_bad_lines", 8),
        ("sklearn.datasets.load_boston", 9),
    ]


def test_syntax_error_returns_no_findings():
    assert RuleDetector().predict("def (:") == []


def test_clean_code():
    assert RuleDetector().predict("import pandas as pd\npd.concat([])") == []
