import pytest

from outdated_checker.eval.metrics import macro_f1, per_class


def test_perfect():
    assert macro_f1([0, 1, 1], [0, 1, 1]) == 1.0


def test_known_values():
    y_true = ["o", "o", "c", "c", "c", "c"]
    y_pred = ["o", "c", "c", "c", "c", "o"]
    s = per_class(y_true, y_pred)
    assert s["o"].precision == 0.5 and s["o"].recall == 0.5 and s["o"].f1 == 0.5
    assert s["c"].precision == 0.75 and s["c"].recall == 0.75
    assert macro_f1(y_true, y_pred) == pytest.approx((0.5 + 0.75) / 2)


def test_length_mismatch():
    with pytest.raises(ValueError):
        per_class([1], [1, 2])
