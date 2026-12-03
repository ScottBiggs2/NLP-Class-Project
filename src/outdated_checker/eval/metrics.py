"""Classification metrics (dependency-free). Report macro-F1, not accuracy."""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class PRF:
    precision: float
    recall: float
    f1: float
    support: int


def _div(a: float, b: float) -> float:
    return a / b if b else 0.0


def per_class(y_true: Sequence[Hashable], y_pred: Sequence[Hashable]) -> dict[Hashable, PRF]:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred differ in length")
    out = {}
    for c in sorted(set(y_true) | set(y_pred), key=str):
        tp = sum(t == c and p == c for t, p in zip(y_true, y_pred, strict=True))
        fp = sum(t != c and p == c for t, p in zip(y_true, y_pred, strict=True))
        fn = sum(t == c and p != c for t, p in zip(y_true, y_pred, strict=True))
        p_, r_ = _div(tp, tp + fp), _div(tp, tp + fn)
        out[c] = PRF(p_, r_, _div(2 * p_ * r_, p_ + r_), tp + fn)
    return out


def macro_f1(y_true: Sequence[Hashable], y_pred: Sequence[Hashable]) -> float:
    scores = per_class(y_true, y_pred)
    return _div(sum(s.f1 for s in scores.values()), len(scores))
