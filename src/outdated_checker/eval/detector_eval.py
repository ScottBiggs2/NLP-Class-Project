"""Evaluate any Detector (rule baseline or ML) at the sample level."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from ..interfaces import Detector
from ..schemas import CodeSample, Label
from .metrics import PRF, macro_f1, per_class


@dataclass
class DetectorReport:
    macro_f1: float
    per_class: dict[str, PRF]
    n: int


def evaluate_detector(detector: Detector, samples: Iterable[CodeSample]) -> DetectorReport:
    """A sample is predicted outdated if the detector returns any finding. Only samples with a
    verifier label (CURRENT or OUTDATED) are scored; BROKEN/unlabeled samples are skipped.

    TODO: span-level scoring once gold spans exist.
    """
    y_true, y_pred = [], []
    for s in samples:
        if s.label not in (Label.CURRENT, Label.OUTDATED):
            continue
        y_true.append(s.label.value)
        y_pred.append(Label.OUTDATED.value if detector.predict(s.code) else Label.CURRENT.value)
    return DetectorReport(macro_f1(y_true, y_pred), per_class(y_true, y_pred), len(y_true))
