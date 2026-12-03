"""Train/val/test splitting, including the leakage-check split."""

from __future__ import annotations

import hashlib
from datetime import date

from ..schemas import ApiMapping, CodeSample


def hash_split(
    samples: list[CodeSample],
    fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 0,
) -> tuple[list[CodeSample], list[CodeSample], list[CodeSample]]:
    """Deterministic split keyed on sample id, so reruns and new data keep assignments stable."""
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("fractions must sum to 1")
    train, val, test = [], [], []
    for s in samples:
        u = int(hashlib.sha1(f"{seed}:{s.id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        if u < fractions[0]:
            train.append(s)
        elif u < fractions[0] + fractions[1]:
            val.append(s)
        else:
            test.append(s)
    return train, val, test


def leakage_split(
    samples: list[CodeSample], mappings: list[ApiMapping], cutoff: date
) -> tuple[list[CodeSample], list[CodeSample]]:
    """Split by whether a sample uses an API deprecated after `cutoff` (a base model's data cutoff).

    Returns (seen, unseen). `unseen` is the leakage-check test set: deprecations the base model
    cannot have memorized. Samples with no known outdated API go to `seen`.
    """
    late = {m.old_api for m in mappings if m.deprecated_on and m.deprecated_on > cutoff}
    seen, unseen = [], []
    for s in samples:
        (unseen if late.intersection(s.outdated_apis) else seen).append(s)
    return seen, unseen
