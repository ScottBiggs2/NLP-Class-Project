"""Turn verifier results into dataset labels."""

from __future__ import annotations

from ..schemas import Label, VerifierResult

# Exceptions that typically mean "this API no longer exists / changed signature".
_API_ERRORS = {"AttributeError", "ImportError", "ModuleNotFoundError"}


def _api_failure(r: VerifierResult) -> bool:
    if r.error_type in _API_ERRORS:
        return True
    return r.error_type == "TypeError" and "unexpected keyword argument" in r.stderr


def label_run(new: VerifierResult, old: VerifierResult | None = None) -> Label:
    """Label a sample from its run on the newest library version.

    If `old` (a run on the pinned older version) is given, it disambiguates: a sample that
    also fails on the old version is BROKEN rather than OUTDATED.
    """
    if new.timed_out:
        return Label.BROKEN
    if old is not None and (old.timed_out or old.exit_code != 0):
        return Label.BROKEN
    if new.exit_code == 0:
        return Label.OUTDATED if new.warnings else Label.CURRENT
    if _api_failure(new):
        return Label.OUTDATED
    return Label.BROKEN
