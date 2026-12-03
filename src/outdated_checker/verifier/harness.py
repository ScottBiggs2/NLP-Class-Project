"""Run a sample in a sandbox and distill the output into a VerifierResult."""

from __future__ import annotations

import re

from ..schemas import VerifierResult
from .runner import Sandbox

_WARNING = re.compile(
    r"^.*\b(DeprecationWarning|FutureWarning|PendingDeprecationWarning):.*$", re.M
)
_ERROR = re.compile(r"^(\w+(?:\.\w+)*(?:Error|Exception)):", re.M)


def run_sample(code: str, sandbox: Sandbox, timeout: float = 30.0) -> VerifierResult:
    raw = sandbox.run(code, timeout)
    errors = _ERROR.findall(raw.stderr)
    return VerifierResult(
        exit_code=raw.exit_code,
        stdout=raw.stdout,
        stderr=raw.stderr,
        warnings=[m.group(0).strip() for m in _WARNING.finditer(raw.stderr)],
        error_type=errors[-1].split(".")[-1] if errors else None,
        timed_out=raw.timed_out,
    )
