"""Run a sample in a sandbox and distill the output into a VerifierResult."""

from __future__ import annotations

import ntpath
import re
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

from ..schemas import VerifierResult
from .runner import SAMPLE_NAME, Sandbox

# `/work/sample.py:10: FutureWarning: message` (Python's default warning format on stderr)
_WARNING = re.compile(
    r"^(?P<file>[^\n]*?):(?P<line>\d+): "
    r"(?P<cat>DeprecationWarning|FutureWarning|PendingDeprecationWarning): (?P<msg>.*)$",
    re.M,
)
_ERROR = re.compile(r"^(\w+(?:\.\w+)*(?:Error|Exception))(?::[ \t]*(.*))?$", re.M)


def build_script(code: str, tests: str | None = None) -> str:
    """Sample code followed by its test asserts, so one run reports both API failures and wrong
    answers. Tests share the sample's file, so their warnings are attributed to the sample too."""
    if not tests:
        return code
    return f"{code.rstrip()}\n\n\n# ---- tests ----\n{tests.rstrip()}\n"


def run_sample(
    code: str, sandbox: Sandbox, timeout: float = 30.0, tests: str | None = None
) -> VerifierResult:
    raw = sandbox.run(build_script(code, tests), timeout)
    sample_warnings, other_warnings = [], []
    for m in _WARNING.finditer(raw.stderr):
        line = m.group(0).strip()
        # Only warnings located in the sample count. Library-internal ones (stacklevel pointing
        # inside a package) say nothing about whether the sample uses an outdated API.
        # ntpath splits on both / and \, so Docker paths and local Windows paths both work
        if ntpath.basename(m.group("file")) == SAMPLE_NAME:
            sample_warnings.append(line)
        else:
            other_warnings.append(line)
    errors = _ERROR.findall(raw.stderr)
    return VerifierResult(
        exit_code=raw.exit_code,
        stdout=raw.stdout,
        stderr=raw.stderr,
        warnings=sample_warnings,
        other_warnings=other_warnings,
        error_type=errors[-1][0].split(".")[-1] if errors else None,
        error_message=errors[-1][1] if errors else None,
        timed_out=raw.timed_out,
    )


def run_many(
    items: Sequence[tuple[str, str | None]],
    sandbox: Sandbox,
    workers: int = 8,
    timeout: float = 30.0,
) -> list[VerifierResult]:
    """Run (code, tests) pairs concurrently; results keep the input order."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda it: run_sample(it[0], sandbox, timeout, it[1]), items))
