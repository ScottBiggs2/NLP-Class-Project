"""Sandboxes that execute a code sample and return raw process output.

Docker locally, Apptainer on Explorer. Model-generated code is untrusted: never run it
with SubprocessSandbox except on trusted fixtures.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass
class RawRun:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False


class Sandbox(Protocol):
    def run(self, code: str, timeout: float = 30.0) -> RawRun: ...


# Warnings are shown (not raised) so one run reports every deprecation the sample hits.
WARN_FLAGS = ["-W", "always::DeprecationWarning", "-W", "always::FutureWarning"]


def _exec(cmd: list[str], timeout: float) -> RawRun:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        return RawRun(-1, _text(e.stdout), _text(e.stderr), timed_out=True)
    return RawRun(p.returncode, p.stdout, p.stderr)


def _text(v: str | bytes | None) -> str:
    if v is None:
        return ""
    return v.decode(errors="replace") if isinstance(v, bytes) else v


class SubprocessSandbox:
    """UNSAFE: runs in the current environment with no isolation. Trusted code / tests only."""

    def run(self, code: str, timeout: float = 30.0) -> RawRun:
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "sample.py"
            f.write_text(code)
            return _exec([sys.executable, *WARN_FLAGS, str(f)], timeout)


class DockerSandbox:
    """Runs the sample in the image from docker/Dockerfile.verifier. (Untested without Docker.)"""

    def __init__(self, image: str):
        self.image = image

    def command(self, host_file: Path) -> list[str]:
        return [
            "docker", "run", "--rm", "--network=none", "--memory=2g", "--cpus=1",
            "-v", f"{host_file}:/work/sample.py:ro",
            self.image, *WARN_FLAGS, "/work/sample.py",
        ]  # fmt: skip

    def run(self, code: str, timeout: float = 30.0) -> RawRun:
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "sample.py"
            f.write_text(code)
            return _exec(self.command(f), timeout)


class ApptainerSandbox:
    """Runs the sample in a .sif built from docker/apptainer.def. (Untested without Apptainer.)"""

    def __init__(self, sif: Path):
        self.sif = sif

    def command(self, host_file: Path) -> list[str]:
        return [
            "apptainer", "exec", "--containall",
            "--bind", f"{host_file}:/work/sample.py:ro",
            str(self.sif), "python", *WARN_FLAGS, "/work/sample.py",
        ]  # fmt: skip

    def run(self, code: str, timeout: float = 30.0) -> RawRun:
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "sample.py"
            f.write_text(code)
            return _exec(self.command(f), timeout)
