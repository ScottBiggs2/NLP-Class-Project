"""Sandboxes that execute a code sample and return raw process output.

Docker locally, Apptainer on Explorer. Model-generated code is untrusted: never run it
with SubprocessSandbox except on trusted fixtures.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

# Every sandbox names the sample file this, so warning locations can be attributed to it.
SAMPLE_NAME = "sample.py"
MAX_OUTPUT_CHARS = 200_000


@dataclass
class RawRun:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False


class Sandbox(Protocol):
    def run(self, code: str, timeout: float = 30.0) -> RawRun: ...


# Show each deprecation once per location, from every module (Python hides DeprecationWarning
# outside __main__ by default). "always" would flood stderr from loops.
WARN_FLAGS = ["-W", "default::DeprecationWarning", "-W", "default::FutureWarning"]


def _text(v: str | bytes | None) -> str:
    if v is None:
        return ""
    s = v.decode(errors="replace") if isinstance(v, bytes) else v
    return s[:MAX_OUTPUT_CHARS]


def _exec(cmd: list[str], timeout: float, on_timeout: Callable[[], None] | None = None) -> RawRun:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        if on_timeout:
            on_timeout()
        return RawRun(-1, _text(e.stdout), _text(e.stderr), timed_out=True)
    return RawRun(p.returncode, _text(p.stdout), _text(p.stderr))


class SubprocessSandbox:
    """UNSAFE: runs in the current environment with no isolation. Trusted code / tests only."""

    def run(self, code: str, timeout: float = 30.0) -> RawRun:
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / SAMPLE_NAME
            f.write_text(code)
            return _exec([sys.executable, *WARN_FLAGS, str(f)], timeout)


class DockerSandbox:
    """Runs the sample in the image built from docker/Dockerfile.verifier.

    No network, read-only root, small tmpfs for caches, no capabilities, bounded CPU/memory/pids.
    """

    def __init__(self, image: str, memory: str = "2g", cpus: float = 1.0):
        self.image = image
        self.memory = memory
        self.cpus = cpus

    def command(self, host_file: Path, name: str | None = None) -> list[str]:
        return [
            "docker", "run", "--rm", *(["--name", name] if name else []),
            "--network=none", f"--memory={self.memory}", f"--cpus={self.cpus}",
            "--pids-limit=256", "--read-only", "--cap-drop=ALL",
            "--security-opt", "no-new-privileges",
            "--tmpfs", "/tmp:size=128m", "--tmpfs", "/home/sandbox:size=128m",
            "-v", f"{host_file}:/work/{SAMPLE_NAME}:ro",
            self.image, *WARN_FLAGS, f"/work/{SAMPLE_NAME}",
        ]  # fmt: skip

    def run(self, code: str, timeout: float = 30.0) -> RawRun:
        name = f"verifier-{uuid.uuid4().hex[:12]}"

        def kill() -> None:
            # Killing the `docker run` client does not stop the container; remove it explicitly.
            subprocess.run(["docker", "rm", "-f", name], capture_output=True)

        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / SAMPLE_NAME
            f.write_text(code)
            return _exec(self.command(f, name), timeout, on_timeout=kill)


class ApptainerSandbox:
    """Runs the sample in a .sif built from docker/apptainer.def. (Untested without Apptainer.)"""

    def __init__(self, sif: Path):
        self.sif = sif

    def command(self, host_file: Path) -> list[str]:
        return [
            "apptainer", "exec", "--containall",
            "--bind", f"{host_file}:/work/{SAMPLE_NAME}:ro",
            str(self.sif), "python", *WARN_FLAGS, f"/work/{SAMPLE_NAME}",
        ]  # fmt: skip

    def run(self, code: str, timeout: float = 30.0) -> RawRun:
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / SAMPLE_NAME
            f.write_text(code)
            return _exec(self.command(f), timeout)
