from pathlib import Path

from outdated_checker.schemas import Label, VerifierResult
from outdated_checker.verifier.harness import run_sample
from outdated_checker.verifier.label import label_run
from outdated_checker.verifier.runner import (
    ApptainerSandbox,
    DockerSandbox,
    SubprocessSandbox,
)

sandbox = SubprocessSandbox()  # trusted inline code only


def test_clean_run_is_current():
    r = run_sample("print('hi')", sandbox)
    assert r.exit_code == 0 and r.warnings == []
    assert label_run(r) == Label.CURRENT


def test_deprecation_warning_is_outdated():
    r = run_sample("import warnings\nwarnings.warn('old', DeprecationWarning)", sandbox)
    assert r.exit_code == 0 and len(r.warnings) == 1
    assert label_run(r) == Label.OUTDATED


def test_removed_attribute_is_outdated():
    r = run_sample("import math\nmath.nope", sandbox)
    assert r.error_type == "AttributeError"
    assert label_run(r) == Label.OUTDATED


def test_unrelated_error_is_broken():
    r = run_sample("1/0", sandbox)
    assert label_run(r) == Label.BROKEN


def test_fails_on_old_version_too_is_broken():
    new = VerifierResult(exit_code=1, error_type="AttributeError")
    old = VerifierResult(exit_code=1, error_type="AttributeError")
    assert label_run(new, old) == Label.BROKEN


def test_timeout_is_broken():
    r = run_sample("while True: pass", sandbox, timeout=1)
    assert r.timed_out and label_run(r) == Label.BROKEN


def test_container_commands_mount_sample_readonly():
    f = Path("/tmp/s.py")
    assert "none" in " ".join(DockerSandbox("img").command(f))
    assert any(a.endswith("/work/sample.py:ro") for a in ApptainerSandbox(Path("v.sif")).command(f))
