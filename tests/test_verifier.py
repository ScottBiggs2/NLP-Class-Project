import subprocess
from pathlib import Path

import pytest

from outdated_checker.schemas import Label, VerifierResult
from outdated_checker.verifier.harness import build_script, run_many, run_sample
from outdated_checker.verifier.label import label_run
from outdated_checker.verifier.runner import (
    ApptainerSandbox,
    DockerSandbox,
    SubprocessSandbox,
)

sandbox = SubprocessSandbox()  # trusted inline code only


def R(error_type=None, error_message=None, exit_code=1, warnings=()):
    return VerifierResult(
        exit_code=exit_code,
        error_type=error_type,
        error_message=error_message,
        warnings=list(warnings),
    )


# ---- end-to-end through a real (local, trusted) subprocess ----


def test_clean_run_is_current():
    r = run_sample("print('hi')", sandbox)
    assert r.exit_code == 0 and r.warnings == []
    assert label_run(r) == Label.CURRENT


def test_deprecation_warning_from_sample_is_outdated():
    r = run_sample("import warnings\nwarnings.warn('old', DeprecationWarning)", sandbox)
    assert r.exit_code == 0 and len(r.warnings) == 1
    assert label_run(r) == Label.OUTDATED


def test_warning_attributed_to_another_file_is_ignored():
    code = (
        "import warnings\n"
        "warnings.warn_explicit('internal', DeprecationWarning, '/site-packages/lib.py', 1)\n"
    )
    r = run_sample(code, sandbox)
    assert r.warnings == [] and len(r.other_warnings) == 1
    assert label_run(r) == Label.CURRENT


def test_removed_module_attribute_is_outdated():
    r = run_sample("import math\nmath.nope", sandbox)
    assert r.error_type == "AttributeError"
    assert label_run(r) == Label.OUTDATED


def test_failing_test_assert_is_broken():
    r = run_sample("def f(): return 1", sandbox, tests="assert f() == 2")
    assert r.error_type == "AssertionError"
    assert label_run(r) == Label.BROKEN


def test_passing_tests_is_current():
    r = run_sample("def f(): return 2", sandbox, tests="assert f() == 2")
    assert label_run(r) == Label.CURRENT


def test_unrelated_error_is_broken():
    assert label_run(run_sample("1/0", sandbox)) == Label.BROKEN


def test_timeout_is_broken():
    r = run_sample("while True: pass", sandbox, timeout=1)
    assert r.timed_out and label_run(r) == Label.BROKEN


def test_run_many_keeps_order():
    items = [("print(1)", None), ("1/0", None), ("print(3)", None)]
    out = run_many(items, sandbox, workers=3)
    assert [r.exit_code == 0 for r in out] == [True, False, True]


def test_build_script_appends_tests():
    assert build_script("x = 1", None) == "x = 1"
    assert build_script("x = 1\n", "assert x").endswith("assert x\n")


# ---- label heuristics (no execution) ----


@pytest.mark.parametrize(
    "result, code, expected",
    [
        # API-evolution failures
        (R("AttributeError", "module 'numpy' has no attribute 'float'"), None, Label.OUTDATED),
        (R("AttributeError", "'DataFrame' object has no attribute 'append'"), None, Label.OUTDATED),
        (R("AttributeError", "type object 'Foo' has no attribute 'bar'"), None, Label.OUTDATED),
        (R("ImportError", "cannot import name 'Mapping' from 'collections'"), None, Label.OUTDATED),
        (R("ModuleNotFoundError", "No module named 'imp'"), None, Label.OUTDATED),
        (
            R("ModuleNotFoundError", "No module named 'sklearn.cross_validation'"),
            None,
            Label.OUTDATED,
        ),
        (R("TypeError", "read_csv() got an unexpected keyword argument 'x'"), None, Label.OUTDATED),
        # ordinary bugs / missing deps must NOT be labeled outdated
        (R("AttributeError", "'list' object has no attribute 'push'"), None, Label.BROKEN),
        (R("AttributeError", "'NoneType' object has no attribute 'x'"), None, Label.BROKEN),
        (
            R("AttributeError", "'Stack' object has no attribute 'peek'"),
            "class Stack:\n  pass",
            Label.BROKEN,
        ),
        (R("ModuleNotFoundError", "No module named 'cv2'"), None, Label.BROKEN),
        (
            R("ImportError", "attempted relative import with no known parent package"),
            None,
            Label.BROKEN,
        ),
        (
            R("TypeError", "f() got an unexpected keyword argument 'y'"),
            "def f(x): pass",
            Label.BROKEN,
        ),
        (R("TypeError", "unsupported operand type(s) for +: 'int' and 'str'"), None, Label.BROKEN),
        (R("SyntaxError", "invalid syntax"), None, Label.BROKEN),
        (R("AssertionError", ""), None, Label.BROKEN),
    ],
)
def test_label_heuristics(result, code, expected):
    assert label_run(result, code=code) == expected


def test_fails_on_old_version_too_is_broken():
    new = R("AttributeError", "module 'math' has no attribute 'x'")
    old = R("AttributeError", "module 'math' has no attribute 'x'")
    assert label_run(new, old) == Label.BROKEN


def test_container_commands():
    f = Path("/tmp/s.py")
    cmd = DockerSandbox("img").command(f, name="n")
    joined = " ".join(cmd)
    assert "--network=none" in joined and "--read-only" in joined and "--name n" in joined
    assert any(a.endswith("/work/sample.py:ro") for a in ApptainerSandbox(Path("v.sif")).command(f))


# ---- real Docker (skipped when the image is not built) ----


def _have_image() -> bool:
    try:
        return (
            subprocess.run(
                ["docker", "image", "inspect", "verifier:new"], capture_output=True, timeout=20
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


@pytest.mark.skipif(not _have_image(), reason="verifier:new image not built")
class TestDocker:
    sb = DockerSandbox("verifier:new")

    def test_clean_and_deprecated(self):
        assert label_run(run_sample("print(1)", self.sb, 60)) == Label.CURRENT
        code = "import datetime\nprint(datetime.datetime.utcnow())\n"
        r = run_sample(code, self.sb, 60)
        assert r.warnings and label_run(r, code=code) == Label.OUTDATED

    def test_removed_stdlib_module(self):
        code = "import imp\n"
        assert label_run(run_sample(code, self.sb, 60), code=code) == Label.OUTDATED

    def test_no_network_and_readonly(self):
        r = run_sample("import socket\nsocket.create_connection(('1.1.1.1', 80), 3)", self.sb, 60)
        assert r.exit_code != 0
        r = run_sample("open('/work/x', 'w')", self.sb, 60)
        assert r.exit_code != 0

    def test_timeout_kills_container(self):
        r = run_sample("while True: pass", self.sb, timeout=3)
        assert r.timed_out
        ps = subprocess.run(
            ["docker", "ps", "-q", "--filter", "name=verifier-"], capture_output=True, text=True
        )
        assert ps.stdout.strip() == ""
