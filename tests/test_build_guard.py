"""Sandbox-down guard in build-dataset and the label fixes for removed-API messages."""

import pytest

from outdated_checker.data.build import check_sandbox, label_samples, sandbox_failed
from outdated_checker.schemas import CodeSample, Label, Question, VerifierResult
from outdated_checker.verifier.label import label_run
from outdated_checker.verifier.runner import RawRun

DOCKER_DOWN = (
    "failed to connect to the docker API at npipe:////./pipe/dockerDesktopLinuxEngine; "
    "check if the path is correct and if the daemon is running"
)


class DownSandbox:
    def run(self, code, timeout=30.0):
        return RawRun(1, "", DOCKER_DOWN)


class FlakySandbox:
    """Works for the preflight, then Docker stops."""

    def __init__(self):
        self.calls = 0

    def run(self, code, timeout=30.0):
        self.calls += 1
        if self.calls == 1:
            return RawRun(0, "sandbox-ok\n", "")
        return RawRun(1, "", DOCKER_DOWN)


def _sample():
    s = CodeSample(id="q:plain:0", source="t", code="def f(): return 1", question_id="q")
    return [s], {"q": Question(id="q", source="t", text="", tests=["assert f() == 1"])}


def test_sandbox_failed_detects_docker_down_only():
    assert sandbox_failed(VerifierResult(exit_code=1, stderr=DOCKER_DOWN))
    assert not sandbox_failed(VerifierResult(exit_code=1, stderr="x", error_type="AssertionError"))
    assert not sandbox_failed(VerifierResult(exit_code=0))


def test_preflight_fails_fast_when_docker_is_down():
    with pytest.raises(RuntimeError, match="Docker"):
        check_sandbox(DownSandbox())


def test_label_samples_refuses_to_label_when_docker_stops_midway():
    samples, questions = _sample()
    with pytest.raises(RuntimeError, match="could not start the sandbox"):
        label_samples(samples, questions, FlakySandbox(), workers=1)


def _failed(err_type, msg):
    return VerifierResult(exit_code=1, error_type=err_type, error_message=msg)


def test_removed_api_messages_are_outdated():
    numpy_msg = "`np.alltrue` was removed in the NumPy 2.0 release. Use `np.all` instead."
    torch_msg = "This function was deprecated since version 1.9 and is now removed."
    assert label_run(_failed("AttributeError", numpy_msg)) == Label.OUTDATED
    assert label_run(_failed("RuntimeError", torch_msg)) == Label.OUTDATED


def test_coroutine_attribute_error_is_a_bug_not_outdated():
    msg = "'coroutine' object has no attribute 'capacity'"
    assert label_run(_failed("AttributeError", msg)) == Label.BROKEN


def test_split_is_independent_of_question_selection():
    """sample_questions keeps the smallest sha1(f"{seed}:{id}"); the split must not reuse that
    hash, or every selected question lands in train."""
    import hashlib

    from outdated_checker.data.build import split_pairs
    from outdated_checker.schemas import PreferencePair

    ids = sorted(
        (f"q{i}" for i in range(5000)), key=lambda q: hashlib.sha1(f"0:{q}".encode()).hexdigest()
    )
    msg = [{"role": "user", "content": "x"}]
    pairs = [
        PreferencePair(question_id=q, prompt=msg, chosen=msg, rejected=msg,
                       chosen_id="c", rejected_id="r")
        for q in ids[:500]
    ]  # fmt: skip
    train, val, test = split_pairs(pairs, seed=0)
    assert len(val) > 20 and len(test) > 20
