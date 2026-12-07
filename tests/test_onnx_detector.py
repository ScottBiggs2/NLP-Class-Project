"""ONNX detector tests. Skipped unless the `onnx` extra is installed.

The end-to-end check needs an exported model: set OUTDATED_CHECKER_ONNX_DIR to a folder made by
`python -m outdated_checker.detector.onnx_export` (exporting takes about a minute, so it is not
done inside the test run).
"""

import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("tokenizers")

from outdated_checker.detector.onnx_detector import (  # noqa: E402
    OnnxCodeBertDetector,
    _softmax_pos,
)

ONNX_DIR = os.environ.get("OUTDATED_CHECKER_ONNX_DIR")
FIXTURE = Path(__file__).parent / "fixtures" / "sample_old.py"


def test_softmax_positive_class():
    logits = np.array([[0.0, 0.0], [0.0, 1000.0], [1000.0, 0.0], [1.0, 2.0]])
    p = _softmax_pos(logits)
    assert p[0] == pytest.approx(0.5)
    assert p[1] == pytest.approx(1.0)
    assert p[2] == pytest.approx(0.0)
    assert p[3] == pytest.approx(1 / (1 + np.exp(-1)))


def test_missing_model_dir_raises(tmp_path, monkeypatch):
    # a placeholder repo id means "nothing published": no network, a clear error
    monkeypatch.setattr(
        "outdated_checker.detector.onnx_detector.HF_BERT_REPO", "HF_WEIGHTS_LINK_PLACEHOLDER_BERT"
    )
    with pytest.raises(FileNotFoundError, match="onnx_export"):
        OnnxCodeBertDetector(tmp_path)


@pytest.mark.skipif(not ONNX_DIR, reason="set OUTDATED_CHECKER_ONNX_DIR to an exported model")
@pytest.mark.parametrize("quantized", [False, True])
def test_end_to_end_on_fixture(quantized):
    det = OnnxCodeBertDetector(ONNX_DIR, quantized=quantized, threshold=0.0)
    findings = det.predict(FIXTURE.read_text())
    # threshold 0: every candidate is reported, so this checks the plumbing, not the model
    assert findings and all(0.0 <= f.score <= 1.0 for f in findings)
    assert det.predict("x = 1\n") == []
