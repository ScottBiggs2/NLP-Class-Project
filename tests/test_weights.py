"""resolve_weights: local copy first, then a HuggingFace download; no real network in tests."""

import pytest

from outdated_checker import weights


def test_uses_local_dir_when_marker_exists(tmp_path):
    (tmp_path / "model.onnx").write_bytes(b"x")
    assert weights.resolve_weights(tmp_path, "user/repo", "model.onnx") == tmp_path


def test_downloads_only_the_requested_files(tmp_path, monkeypatch):
    calls = {}

    def fake_snapshot_download(**kwargs):
        calls.update(kwargs)
        return str(tmp_path)

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)
    out = weights.resolve_weights(tmp_path, "user/repo", "model.onnx", allow_patterns=["*.onnx"])
    assert out == tmp_path
    assert calls == {"repo_id": "user/repo", "local_dir": tmp_path, "allow_patterns": ["*.onnx"]}


def test_placeholder_repo_raises_without_network(tmp_path):
    with pytest.raises(FileNotFoundError, match="weights.py"):
        weights.resolve_weights(tmp_path, "HF_WEIGHTS_LINK_PLACEHOLDER_X", "model.onnx")


def test_published_ids_are_not_placeholders():
    assert not weights.is_placeholder(weights.HF_BERT_REPO)
    assert not weights.is_placeholder(weights.HF_QWEN_REPO)
