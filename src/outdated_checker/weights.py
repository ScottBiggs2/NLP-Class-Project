"""Where the published model weights live.

Both repo ids below point at published HuggingFace models. A local copy is used when present;
otherwise the needed files are downloaded on first use. If an id is ever set back to a
`HF_WEIGHTS_LINK_PLACEHOLDER...` string, loading fails with a clear message instead.
"""

from __future__ import annotations

from pathlib import Path

HF_BERT_REPO = "ScottBiggs2/codebert-outdated-api-detector"  # CodeBERT detector (torch + ONNX fp32)
HF_QWEN_REPO = "jfrancoboeta/Llama-distilled-Qwen2.5-Coder-1.5B-DPO-current-api"  # merged DPO model
# LoRA-only alternative (goes on Qwen/Qwen2.5-Coder-1.5B-Instruct): same name + "-lora"


def is_placeholder(repo: str) -> bool:
    return repo.startswith("HF_WEIGHTS_LINK_PLACEHOLDER")


def resolve_weights(
    local_dir: Path | str,
    repo: str,
    marker: str,
    hint: str = "",
    allow_patterns: list[str] | None = None,
) -> Path:
    """Return a directory holding the weights: `local_dir` if `marker` exists in it, else a
    HuggingFace snapshot of `repo` (only files matching `allow_patterns`, if given). Raises if
    the repo id is still a placeholder."""
    local_dir = Path(local_dir)
    if (local_dir / marker).exists():
        return local_dir
    if is_placeholder(repo):
        raise FileNotFoundError(
            f"no weights in {local_dir} and {repo} has not been replaced with a real "
            f"HuggingFace repo id yet (see src/outdated_checker/weights.py). {hint}".rstrip()
        )
    from huggingface_hub import snapshot_download  # imported lazily: only needed on a download

    return Path(snapshot_download(repo_id=repo, local_dir=local_dir, allow_patterns=allow_patterns))
