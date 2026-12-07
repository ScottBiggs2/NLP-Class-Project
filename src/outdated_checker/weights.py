"""Where the published model weights live.

Replace the two placeholder strings below with the HuggingFace repo ids (e.g. "user/repo") once
the collaborators publish. Until then a local copy is used when present, and loading anything
else fails with a clear message instead of a network error.
"""

from __future__ import annotations

from pathlib import Path

HF_BERT_REPO = "HF_WEIGHTS_LINK_PLACEHOLDER_BERT"  # CodeBERT detector (ONNX folder)
HF_QWEN_REPO = "jfrancoboeta/Llama-distilled-Qwen2.5-Coder-1.5B-DPO-current-api"  # merged DPO model
# LoRA-only alternative (goes on Qwen/Qwen2.5-Coder-1.5B-Instruct): same name + "-lora"


def is_placeholder(repo: str) -> bool:
    return repo.startswith("HF_WEIGHTS_LINK_PLACEHOLDER")


def resolve_weights(local_dir: Path | str, repo: str, marker: str, hint: str = "") -> Path:
    """Return a directory holding the weights: `local_dir` if `marker` exists in it, else a
    HuggingFace snapshot of `repo`. Raises if neither is available yet."""
    local_dir = Path(local_dir)
    if (local_dir / marker).exists():
        return local_dir
    if is_placeholder(repo):
        raise FileNotFoundError(
            f"no weights in {local_dir} and {repo} has not been replaced with a real "
            f"HuggingFace repo id yet (see src/outdated_checker/weights.py). {hint}".rstrip()
        )
    from huggingface_hub import snapshot_download  # imported lazily: only needed after the swap

    return Path(snapshot_download(repo_id=repo, local_dir=local_dir))
