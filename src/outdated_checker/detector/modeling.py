"""Shared tokenizing and prediction, so training and the editor build the exact same model input."""

from __future__ import annotations

import torch
from transformers import AutoTokenizer, PreTrainedTokenizerBase

MODEL_NAME = "microsoft/codebert-base"
MAX_LENGTH = 256


def load_tokenizer(name: str = MODEL_NAME) -> PreTrainedTokenizerBase:
    tokenizer = AutoTokenizer.from_pretrained(name)
    # when a window is too long, drop its first lines and keep the marked line near the end
    tokenizer.truncation_side = "left"
    return tokenizer


def encode(tokenizer: PreTrainedTokenizerBase, apis: list[str], contexts: list[str]):
    """Tokenize (api, context) pairs; only the context is ever shortened."""
    return tokenizer(
        apis,
        contexts,
        truncation="only_second",
        max_length=MAX_LENGTH,
        padding=True,
        return_tensors="pt",
    )


@torch.no_grad()
def predict_proba(
    model,
    tokenizer: PreTrainedTokenizerBase,
    apis: list[str],
    contexts: list[str],
    batch_size: int = 64,
    device: str = "cpu",
) -> list[float]:
    """Probability that each (api, context) pair is outdated."""
    model.eval()
    probs: list[float] = []
    for start in range(0, len(apis), batch_size):
        end = start + batch_size
        batch = encode(tokenizer, apis[start:end], contexts[start:end]).to(device)
        logits = model(**batch).logits
        probs.extend(torch.softmax(logits.float(), dim=-1)[:, 1].tolist())
    return probs
