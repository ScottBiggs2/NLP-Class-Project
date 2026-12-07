"""Sample answers from a generator model with vLLM. Resumable, GPU only (run on Explorer)."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path

from ..schemas import Generation, PromptRecord

Key = tuple[str, int]


def done_keys(path: Path) -> set[Key]:
    """(prompt_id, sample_idx) pairs already in `path`. A torn last line (killed job) is ignored."""
    if not path.exists():
        return set()
    keys: set[Key] = set()
    for line in path.read_text().splitlines():
        try:
            g = Generation.model_validate_json(line)
        except ValueError:
            continue
        keys.add((g.prompt_id, g.sample_idx))
    return keys


def pending(
    prompts: Iterable[PromptRecord], samples: int, done: set[Key]
) -> list[tuple[PromptRecord, int]]:
    return [(p, i) for p in prompts for i in range(samples) if (p.prompt_id, i) not in done]


def _request_seed(seed: int, prompt_id: str, idx: int) -> int:
    # hashlib, not hash(): str hashing is randomized per process and would break resume stability
    return int(hashlib.sha1(f"{seed}:{prompt_id}:{idx}".encode()).hexdigest()[:8], 16) % (2**31)


def generate(
    prompts: list[PromptRecord],
    out: Path,
    model: str = "meta-llama/Llama-3.1-8B-Instruct",
    samples: int = 2,
    temperature: float = 0.8,
    top_p: float = 0.95,
    max_tokens: int = 1024,
    batch_size: int = 2048,
    seed: int = 0,
    dtype: str = "bfloat16",
    max_model_len: int | None = None,
    gpu_memory_utilization: float = 0.9,
) -> int:
    """Append generations to `out` in batches, so a killed job loses at most one batch.

    For a quantized model (e.g. AWQ) pass dtype="auto". On a small GPU set max_model_len
    (e.g. 4096): vLLM otherwise reserves KV cache for Llama 3.1's full 128k context."""
    from vllm import LLM, SamplingParams  # heavy and GPU-only: imported lazily

    todo = pending(prompts, samples, done_keys(out))
    if not todo:
        return 0
    llm = LLM(
        model=model,
        dtype=dtype,
        seed=seed,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out.open("a") as f:
        for start in range(0, len(todo), batch_size):
            batch = todo[start : start + batch_size]
            # One request per (prompt, sample_idx) with a distinct seed, so resuming is stable.
            params = [
                SamplingParams(
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                    seed=_request_seed(seed, p.prompt_id, i),
                )
                for p, i in batch
            ]
            outs = llm.chat([p.messages for p, _ in batch], params)
            for (p, i), o in zip(batch, outs, strict=True):
                g = Generation(
                    prompt_id=p.prompt_id, sample_idx=i, text=o.outputs[0].text, model=model
                )
                f.write(g.model_dump_json() + "\n")
                written += 1
            f.flush()
    return written
