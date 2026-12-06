"""LoRA + DPO on (current, outdated) pairs. Needs the `train` extra and a GPU.

    uv run --extra train python -m outdated_checker.train.dpo \
        --train data/processed/pairs_train.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_pairs(path: Path) -> list[dict]:
    """Keep only the three columns TRL reads (conversational prompt/chosen/rejected)."""
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            rows.append({k: d[k] for k in ("prompt", "chosen", "rejected")})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--val", type=Path)
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--out", type=Path, default=Path("outputs/dpo-lora"))
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=-1, help="smoke test: stop early")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16)
    peft_cfg = LoraConfig(
        r=a.lora_r,
        lora_alpha=2 * a.lora_r,
        lora_dropout=0.05,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    cfg = DPOConfig(
        output_dir=str(a.out),
        beta=a.beta,
        learning_rate=a.lr,  # LoRA DPO tolerates larger LR than full FT; tune 5e-6..5e-5
        num_train_epochs=a.epochs,
        max_steps=a.max_steps,
        per_device_train_batch_size=a.batch_size,
        gradient_accumulation_steps=a.grad_accum,
        max_length=a.max_length,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=5,
        eval_strategy="steps" if a.val else "no",
        eval_steps=50,
        save_strategy="epoch",
        seed=a.seed,
        report_to="none",
    )
    trainer = DPOTrainer(
        model=model,  # with peft_config, the frozen base doubles as the reference model
        args=cfg,
        train_dataset=Dataset.from_list(load_pairs(a.train)),
        eval_dataset=Dataset.from_list(load_pairs(a.val)) if a.val else None,
        processing_class=tok,
        peft_config=peft_cfg,
    )
    trainer.train()
    trainer.save_model(str(a.out))


if __name__ == "__main__":
    main()
