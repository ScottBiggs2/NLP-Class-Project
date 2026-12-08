"""Merge the DPO LoRA into Qwen2.5-Coder-1.5B-Instruct and save HF safetensors (for Ollama import).
    python scripts/dpo_eval/merge_lora.py <adapter_dir> <out_merged> <out_base>
Also saves the untouched base the same way, so before/after go through identical conversion."""

import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
lora, out_merged, out_base = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained(BASE)
base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16)
base.save_pretrained(out_base)
tok.save_pretrained(out_base)
merged = PeftModel.from_pretrained(base, lora).merge_and_unload()
merged.save_pretrained(out_merged)
tok.save_pretrained(out_merged)
print("saved", out_merged, out_base)
