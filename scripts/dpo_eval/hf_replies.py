"""Stage 1 (GPU, WSL): fixer replies from a local HF model for every fixer case, greedy decoding.
    python scripts/dpo_eval/hf_replies.py <model_dir> data/interim/fixer_replies_<name>.json
Needs the qwen-fixer branch code (outdated_checker.fixer) on PYTHONPATH."""

import json
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from outdated_checker.fixer.cases import CASES
from outdated_checker.fixer.evaluate import case_inputs
from outdated_checker.fixer.prompt import build_messages

model_dir, out = sys.argv[1:3]
tok = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16).cuda().eval()
replies = {}
for c in CASES:
    msgs = build_messages(*case_inputs(c))
    enc = tok.apply_chat_template(
        msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to("cuda")
    ids = enc["input_ids"]
    t = time.perf_counter()
    with torch.no_grad():
        o = model.generate(**enc, max_new_tokens=1024, do_sample=False)
    replies[c.id] = {
        "reply": tok.decode(o[0, ids.shape[1] :], skip_special_tokens=True),
        "secs": time.perf_counter() - t,
    }
json.dump(replies, open(out, "w"), indent=1)
print(model_dir, len(replies), "replies")
