#!/usr/bin/env bash
# Held-out generation test: base vs DPO on the test-split questions (same prompts and seeds).
#   bash scripts/dpo_eval/heldout_generate.sh <base_model_dir> <dpo_merged_dir>
# Then label each with build-dataset + scripts/harvest/filter_made_up.py and compare (see README).
set -euo pipefail
python3 - <<'PY'
import json
qs = {json.loads(l)["question_id"] for l in open("data/processed/full/pairs_test.jsonl")}
rows = [l for l in open("data/interim/prompts_full.jsonl") if json.loads(l)["question_id"] in qs]
open("data/interim/prompts_heldout.jsonl", "w").writelines(rows)
print(len(qs), "test questions,", len(rows), "prompts")
PY
for pair in "base:$1" "dpo:$2"; do
  name=${pair%%:*}; dir=${pair#*:}
  uv run outdated-checker generate --prompts data/interim/prompts_heldout.jsonl --samples 2 \
    --out "data/raw/generations/heldout_$name.jsonl" --model "$dir" \
    --dtype bfloat16 --max-model-len 4096 --gpu-memory-utilization 0.6
done
