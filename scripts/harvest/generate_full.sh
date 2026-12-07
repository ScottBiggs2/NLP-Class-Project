#!/usr/bin/env bash
# Full harvest: plain prompts x2 samples, nudged prompts x1 sample, one resumable output file.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "$HOME/NLP-Class-Project"
uv run python "scripts/harvest/make_full_prompts.py"
OUT=data/raw/generations/full.jsonl
ARGS=(--out "$OUT" --model hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4
      --dtype auto --max-model-len 4096 --gpu-memory-utilization 0.85)
start=$(date +%s)
uv run outdated-checker generate --prompts data/interim/prompts_full_plain.jsonl --samples 2 "${ARGS[@]}"
uv run outdated-checker generate --prompts data/interim/prompts_full_nudged.jsonl --samples 1 "${ARGS[@]}"
echo "generation elapsed: $(( $(date +%s) - start ))s"
wc -l "$OUT"
