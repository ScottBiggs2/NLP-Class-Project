# DPO training and evaluation (Qwen2.5-Coder-1.5B + LoRA)

Run locally on an RTX 5090 Laptop (24 GB) in WSL. Training uses `outdated_checker.train.dpo` unchanged.

## Data
`scripts/harvest/` built 779 pairs (625 train / 90 val / 64 test, split by question) from
39k Llama-3.1-8B (AWQ) answers: verifier-labeled, made-up APIs filtered out, utcnow capped at 25%.

## Training
    uv run --extra train python -m outdated_checker.train.dpo \
      --train data/processed/full/pairs_train.jsonl --val data/processed/full/pairs_val.jsonl \
      --out outputs/dpo-lora-qwen1.5b --lr 5e-5 --epochs 2
lr 5e-5 (default 5e-6 barely moves in ~80 LoRA steps). 865 s. Val reward accuracy 0.54 -> 0.969,
val loss 0.69 -> 0.12 (still falling at epoch 2).

## Results
**Held-out generation** (`heldout_generate.sh`): 56 test-split questions, plain + 11 nudges,
2 samples, same seeds for both models; labeled with build-dataset + filter_made_up.py
(1,288 and 1,213 labeled answers after dropping duplicates and replies without code).

| | base | DPO |
|---|---|---|
| OUTDATED (real removed APIs) | 93 (7.2%) | **0** |
| CURRENT (passes tests, no warnings) | 476 (37.0%) | **635 (52.3%)** |
| BROKEN | 719 | 578 |
| plain prompts CURRENT | 62 | 63 |

Largest drops: time.clock 53 -> 0, datetime.utcnow 23 -> 0, DataFrame.append 11 -> 0.
Caveat: unseen questions, but the same API families and nudges as training.

**Fixer eval** (`hf_replies.py` + `score_fixer_replies.py`, 35 valid cases, greedy):
80% clean for both (easy 92.9%, hard 28.6%); 44/46 replies identical. Through Ollama: stock
qwen2.5-coder:1.5b (q4) 74.3%, this model as GGUF q8_0 80.0%, stock qwen2.5-coder:3b 88.6%. The fixer prompt already
names the replacement API, so preference training has little to change there.

## Published models
- Merged (transformers): https://huggingface.co/jfrancoboeta/Llama-distilled-Qwen2.5-Coder-1.5B-DPO-current-api
- LoRA adapter: https://huggingface.co/jfrancoboeta/Llama-distilled-Qwen2.5-Coder-1.5B-DPO-current-api-lora
- GGUF q8_0 (Ollama): https://huggingface.co/jfrancoboeta/Llama-distilled-Qwen2.5-Coder-1.5B-DPO-current-api-GGUF

      ollama run hf.co/jfrancoboeta/Llama-distilled-Qwen2.5-Coder-1.5B-DPO-current-api-GGUF

## Export
`merge_lora.py` writes merged HF safetensors. Ollama cannot import Qwen2 safetensors directly, so
convert with llama.cpp: `convert_hf_to_gguf.py <merged_dir> --outtype q8_0`. The converter's
transformers 4.x cannot read a tokenizer_config.json saved by transformers 5; use the original
Qwen/Qwen2.5-Coder-1.5B-Instruct tokenizer files (training does not change the tokenizer).
