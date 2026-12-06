#!/bin/bash
#   sbatch -p <partition> scripts/explorer_dpo.sbatch   (partition names: see `sinfo`)
#SBATCH --job-name=dpo-lora
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
mkdir -p logs
export HF_HOME=/scratch/$USER/hf
uv run --extra train python -m outdated_checker.train.dpo \
  --train data/processed/pairs_train.jsonl --val data/processed/pairs_val.jsonl ${EXTRA_ARGS:-}
