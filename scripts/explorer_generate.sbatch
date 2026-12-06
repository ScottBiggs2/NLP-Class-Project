#!/bin/bash
# Generate answers with vLLM on Explorer.
#   sbatch -p <partition> scripts/explorer_generate.sbatch   (partition names: see `sinfo`)
#SBATCH --job-name=gen-llama
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
mkdir -p logs
export HF_HOME=/scratch/$USER/hf          # model cache must not live in $HOME
: "${HF_TOKEN:?export HF_TOKEN (Llama 3.1 license accepted) before sbatch}"
uv run --extra gen outdated-checker generate --samples 2 ${LIMIT:+--limit $LIMIT}
