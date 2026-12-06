#!/usr/bin/env bash
# Turn raw generations into DPO preference pairs, locally, using Docker.
#
#   scripts/make_pairs.sh [path/to/generations.jsonl]
#
# Default input: data/raw/generations/llama31_8b.jsonl (copy it here from Explorer first).
# Runs: build-dataset (sandbox + labels) -> build-pairs -> writes data/processed/pairs_*.jsonl.
# Safe to re-run. Needs: Docker (running), uv, and data/interim/{questions,prompts}.jsonl.
set -euo pipefail
cd "$(dirname "$0")/.."

GEN="${1:-data/raw/generations/llama31_8b.jsonl}"
IMAGE="${VERIFIER_IMAGE:-verifier:new}"
WORKERS="${WORKERS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)}"

die() { echo "ERROR: $1" >&2; exit 1; }

command -v uv >/dev/null     || die "uv not found. Install it: https://docs.astral.sh/uv/getting-started/installation/"
command -v docker >/dev/null || die "docker not found. Install Docker Desktop (or Docker Engine) and start it."
docker info >/dev/null 2>&1  || die "Docker is installed but not running. Start Docker Desktop, then re-run."

[ -f "$GEN" ] || die "Generations file not found: $GEN
  Copy it from Explorer, e.g.:
  rsync -avP <user>@login.explorer.northeastern.edu:<repo path>/data/raw/generations/llama31_8b.jsonl data/raw/generations/"
[ -s "$GEN" ] || die "Generations file is empty: $GEN"

for f in data/interim/questions.jsonl data/interim/prompts.jsonl; do
  [ -f "$f" ] || die "Missing $f. Either copy data/interim/ from Explorer (use the same files the generator used), or build them (downloads ~1 GB):
  uv run outdated-checker download acecode
  uv run outdated-checker prepare-questions --n 8000 --seed 0
  uv run outdated-checker make-prompts"
done

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo ">> Docker image $IMAGE not found; building it (first time only, several minutes)..."
  docker build -f docker/Dockerfile.verifier -t "$IMAGE" .
fi

echo ">> Generations: $(wc -l < "$GEN" | tr -d ' ') lines from $GEN"
echo ">> Step 1/2: running every sample in the sandbox and labeling it ($WORKERS workers, ~5 runs/s on 8 cores)"
uv sync --quiet
uv run outdated-checker build-dataset --generations "$GEN" --backend docker --image "$IMAGE" --workers "$WORKERS"

echo ">> Step 2/2: pairing CURRENT vs OUTDATED answers per question"
uv run outdated-checker build-pairs

N=$(cat data/processed/pairs_train.jsonl data/processed/pairs_val.jsonl data/processed/pairs_test.jsonl | wc -l | tr -d ' ')
echo
if [ "$N" -eq 0 ]; then
  echo "WARNING: 0 pairs. Look at the label counts above: you need both 'current' and 'outdated' for the same question."
  echo "  Likely fixes: more samples per prompt, stronger nudges in configs/nudges.yaml, or a larger question set."
  exit 2
elif [ "$N" -lt 500 ]; then
  echo "WARNING: only $N pairs. That is enough for a smoke test but probably too few for a real DPO run."
fi
echo "Done: $N pairs in data/processed/pairs_{train,val,test}.jsonl"
echo "Next: copy data/processed/pairs_*.jsonl to Explorer, then: sbatch -p <partition> scripts/explorer_dpo.sbatch"
