# Running the data pipeline on Explorer / GCP

Written before the full run. The team has since run every step (see the README for results and `scripts/harvest/` for the scripts Juan used on the full run); a few "never run" remarks below are out of date.

Do **not** run these on a laptop: the AceCode download is ~1 GB, and generation needs a GPU. Only tests and
the Docker verifier are meant for local use. Everything below is the intended order; items marked TODO do not exist yet.

**Environment (any Linux node):** `git clone`, then `uv sync`. Put large files on scratch (not home), e.g.
`export HF_HOME=/scratch/$USER/hf` and keep `data/` on scratch or symlink it there (`data/raw|interim|processed` are git-ignored).
Never run model-generated code outside a sandbox (see verifier below).

**1. Questions and prompts (CPU, no GPU needed):**
```
uv run outdated-checker download acecode          # ~1 GB into data/raw/acecode/ (only 4 columns are ever read)
uv run outdated-checker prepare-questions --n 8000 --seed 0    # -> data/interim/questions.jsonl
uv run outdated-checker make-prompts                           # -> data/interim/prompts.jsonl (plain + nudged per question)
```
`prepare-questions` keeps questions with >=3 asserts and a detectable entry-point function name. Nudge sentences live in
`configs/nudges.yaml` (edit them to change which API areas get steered toward).

**2. Generation (GPU) - written, NEVER RUN:** `outdated-checker generate` runs Llama-3.1-8B-Instruct via vLLM over
`prompts.jsonl` (temperature 0.8, 2 samples per prompt by default). Output is JSONL keyed by (prompt_id, sample_idx); it appends
batch by batch and resumes after a killed job (a torn last line is ignored). Needs the `gen` extra, the Llama 3.1 license accepted
on Hugging Face, and `HF_TOKEN` on the node.
```
export HF_TOKEN=...                                   # token with Llama 3.1 access
LIMIT=50 sbatch -p <partition> scripts/explorer_generate.sbatch   # smoke test first; `sinfo` for partition names
# or directly on a GPU node: uv run --extra gen outdated-checker generate --limit 50
```
Result goes to `data/raw/generations/llama31_8b.jsonl`. The vLLM calls are untested; expect small API fixes on first run.

**Shortcut for steps 3-4 (recommended):** `scripts/make_pairs.sh [generations.jsonl]` runs both steps locally. It checks that
uv and Docker are installed and running, that the generations file and `data/interim/{questions,prompts}.jsonl` exist (the prompts
must be the same files the generator used), builds the `verifier:new` image if missing, then runs `build-dataset` and `build-pairs`.
Every failure prints what to do next. It warns on 0 pairs (exit code 2) or fewer than 500 pairs. `WORKERS` and `VERIFIER_IMAGE`
env vars override the defaults. Re-running is safe. It was tested end to end on a 4-sample toy file, not on real Llama output.

**3. Verification and labels (laptop, Docker):** Explorer has no Docker, so copy the generations JSONL to a machine with Docker.
```
docker build -f docker/Dockerfile.verifier -t verifier:new .
uv run outdated-checker build-dataset    # extract first python block, dedupe, run with the question's asserts, label
                                         # -> data/processed/labeled.jsonl; prints label counts by (variant, label)
```
- Check the printed counts first: if OUTDATED is rare, pair yield will be low (more samples, stronger nudges, or a different generator).
- Explorer without Docker would need Apptainer: `docker/apptainer.def` is **stale** (Python 3.11 + 3 libraries; update to match
  `Dockerfile.verifier`), and `ApptainerSandbox` in `verifier/runner.py` has never been run.
- Docker sandbox throughput: ~5 runs/s on 8 cores.

**4. Preference pairs:**
```
uv run outdated-checker build-pairs      # -> data/processed/pairs_{train,val,test}.jsonl
```
For each question, `chosen` = a CURRENT answer and `rejected` = an OUTDATED answer (BROKEN samples never pair; questions with only
one label are dropped; up to 2 pairs per question). The prompt is the question's *plain* prompt when available. Format is TRL's
conversational DPO format (`prompt`, `chosen`, `rejected` as message lists, plus ids and the rejected warnings for audits).
The split is by question, so no question appears in two parts.

**5. LoRA + DPO training (GPU) - written, NEVER RUN:** `src/outdated_checker/train/dpo.py` (TRL `DPOTrainer` + PEFT LoRA r=16 on all
linear layers, bf16, beta 0.1, lr 5e-6, base model `Qwen/Qwen2.5-Coder-1.5B-Instruct`; with LoRA the frozen base is the reference
model). Needs the `train` extra.
```
EXTRA_ARGS="--max-steps 20" sbatch -p <partition> scripts/explorer_dpo.sbatch     # smoke test first
```
Adapter is saved to `outputs/dpo-lora`. The `gen` and `train` extras in `pyproject.toml` are unpinned; pin them after the first working run.

**Why self-generated pairs:** no public dataset has (prompt, current-API answer, deprecated-API answer). Closest are VersiCode
(supervised), GitChameleon 2.0 (eval; only 55 problems in our libs), EDAPIBench/Wang (mappings, prefix-only) and ReCode (RL,
not DPO). We use GitChameleon/VersiCode only as held-out evals.

**Status (2026-12-06):** unit tests for pairing, splitting, extraction and resume pass (`uv run pytest`). Not yet exercised:
the vLLM generator, the DPO trainer, both Slurm scripts, and the dependency installs on Explorer. Pair yield is unknown. `scripts/make_pairs.sh` has only seen a 4-sample toy input.

**Order of the remaining work:** generation smoke test on Explorer -> `build-dataset` on a sample and check label counts -> fix yield if
low -> full generation -> hand audit of ~50 labels -> DPO smoke test -> full DPO -> eval (OUTDATED rate on held-out prompts before/after,
pass@1 on the asserts for regressions, GitChameleon subset) -> baseline numbers -> CodeBERT. Optional later: Apptainer port of the verifier.
