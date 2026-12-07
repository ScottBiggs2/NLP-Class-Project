Class Project for CS 6120

Our proposal: 

```
CS 6120 Project Proposal: Outdated AI Code Checker
Team
Muhammad Bilal (bilal.muh@northeastern.edu) · Juan Franco Boeta (francoboeta.j@northeastern.edu) · Zikai Huang (huang.zika@northeastern.edu) · Scott Biggs (biggs.s@northeastern.edu)
Objective
AI coding assistants often write Python that calls deprecated library functions. We will build a VS Code extension that flags outdated calls in AI-written code and suggests the current replacement, using small models that run locally.
Motivation and novelty
LLMs learn from old code, so they keep suggesting APIs that libraries have since deprecated or removed. That code breaks or warns when a project upgrades its dependencies. Prior work measures how often LLMs do this or edits model weights to fix it. We combine three things we have not seen together: labels from actually running the code against the newest library version, a small model trained to prefer current APIs, and a live checker inside the editor.
Data
Scope: pandas, NumPy, scikit-learn and PyTorch, comparing an older pinned version against the newest release.

Source
Size
Use
Wang et al., ICSE 2025
28,125 prompts, 145 API mappings, 8 libraries
Prompts and known old to new mappings
EDAPIBench
3,000+ instances, 70+ deprecated APIs
Extra training and test cases
API evolution benchmark
270 API updates (45 deprecated)
Held-out test set
Harvested outputs from older open code models (e.g. CodeLlama)
Target ~10,000 code answers
Outdated "rejected" examples
Official library changelogs
4 libraries
Retrieval source and rule table

Every code sample is labeled by a verifier: we run it in a Docker (or Apptainer if on Explorer) sandbox with the newest library installed and record any error or DeprecationWarning.
NLP tasks and approach
Tasks: classification (is this call outdated?), retrieval (find the matching changelog entry) and generation (write the modern replacement).
Preprocessing: extract code blocks from model answers, parse them with Python's ast, resolve import aliases (pd, np), and drop near-duplicates.
Baseline: rule-based checker that matches parsed calls against a table built from changelogs. The ML parts must beat it.
Detector: fine-tune CodeBERT (~125M parameters) to classify code spans as outdated or current.
Fixer: retrieve the relevant changelog text, then a small code LLM (~1.5B, e.g. Qwen2.5-Coder) writes the fix. We train it with LoRA, first supervised fine-tuning, then DPO on (current, outdated) answer pairs.
Stretch goal: RL with verifiable rewards (RLVR), using the verifier's pass/fail as the reward.
Class imbalance: most generated code is likely current, so outdated examples are the minority. We will use class weights, oversample outdated examples, and report macro-F1 instead of accuracy.
Evaluation
Detector: precision, recall and macro-F1 against the rule-based baseline.
Fixer: share of fixes that run clean on the newest library version and share that still pass the original task's tests.
Before vs. after training: outdated-API rate of the base model vs. our LoRA-trained model on the same prompts.
Leakage check: test on deprecations newer than the base model's training data, so the model cannot have memorized them.
Serving time
Training runs once on a cloud GPU (one A100 on Explorer or GCP, using LoRA). Serving runs entirely on the developer's laptop, so no code leaves the machine.
Component
Runs on
Target latency
Rule checker + CodeBERT detector
Laptop CPU
Under 50 ms per file, on every save
Fixer LLM (4-bit, ~1 GB, via Ollama)
Laptop CPU or GPU
A few seconds, only when a flagged line is clicked

The fast detector runs constantly; the slower fixer runs only on demand.


```
---

## Model weights (placeholders until published)

The trained models are hosted on HuggingFace. The repo ids are two placeholder strings in
`src/outdated_checker/weights.py`; once the weights are published, replace them (grep
`HF_WEIGHTS_LINK_PLACEHOLDER`):

- `HF_WEIGHTS_LINK_PLACEHOLDER_BERT`: CodeBERT detector (ONNX folder). Used by `OnnxCodeBertDetector` and `CodeBertDetector`, which use a local `outputs/codebert-onnx` / `outputs/codebert` folder first and download from the Hub only if it is missing.
- Qwen fixer: the placeholder is replaced. `HF_QWEN_REPO` is [jfrancoboeta/Llama-distilled-Qwen2.5-Coder-1.5B-DPO-current-api](https://huggingface.co/jfrancoboeta/Llama-distilled-Qwen2.5-Coder-1.5B-DPO-current-api) (merged DPO model; a `-lora` adapter repo also exists). Use it with `--model hf` (or `hf:<any repo>`) in `python -m outdated_checker.fixer` / `.fixer.evaluate`, or as the `model` in the bridge request; needs `uv sync --extra ml`. This is now the default fixer model; stock Ollama `qwen2.5-coder:3b` remains available with `--model qwen2.5-coder:3b` (Ollama cannot load the HF weights without a GGUF conversion).

---

## Repo layout / quickstart

Status: the data pipeline and a DPO training script now exist but have not been run on a GPU (see the Explorer section below). The rule baseline, parsing, extraction,
metrics and verifier harness work; dataset loaders, changelog scraping and fixer eval are stubs
(`NotImplementedError`). The Docker backend is verified (pandas/numpy/scikit-learn, aarch64);
Apptainer and PyTorch images are untested. Note old versions already emit DeprecationWarnings, so
`verifier:old` labels the fixture `outdated` too; the label is not "warning-free on old".

**macOS note (iCloud Desktop):** if the repo lives under `~/Desktop`/`~/Documents`, macOS marks
files in `.venv` as hidden, and Python 3.12.4+ then ignores the editable-install `.pth`
(`ModuleNotFoundError: outdated_checker`). One-time fix: keep the real venv outside iCloud and
symlink it, so plain `uv run ...` keeps working:

```
rm -rf .venv && mkdir -p ~/.venvs && ln -s ~/.venvs/outdated-checker .venv && uv sync
```

(Tests also set `pythonpath = ["src"]`, so `pytest` works either way.)

Verifier images (versions from `configs/libraries.yaml`):

```
docker build -f docker/Dockerfile.verifier --build-arg PACKAGES="pandas numpy scikit-learn" -t verifier:new .
docker build -f docker/Dockerfile.verifier --build-arg PACKAGES="pandas==1.5.3 numpy==1.23.5 scikit-learn==1.1.3" -t verifier:old .
```

```
uv sync
uv run pytest
uv run ruff check .
uv run outdated-checker check tests/fixtures/sample_old.py   # rule baseline
uv run outdated-checker extract tests/fixtures/sample_answer.md
uv run outdated-checker verify tests/fixtures/runnable_old.py --image verifier:new
```

| Path | Purpose |
|---|---|
| `configs/libraries.yaml` | Per-library old/new versions and import aliases (versions are placeholders) |
| `configs/rules_seed.json` | Small seed old-to-new rule table for the baseline |
| `data/sources.md` | The five data sources and their status; `data/{raw,interim,processed}` are git-ignored |
| `docker/` | Verifier sandbox images (Docker, Apptainer for Explorer) |
| `src/outdated_checker/data/` | Source adapters (stubs), code-block extraction, dedupe, splits (incl. leakage split) |
| `src/outdated_checker/parsing/` | `ast` import-alias resolution and API reference extraction |
| `src/outdated_checker/baseline/` | Rule-based detector (the baseline ML must beat) |
| `src/outdated_checker/verifier/` | Sandbox runners, harness (captures errors and DeprecationWarnings), labeling |
| `src/outdated_checker/eval/` | Macro-F1 metrics, detector eval, fixer eval (stub) |
| `src/outdated_checker/interfaces.py` | `Detector` / `Retriever` / `Fixer` protocols for the models to plug into |

Known baseline limitation: methods on variables are only resolved when assigned directly from
`pd.DataFrame(...)` / `pd.read_*(...)`, so `df.append` is caught but `self.df.append` is not.

---

## Dataset research notes (2026-12-03, from web research; not yet downloaded)

Verification level: paper text read by fetch agents (parts via summaries) plus repo READMEs. No data
files have been opened yet, so schemas are unknown.

| Source | Where | License | Status |
|---|---|---|---|
| Wang et al., ICSE'25 ([arXiv 2406.09834](https://arxiv.org/abs/2406.09834)): 145 mappings, 28,125 prompts | Only link is an anonymized replication package, `anonymous.4open.science/r/Replication-Deprecated-API-Usage-in-LLM-based-Code-Completion`, which returns **403**. No GitHub/Zenodo found. | none stated | **Blocked.** Email the authors; check ICSE artifact track. A GitHub repo `dinhngoctuyen4125/github_data_crawled` showed up in search but is for a different paper (ASE #1438); do not use. |
| EDAPIBench ([arXiv 2511.21022](https://arxiv.org/abs/2511.21022)) | [GuanchengLin/EDAPIBench](https://github.com/GuanchengLin/EDAPIBench), `data/EditDeprecatedAPI/<model>/all.json` for `codegemma-2b`, `deepseek-1.3b`, `qwencoder-3b` | Apache-2.0 | **Available.** README gives no schema; open the JSON first. Collection code is on [Figshare](https://figshare.com/s/f18cf1ee0f8558b84d97). |
| 270-update benchmark ([arXiv 2604.09515](https://arxiv.org/abs/2604.09515), Ashik et al.) | [AhmedNusayer/knowledge-conflict-codegen](https://github.com/AhmedNusayer/knowledge-conflict-codegen), `Dataset/` JSON | none visible | **Available, license unclear.** Records: library, version, updated API, description, params, code example. No confirmed executable tests. |

Findings that affect the proposal:
- **EDAPIBench "3,000+" is a sum, not a per-model size.** Per model it has 1,401 / 905 / 1,072 instances
  (75 / 71 / 76 APIs); 3,378 total (our arithmetic). Instances are filtered per model to ones where
  that model emitted the deprecated API, so they overlap heavily. Its mappings come from Wang's 145.
- **Scope is wider than ours.** Wang's 8 libs: NumPy, Pandas, scikit-learn, SciPy, seaborn,
  TensorFlow, PyTorch, Transformers (versions 2019+). We only use 4; filter by library.
- **Only 22 of the 270-benchmark's 45 deprecations are in our 4 libs** (NumPy 17, Pandas 3,
  scikit-learn 1, PyTorch 1). Small, but its versions are recent (NumPy 2.0-2.2, pandas 2.2), so it fits
  the leakage test. The paper is inconsistent about whether library 8 is TensorFlow or Matplotlib.
- **Risk for the verifier plan (our analysis):** Wang prompts are code *prefixes* from real repos for
  line-level completion. A completion is not a runnable program, so "run it in the sandbox" will not
  work on them directly. Options: only use mappings, harvest self-contained scripts from fresh prompts,
  or use benchmarks that ship tests (below).

Additional candidates (found in search, not yet checked in detail):
- **GitChameleon 2.0** ([arXiv 2507.12367](https://arxiv.org/abs/2507.12367)): 328 version-conditioned Python
  problems **with executable unit tests**; [mrcabbage972/GitChameleonBenchmark](https://github.com/mrcabbage972/GitChameleonBenchmark); license unchecked. Best fit for the "fix still passes tests" metric.
- **VersiCode** ([arXiv 2406.07411](https://arxiv.org/abs/2406.07411)): 300 libs, 2,000+ versions; [HF AstoneNg/VersiCode](https://huggingface.co/datasets/AstoneNg/VersiCode), MIT per dataset card (a Gitee mirror says Apache-2.0).
- LibEvolutionEval ([2412.04478](https://arxiv.org/abs/2412.04478)), CodeUpdateArena (synthetic updates), LibEvoBench: unchecked.

Still to research: official changelog sources and machine-readable deprecation lists (pandas/NumPy/
scikit-learn/PyTorch); which older open code model to harvest from; Wang's mappings via the authors.

### GitChameleon 2.0 (decision: primary labeled source)

Read from repo/HF pages; data files not yet downloaded. Repo [Apache-2.0](https://github.com/mrcabbage972/GitChameleonBenchmark),
dataset [MIT](https://huggingface.co/datasets/cabbage972/GitChameleon-2.0).
- 328 problems, **26 libraries**, release dates 2014-2024 (mostly 2021-2023). `dataset/dataset.jsonl` fields: `example_id, library, version,
  python_version (3.7/3.9/3.10), problem, starting_code, solution, test, api_calls, type_of_change, additional_dependencies, release_date, docs`.
  Reference answers in `ground_truth_solutions.jsonl`; `visible_tests/` and `hidden_tests/` directories.
- **Counted (2026-12-05, downloaded to git-ignored `data/raw/gitchameleon/`):** 55 of 328 problems are in our 4 libs: torch 18, numpy 15,
  scikit-learn 12, pandas 10. Of those, `type_of_change` = deprecation 12 (12 of the dataset's 13 deprecations), argument change 13, output
  behaviour 11 (+ a few others). Pinned versions: numpy 1.21/1.25, pandas 1.4-1.5 and 2, sklearn 1.1-1.3, torch 1.9-2 (torch 1.9/1.10 need Python 3.7).
  55 is far too small to train on; use it as a held-out test set and verifier exemplar. Training data has to come from elsewhere (EDAPIBench mappings, harvested generations).
- `type_of_change` has ~21 values; "deprecation" is rare (seen once). Most rows are argument/name/behavior changes or new features.
- Their eval runs per-problem venvs in a Docker image (ubuntu:20.04, pyenv 3.7/3.9/3.10; prebuilt `mrcabbage972/gitchameleon:latest`). Our single `verifier:old`/`verifier:new` image design
  does not fit: problems are pinned to different old versions on Python 3.7-3.10.

---

## Self-generated dataset plan (2026-12-05)

Pivot: instead of third-party benchmarks, generate data: AceCode-87K questions -> Llama 3.1 8B (vLLM on Explorer)
-> run each answer + its test asserts in the sandbox on the newest Python/libs -> label. Positives come from
library-nudged prompts. Libraries no longer matter; any deprecated/removed API (stdlib included) counts.

Done so far (verifier): `verifier:new` is Python 3.13 + pandas/numpy/scipy/sklearn/matplotlib/requests/torch.
Only warnings located in the sample file count (library-internal ones are kept separately in `other_warnings`).
Error-based labels are deliberately narrow: `AttributeError` on a *module* or non-builtin type, `cannot import name`,
removed stdlib modules, unexpected keyword to a non-sample function. Bugs on builtins/sample-defined classes, missing
third-party modules and failing asserts are `BROKEN` and get dropped. Docker sandbox: no network, read-only root,
caps dropped, container killed on timeout. Throughput measured at ~5 runs/s (8 workers, 8 cores), so ~20k samples is ~1 hour.
These labels are a proxy; the planned 50-sample hand audit measures their noise.

---

## Running the data pipeline on Explorer / GCP (for collaborators)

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
