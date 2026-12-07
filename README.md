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

## Model weights (downloaded automatically from HuggingFace)

Both trained models are public on HuggingFace. The repo ids live in `src/outdated_checker/weights.py`. Each loader uses a local
folder if one exists and otherwise downloads just the files it needs on first use (no login), so a fresh clone needs no manual setup:

| Model | Repo | Used by | Local folder checked first |
|---|---|---|---|
| CodeBERT detector (fp32 ONNX + torch weights, threshold in `detector.json`) | [ScottBiggs2/codebert-outdated-api-detector](https://huggingface.co/ScottBiggs2/codebert-outdated-api-detector) | `OnnxCodeBertDetector` (`model.onnx`, ~500 MB), `CodeBertDetector` (`model.safetensors`) | `outputs/codebert-onnx`, `outputs/codebert` |
| DPO-tuned Qwen2.5-Coder-1.5B fixer (merged) | [jfrancoboeta/Llama-distilled-Qwen2.5-Coder-1.5B-DPO-current-api](https://huggingface.co/jfrancoboeta/Llama-distilled-Qwen2.5-Coder-1.5B-DPO-current-api) (a `-lora` adapter repo also exists) | the fixer (`--model hf`, the default; or `hf:<any repo>`), needs `uv sync --extra ml` | HF cache |

The CodeBERT model was trained by Muhammed (macro-F1 0.999 on the by-function test split). Stock Ollama `qwen2.5-coder:3b` remains
available with `--model qwen2.5-coder:3b` (Ollama cannot load the HF weights without a GGUF conversion). If an id in `weights.py` is ever set to a
`HF_WEIGHTS_LINK_PLACEHOLDER...` string, loading fails with a clear message instead of a network error. Tests never touch the network.

---

## Project status and results (2026-12-07)

Write-up draft: `docs/report.tex`, a local file for pasting into Overleaf (`*.tex` is git-ignored, so it is not in the repo). Items marked TODO in it have no number yet.

| Piece | Owner | State |
|---|---|---|
| Rule baseline, parsing, verifier sandbox, data pipeline | Scott | Done, tested (`uv run pytest`) |
| CodeBERT detector (`src/outdated_checker/detector/`), ONNX runtime | Muhammed, Juan | Done; weights on HuggingFace and downloaded automatically. Held-out macro-F1 0.999 (by function) / 0.996 (by API) on an easy split; not yet compared with the baseline, and noisy on realistic code (see below) |
| DPO data + training + held-out eval (`scripts/harvest/`, `scripts/dpo_eval/`) | Juan | Done; model public on HuggingFace (scripts are in the still-open PR #2) |
| Qwen fixer (`src/outdated_checker/fixer/`) | Juan | Done; default model is our DPO 1.5B |
| VS Code extension (`vscode-extension/`) | Zikai | Done; defaults to the ONNX CodeBERT detector (auto-download), rule baseline selectable |

**Data and DPO.** AceCode-87K questions -> Llama-3.1-8B (4-bit AWQ, vLLM; 3,000 questions, plain prompt x2 + 11 nudges that produced
outdated code) -> 39k answers run in the sandbox with the question's asserts -> labeled CURRENT / OUTDATED / BROKEN -> made-up APIs
relabeled BROKEN (`filter_made_up.py`) -> **779 preference pairs** (625 train / 90 val / 64 test, split by question; `datetime.utcnow`
capped at 25% per split). Qwen2.5-Coder-1.5B-Instruct + LoRA (r=16) + DPO (beta 0.1, lr 5e-5, 2 epochs, 865 s on one RTX 5090 laptop GPU).
Val reward accuracy 0.54 -> 0.97, val loss 0.69 -> 0.12.

| Held-out generation (56 unseen questions, plain + 11 nudges, 2 samples) | base | DPO |
|---|---|---|
| OUTDATED (real removed APIs) | 93 (7.2%) | **0** |
| CURRENT (passes tests, no warnings) | 476 | 635 |
| BROKEN | 775 | 709 |

Caveat: the test questions use the same API families and nudges as training, so this is not evidence of generalization to new deprecations.

**Fixer eval** (35 valid cases of Juan's 46 hand-written cases; each fix is run in the sandbox; "clean" = removed API gone and the test passes):

| Fixer | clean | easy (28) | hard (7) | s / fix |
|---|---|---|---|---|
| Qwen2.5-Coder-3B, Ollama 4-bit (Juan, RTX 5090) | 88.6% | 96.4% | 57.1% | 2.6 |
| Qwen2.5-Coder-1.5B base (Mac, MPS fp32) | 80.0% | 92.9% | 28.6% | 9.3 |
| 1.5B + DPO (Mac, MPS fp32) | 80.0% | 92.9% | 28.6% | 8.7 |

The 1.5B base and DPO models fail the same 7 cases and give near-identical output: the fixer prompt already names the replacement API,
so preference training adds little here. The DPO gain is for writing code from scratch. Timings differ by hardware.

**ONNX detector speed** (Juan): per file 59 -> 33 ms (1.8x), startup 7.8 -> 1.2 s (6.5x), 0 decisions changed in fp32. int8 is ~4x faster
but changed 4 of 29 decisions on the trained model, so fp32 is the default. The 29 inputs are the hand-written hard cases plus the fixture.

**Merge status (2026-12-07).** `main` has the integrated work (PRs #1, #3, #4: collaborator branches, DPO fixer as default, CodeBERT auto-download). Still open:
- PR #2 (Juan): DPO training and eval scripts (`scripts/dpo_eval/`) are not on `main` yet.
- Muhammed's newer commit `9d88f30` on `codebert-detector` is not merged. Per its message, the candidate finder now also considers unimported bare names (e.g. `GMM()`; builtins and assignments are skipped) and the evaluation reuses runs for "rules + CodeBERT"; he reports no-imports macro-F1 going from 0.973 to 0.996. We have not rerun that, so it is not in the write-up.

**Detector quality caveat.** The very high held-out F1 is on an easy task (functions cut just before the old or the new API). In a quick
manual check of four snippets the ONNX detector (threshold 0.3) flagged `self.df.append(row)` (score 0.45) but also gave a false alarm on a
plain `items.append(3)` in a file that imports pandas (0.40), and missed `np.zeros(3, dtype=np.float)`. Four snippets are not an
evaluation; the rule baseline is the safer default for a demo.

**Not done / open:** merge PR #2 and Muhammed's `codebert-detector` commit; CodeBERT vs rule-baseline comparison on realistic code (his `evaluate.py` produces one); hand audit of ~50 verifier labels; GitChameleon
held-out eval; RLVR stretch goal; GGUF export of the DPO model for Ollama.

## Running the VS Code extension

You do not install it; you run it in an Extension Development Host window.

1. `uv sync --extra ml` in the repo root (the fixer needs torch/transformers). Python must be one that has the project installed. On
   macOS with the iCloud workaround above that is `~/.venvs/outdated-checker/bin/python`.
2. `code --extensionDevelopmentPath="$PWD/vscode-extension"` (or open `vscode-extension/` in VS Code and use Run -> Start Debugging / F5).
   A second window titled `[Extension Development Host]` opens. Use that window for everything below.
3. Settings (Cmd+,): `outdatedChecker.detectorFactory` = empty string (rule baseline). Leave it at its default to use the CodeBERT ONNX detector instead: its weights download automatically (~500 MB, first save only; needs `uv sync --extra onnx`), and
   `outdatedChecker.pythonPath` = the Python from step 1.
4. Open a **saved `.py` file** (an untitled or extension-less file is Plain Text and is silently ignored) and trust the workspace if
   asked (the extension does not support untrusted workspaces; check and fix return silently when untrusted).
   Try `df = df.append({"a": 2}, ignore_index=True)` after `import pandas as pd`; save. A squiggle appears; Cmd+. -> **Fix with Qwen** -> review the diff -> Apply.
5. First fix downloads the DPO model (~3 GB) and loads it in fp32 (~6 GB RAM on MPS/CPU); each fix is a fresh process, so it reloads the
   model. Errors go to View -> Output -> "Outdated Checker". To use Ollama instead, pass `"model": "qwen2.5-coder:3b"` (bridge) or
   `--model qwen2.5-coder:3b` (CLI).

---

## Repo layout / quickstart

Status (2026-12-07): the full pipeline has been run end to end by the team (see "Project status and results" above).
The rule baseline, parsing, extraction, metrics, verifier harness, data pipeline, DPO training, CodeBERT detector (weights on HuggingFace), Qwen fixer and VS Code extension all exist. Dataset loaders for third-party benchmarks and changelog scraping remain stubs
(`NotImplementedError`). The Docker backend is verified (pandas/numpy/scikit-learn, aarch64); Apptainer and PyTorch images are untested.
Note old versions already emit DeprecationWarnings, so `verifier:old` labels the fixture `outdated` too; the label is not "warning-free on old".
Parts of the Explorer section below were written before the runs and still say "never run"; the facts are in the results section.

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
