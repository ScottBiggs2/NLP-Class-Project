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

## Repo layout / quickstart

Status: scaffolding only. There is no training or model code. The rule baseline, parsing, extraction,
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
