# Outdated AI Code Checker

CS 6120 final project (Muhammed Bilal, Juan Franco Boeta, Zikai Huang, Scott Biggs).

AI coding assistants keep writing Python that calls library functions the libraries have since removed (`df.append`, `np.float`,
`torch.svd`). This project flags those calls inside VS Code and rewrites them, using models small enough to run on a laptop.

```
file -> rule baseline + CodeBERT detector -> flagged calls -> Qwen2.5-Coder fixer -> diff in the editor
```

- **Rule baseline:** `ast` parsing plus a table of old-to-new APIs. Precise, but needs the call's full name.
- **CodeBERT detector:** reads the lines around each suspicious call. Handles missing imports, `self.df`, and code that does not parse.
- **Fixer:** Qwen2.5-Coder-1.5B, tuned with LoRA + DPO on pairs of current and outdated answers. Labels come from running code in a sandbox.

Proposal: [`docs/proposal.md`](docs/proposal.md). Other docs: [`docs/data-pipeline.md`](docs/data-pipeline.md), [`docs/dataset-research.md`](docs/dataset-research.md).
The paper draft (`docs/report.tex`) is a local file; `*.tex` is git-ignored.

## Results

| What | Result |
|---|---|
| DPO model vs base, writing code (56 unseen questions) | Outdated answers 93 (7.2%) to **0**; passing answers 476 to 635 |
| Fixer, 35 hand-written cases | 3B via Ollama 88.6% clean; 1.5B base 80.0%; 1.5B + DPO 80.0% (same 7 failures) |
| Extension demo file, 10 outdated calls (`demo/sales_report.py`) | Fix correct: 3B via Ollama 10/10; our DPO model (GGUF q8_0) 6/10 |
| Detector vs rules, imports removed | macro-F1 0.996 vs 0.391 |
| Detector vs rules, 24 hand-written hard cases | macro-F1 0.917 vs 0.496 |
| Rules alone, clean code with imports | macro-F1 0.997 |
| CodeBERT on ONNX (CPU) | 33 ms per file, 1.2 s startup (PyTorch: 59 ms, 7.8 s) |

Caveats:
- The DPO test questions share API families with training, so this is not evidence for unseen deprecations.
- The DPO model does not beat the base model as a fixer, because the fixer prompt already names the replacement API.
- The near-perfect held-out CodeBERT scores (0.999 by function, 0.996 by API) come from an easy task, and the by-API test has only three APIs.
- In a manual check of four snippets, CodeBERT gave a false alarm on a plain list `append` in a pandas file and missed `np.float` as a `dtype`.
  That is not an evaluation, but the rule baseline is the safer default for a demo.
- Verifier labels are a proxy and were not audited by hand.

Data: 39k Llama-3.1-8B answers on AceCode questions, labeled in Docker, filtered of made-up APIs, became 779 preference pairs (625/90/64).
DPO ran 865 s on one RTX 5090 laptop GPU (LoRA r=16, beta 0.1, lr 5e-5, 2 epochs).

## Setup

```
uv sync                          # base install: rule baseline, tests
uv sync --extra ml --extra onnx  # adds what the detector and fixer need
uv run pytest
uv run ruff check .
uv run outdated-checker check tests/fixtures/sample_old.py   # rule baseline on a sample
```

**macOS, repo under `~/Desktop` or `~/Documents` (iCloud):** macOS hides files in `.venv`, and Python 3.12.4+ then ignores the editable
install (`ModuleNotFoundError: outdated_checker`). Keep the venv outside iCloud and symlink it:

```
rm -rf .venv && mkdir -p ~/.venvs && ln -s ~/.venvs/outdated-checker .venv && uv sync
```

**Docker (only for labeling data, not for the extension):** build the verifier image with
`docker build -f docker/Dockerfile.verifier -t verifier:new .`, then `uv run outdated-checker verify tests/fixtures/runnable_old.py --image verifier:new`.

## Model weights

Both models are public on HuggingFace and download on first use (no login). A local folder is used first if it exists. Repo ids are in
`src/outdated_checker/weights.py`.

| Model | Repo | Local folder |
|---|---|---|
| CodeBERT detector (ONNX fp32 + PyTorch, threshold in `detector.json`) | [ScottBiggs2/codebert-outdated-api-detector](https://huggingface.co/ScottBiggs2/codebert-outdated-api-detector) | `outputs/codebert-onnx`, `outputs/codebert` |
| DPO-tuned Qwen2.5-Coder-1.5B (merged; a `-lora` adapter repo also exists) | [jfrancoboeta/Llama-distilled-Qwen2.5-Coder-1.5B-DPO-current-api](https://huggingface.co/jfrancoboeta/Llama-distilled-Qwen2.5-Coder-1.5B-DPO-current-api) | HF cache |
| Same DPO model as GGUF q8_0, for Ollama | [jfrancoboeta/Llama-distilled-Qwen2.5-Coder-1.5B-DPO-current-api-GGUF](https://huggingface.co/jfrancoboeta/Llama-distilled-Qwen2.5-Coder-1.5B-DPO-current-api-GGUF) | Ollama store |

The detector's ONNX file is about 500 MB, and the DPO model about 3 GB (about 6 GB of RAM in fp32 on a Mac). Stock Ollama
`qwen2.5-coder:3b` still works with `--model qwen2.5-coder:3b`. The DPO model runs in Ollama from the GGUF repo
(`ollama run hf.co/jfrancoboeta/Llama-distilled-Qwen2.5-Coder-1.5B-DPO-current-api-GGUF`, 1.6 GB). In the extension, set
`outdatedChecker.fixerModel` to an Ollama model name; see `demo/README.md`.
Tests never touch the network.

## Running the VS Code extension

You run it in a development window instead of installing it.

1. `uv sync --extra ml --extra onnx`. Note the path of the Python that has the project installed (with the iCloud fix above, `~/.venvs/outdated-checker/bin/python`).
2. `code --extensionDevelopmentPath="$PWD/vscode-extension"`. A second window titled `[Extension Development Host]` opens; use it for everything below.
   (Opening `vscode-extension/` and pressing F5 or Run, Start Debugging does the same.)
3. In that window's settings (Cmd+,) set `outdatedChecker.pythonPath` to the Python from step 1. To use the rule baseline,
   set `outdatedChecker.detectorFactory` to an empty string. Otherwise it uses the CodeBERT ONNX detector.
4. Open a **saved `.py` file** and trust the workspace if asked. Untitled or extension-less files are plain text and are silently ignored, and an untrusted workspace is too.
5. Try this and save:
   ```python
   import pandas as pd
   df = pd.DataFrame({"a": [1]})
   df = df.append({"a": 2}, ignore_index=True)
   ```
   A squiggle appears. Press Cmd+., choose **Fix with Qwen**, review the diff, and apply.

**Choosing the fixer.** `outdatedChecker.fixerModel` selects it (see `demo/README.md` for a worked example):

| Setting | Fixer | Notes |
|---|---|---|
| empty (default) | DPO Qwen 1.5B through transformers | First fix downloads about 3 GB and takes a few minutes; every fix reloads the model (about 35 s each in the demo) |
| `hf.co/jfrancoboeta/Llama-distilled-Qwen2.5-Coder-1.5B-DPO-current-api-GGUF` | Same DPO model as q8_0 GGUF in Ollama | About 4 s per fix; run `ollama pull` on that name first. [GGUF repo](https://huggingface.co/jfrancoboeta/Llama-distilled-Qwen2.5-Coder-1.5B-DPO-current-api-GGUF) |
| `qwen2.5-coder:3b` | Stock 3B in Ollama (`ollama pull qwen2.5-coder:3b`) | About 5 s per fix; fixed all 10 demo calls, against 6 of 10 for the DPO model |

For a live demo, the 3B model through Ollama is the safest choice. The DPO model is the one we trained.
Errors go to View, Output, "Outdated Checker". More detail is in [`vscode-extension/README.md`](vscode-extension/README.md).

## Repo layout

| Path | Purpose |
|---|---|
| `src/outdated_checker/baseline/` | Rule-based detector |
| `src/outdated_checker/parsing/` | `ast` import-alias resolution and API reference extraction |
| `src/outdated_checker/detector/` | CodeBERT: candidate finder, dataset, training, ONNX export and runtime, evaluation |
| `src/outdated_checker/fixer/` | Qwen fixer, prompt, bridge for the extension, 46-case fixer eval |
| `src/outdated_checker/verifier/` | Sandbox runners and labeling (errors and `DeprecationWarning`s) |
| `src/outdated_checker/data/`, `train/` | Data pipeline (generate, build dataset, build pairs) and DPO training |
| `src/outdated_checker/weights.py` | HuggingFace repo ids and download logic |
| `vscode-extension/` | The extension |
| `scripts/` | `harvest/` (full DPO dataset run), `dpo_eval/` (DPO evaluation, LoRA merge), Slurm scripts, `make_pairs.sh` |
| `configs/` | Library versions, rule tables, prompt nudges |
| `docker/` | Verifier images (Docker; the Apptainer definition is stale) |
| `demo/` | A file with 10 outdated calls for trying the extension |
| `docs/` | Proposal, data pipeline guide, dataset research, paper draft |
| `CODEBERT_SUMMARY.md` | How the detector works, file by file |

To rebuild the training data or rerun DPO, follow [`docs/data-pipeline.md`](docs/data-pipeline.md). Do not run generation or training on a laptop.

## Open items

- Muhammed's commit `9d88f30` on `codebert-detector`: the candidate finder also considers unimported bare names, and `evaluate.py` reuses runs. The imports-removed CodeBERT score above probably depends on it.
- Rerun the CodeBERT versus rules evaluation on code that models actually write; hand-audit about 50 verifier labels; GitChameleon held-out eval.
- Only a q8_0 GGUF exists; no smaller quantization. Keep the transformers fixer loaded between fixes; RLVR stretch goal.
