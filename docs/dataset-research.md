# Dataset research notes and the self-generated data plan

Written 2026-12-03 to 2026-12-05, before the pipeline was run. We ended up generating our own data (see `data-pipeline.md`); these notes explain why.

## Dataset research notes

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
