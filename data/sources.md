# Data sources

Drop raw downloads in `data/raw/<source>/`. Nothing in `data/raw`, `interim`, or `processed` is committed.

| Source key | Origin | Size (per proposal) | Use | Status |
|---|---|---|---|---|
| `acecode` | [TIGER-Lab/AceCode-87K](https://huggingface.co/datasets/TIGER-Lab/AceCode-87K), MIT | 87,149 questions with assert tests (~1 GB parquet) | **Primary:** questions for self-generated data | Loader implemented (`AceCode` in `sources.py`); not yet downloaded |
| `wang_icse25` | Wang et al., ICSE 2025 | 28,125 prompts, 145 API mappings, 8 libs | Prompts + old-to-new mappings | TODO: locate release, license |
| `edapibench` | EDAPIBench | 3,000+ instances, 70+ deprecated APIs | Extra train/test | TODO |
| `api_evolution` | API evolution benchmark | 270 updates (45 deprecated) | Held-out test | TODO |
| `harvested` | Outputs from older open code models (e.g. CodeLlama) | ~10,000 answers | "Rejected" (outdated) examples | TODO: generation script |
| `changelogs` | Official changelogs: pandas, NumPy, scikit-learn, PyTorch | 4 libs | Retrieval corpus + rule table | TODO: scraper |

Normalized on-disk format: JSONL, one `CodeSample` / `ApiMapping` per line (see `src/outdated_checker/schemas.py`).

Note: the benchmark rows below are no longer on the critical path (see README, self-generated dataset plan).
