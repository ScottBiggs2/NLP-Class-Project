# CodeBERT detector: what it does and where

## Goal

The rule baseline flags a call only when it can work out the full name, such as
`pandas.DataFrame.append`. It misses calls whose owner it cannot resolve (`self.df.append(row)`)
and gives up on code that does not parse. The CodeBERT detector reads the code around each
suspicious spot and gives a probability that it is outdated. It plugs in through the same
`Detector.predict(code) -> list[Finding]` interface as `RuleDetector`, so the extension and the
evaluation code do not change.

## How it works, step by step

1. **Find candidates** (`detector/candidates.py`): pick out every spot whose name matches the last
   part of a known deprecated API (`append`, `float`, `error_bad_lines`, ...).
2. **Build the model input**: for each candidate, the API name plus about 8 lines of surrounding
   code, with the target line marked by `# >>> `.
3. **Classify** (coming next): CodeBERT outputs P(outdated). Above a threshold, the spot becomes a
   `Finding` with that probability as its `score`.

## Files

### `src/outdated_checker/detector/candidates.py`

| Name | What it does |
|---|---|
| `Candidate` | One suspicious spot: its API name, position, and whether the owner was resolved |
| `deprecated_names(table)` | Takes the rule table and returns the last part of each old API, e.g. `{"append", "float"}` |
| `find_candidates(code, names)` | Finds all candidate spots in a file. Uses the Python parser, or a text search (regex) if the code does not parse |
| `context_window(code, line)` | Returns 6 lines before and 2 after a line, with the target line marked. This is what CodeBERT reads |

How `find_candidates` decides:

- **Attribute with a matching name** (`df.append`, `self.df.append`, `t.float`): always a
  candidate. If Scott's parser resolved it, we use the full name (`pandas.DataFrame.append`),
  otherwise `?.append`.
- **Bare name** (`load_boston()`): only if it was imported, so built-ins like `float(x)` are skipped.
- **Keyword argument** (`error_bad_lines=False`): a candidate, named after the function it is
  passed to when that is known.
- **Code that does not parse**: a regex looks for `.append`-style text and `(name=` keyword text.

We reuse Scott's `extract_references` for resolving names and only look its answers up by
position, so we never change `parsing/calls.py`.

### `tests/test_candidates.py`

Fast tests with no model: the sample file, an unresolved `self.df.append`, built-in `float()` being
skipped, the regex fallback on broken code, and the context window.

## Changes to shared files (mention in the PR)

- `verifier/harness.py`: `posixpath.basename` became `ntpath.basename`. Warnings are only counted
  when they come from `sample.py`, and `posixpath` cannot split Windows paths like
  `C:\...\sample.py`, so on Windows every warning was dropped and
  `test_deprecation_warning_from_sample_is_outdated` failed. `ntpath` splits on both `/` and `\`,
  so Docker and Windows both work.

## Data

The Wang et al. data lives in `data/raw/wang_icse25/` (git-ignored):

- `probing-inputs/<library>/samples.json`: 27,427 real GitHub functions, each cut off just before a
  line that uses an old API (`outdated`) or its replacement (`up-to-dated`).
- `probing-results/<library>/<model>/*.json`: the same records plus what 7 code LLMs wrote at the
  cut (`probing predictions`), and which APIs that completion used.

## Commands (PowerShell, inside the repo)

```
uv sync
uv run python -m pytest -q
uv run ruff check .
```

Use `python -m pytest` instead of plain `pytest` on this laptop: Windows blocks the `pytest.exe`
launcher inside `.venv`.
