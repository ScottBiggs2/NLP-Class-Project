"""Relabel error-based OUTDATED samples whose missing API never existed (model hallucination).

The labeler marks a sample OUTDATED when it fails with e.g. `module 'numpy' has no attribute 'X'`.
That is right for removed APIs (np.int, time.clock) but also fires on made-up ones
(Thread.result, typing.AbstractIterable), which teach DPO nothing about API age. This re-runs
every OUTDATED sample that has no warning, keeps it OUTDATED only if the error is an explicit
"was removed" message or names an API in REAL_REMOVED, and relabels the rest BROKEN.

    python scripts/harvest/filter_made_up.py data/processed/full_labeled.jsonl \
        data/processed/full_labeled_filtered.jsonl [--workers 12]
Also writes <out>.errors.jsonl with the error of every re-run sample (for auditing).
"""

from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

from outdated_checker.io import read_jsonl
from outdated_checker.schemas import Question
from outdated_checker.verifier.harness import run_many
from outdated_checker.verifier.label import _REMOVED_MSG
from outdated_checker.verifier.runner import DockerSandbox

# APIs that existed in an older release and were removed or renamed (checked by hand against the
# errors of the full harvest). Keys are "<module or type>.<name>" as parsed by api_key().
REAL_REMOVED = frozenset(
    """
    DataFrame.append DataFrame._append Series.append DataFrame.applymap
    numpy.in1d numpy.int numpy.float numpy.bool numpy.object numpy.str numpy.long numpy.asscalar
    numpy.math numpy.string_ numpy.unicode_ numpy.float_ numpy.NINF numpy.alltrue numpy.product
    numpy._core.defchararray numpy.core.defchararray numpy._core.defchar_array
    time.clock Thread.isAlive types.DictType string.maketrans
    collections.Container collections.Iterable collections.Sequence collections.MutableMapping
    collections.Iterator collections.Hashable collections.Mapping collections.MutableSet
    collections.Callable collections.Set collections.MutableSequence collections.Sized
    collections.Generator collections.Awaitable collections.KeysView collections.ValuesView
    sklearn.utils.safe_indexing scipy.stats.binom_test scipy.stats.nanmean
    read_csv.squeeze pandas.np pandas.compat.StringIO matplotlib.cm.get_cmap
    torch.testing.assert_allclose
    """.split()
)

_PATTERNS = [
    (re.compile(r"cannot import name '(\w+)' from '([\w.]+)'"), lambda g: f"{g[1]}.{g[0]}"),
    (re.compile(r"module '([\w.]+)' has no attribute '(\w+)'"), lambda g: f"{g[0]}.{g[1]}"),
    (re.compile(r"'(\w+)' object has no attribute '(\w+)'"), lambda g: f"{g[0]}.{g[1]}"),
    (re.compile(r"type object '(\w+)' has no attribute '(\w+)'"), lambda g: f"{g[0]}.{g[1]}"),
    (re.compile(r"([\w.]+)\(\) got an unexpected keyword argument '(\w+)'"),
     lambda g: f"{g[0]}.{g[1]}"),
    (re.compile(r"No module named '([\w.]+)'"), lambda g: g[0]),
]  # fmt: skip


def api_key(msg: str) -> str | None:
    for pat, fmt in _PATTERNS:
        if m := pat.search(msg):
            return fmt(m.groups())
    return None


def is_real(error_message: str) -> bool:
    return bool(_REMOVED_MSG.search(error_message)) or api_key(error_message) in REAL_REMOVED


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("labeled", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--questions", type=Path, default=Path("data/interim/questions.jsonl"))
    ap.add_argument("--image", default="verifier:new")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()

    rows = [json.loads(line) for line in a.labeled.read_text(encoding="utf-8").splitlines() if line]
    todo = [r for r in rows if r["label"] == "outdated" and not r["warnings"]]
    qmap = {q.id: q for q in read_jsonl(a.questions, Question)}
    items = [(r["code"], "\n".join(qmap[r["question_id"]].tests)) for r in todo]
    results = run_many(items, DockerSandbox(a.image), a.workers, 30.0)

    kept = collections.Counter()
    dropped = collections.Counter()
    errors = []
    for r, v in zip(todo, results, strict=True):
        msg = v.error_message or ""
        key = api_key(msg) or msg[:60]
        real = v.exit_code != 0 and is_real(msg)
        (kept if real else dropped)[key] += 1
        if not real:
            r["label"] = "broken"
        errors.append({"id": r["id"], "error_type": v.error_type, "error_message": msg[:300],
                       "api": key, "kept": real})  # fmt: skip
    a.out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    a.out.with_suffix(".errors.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in errors), encoding="utf-8"
    )
    print(f"re-ran {len(todo)} error-based OUTDATED: kept {sum(kept.values())}, "
          f"relabeled BROKEN {sum(dropped.values())}")  # fmt: skip
    print("kept:", kept.most_common(25))
    print("dropped (top):", dropped.most_common(15))


if __name__ == "__main__":
    main()
