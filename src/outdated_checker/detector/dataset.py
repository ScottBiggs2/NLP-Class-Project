"""Build the CodeBERT training data (JSONL) from the Wang snippets plus synthetic hard cases."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import warnings
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel

from ..config import CONFIG_DIR, DATA_DIR, DEFAULT_RULES
from ..io import write_jsonl
from ..schemas import ApiMapping
from .candidates import context_window, find_candidates
from .synthetic import synthetic_snippets
from .wang import IN_SCOPE, LIBRARY_NAMES, WangSnippet, load_wang

WANG_RULES = CONFIG_DIR / "rules_wang.json"
SPLITS = ("train", "val", "test")


class DetectorExample(BaseModel):
    """One line for CodeBERT to classify: the API text, the marked context and the label."""

    id: str
    api: str  # how the candidate finder names the call, e.g. "torch.svd" or "?.render"
    context: str  # lines around the target, target marked with "# >>> "
    label: int  # 1 outdated, 0 current
    old_api: str  # the deprecated API this example is about, used for the by-API split
    library: str
    source: str  # "wang_icse25" or "synthetic"
    kind: str  # "resolved", "unresolved", "syntax_error" or a synthetic case name
    group: str  # copies of the same function share a group, used for the by-function split
    code: str  # full snippet, so whole-file detectors can be scored on the same input
    line: int


def _last_name(api: str) -> str:
    return api.rsplit(".", 1)[-1]


def _parses(code: str) -> bool:
    try:
        ast.parse(code)
    except SyntaxError:
        return False
    return True


def make_example(
    ex_id: str,
    code: str,
    line: int,
    names: set[str],
    label: int,
    old_api: str,
    library: str,
    source: str,
    group: str,
    kind: str | None = None,
) -> DetectorExample | None:
    """Find the candidate on `line` and wrap it as an example, or None if there is none."""
    on_line = [c for c in find_candidates(code, names) if c.line == line]
    if not on_line:
        return None
    cand = on_line[0]
    if kind is None:
        if not _parses(code):
            kind = "syntax_error"
        else:
            kind = "resolved" if cand.resolved else "unresolved"
    return DetectorExample(
        id=ex_id,
        api=cand.api,
        context=context_window(code, line),
        label=label,
        old_api=old_api,
        library=library,
        source=source,
        kind=kind,
        group=group,
        code=code,
        line=line,
    )


def wang_example(index: int, s: WangSnippet) -> DetectorExample | None:
    # outdated lines are found by the old name, current lines by the replacement name
    apis = s.deprecated if s.outdated else (s.replacement,)
    names = {_last_name(a) for a in apis}
    return make_example(
        ex_id=f"wang-{s.library}-{index}",
        code=s.code,
        line=s.line,
        names=names,
        label=int(s.outdated),
        old_api=s.deprecated[0],
        library=s.library,
        source="wang_icse25",
        group=s.group,
    )


def group_split(
    examples: list[DetectorExample],
    key: Callable[[DetectorExample], str],
    fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 0,
) -> dict[str, list[DetectorExample]]:
    """Split so every example with the same key lands in the same split (no leakage)."""
    out: dict[str, list[DetectorExample]] = {name: [] for name in SPLITS}
    for ex in examples:
        digest = hashlib.sha1(f"{seed}:{key(ex)}".encode()).hexdigest()[:8]
        u = int(digest, 16) / 0xFFFFFFFF
        if u < fractions[0]:
            out["train"].append(ex)
        elif u < fractions[0] + fractions[1]:
            out["val"].append(ex)
        else:
            out["test"].append(ex)
    return out


def hide_resolved_names(rows: list[DetectorExample], seed: int = 0) -> list[DetectorExample]:
    """Turn about half of the resolved names into "?.name", so the model must read the code."""
    out = []
    for ex in rows:
        digest = int(hashlib.sha1(f"{seed}:hide:{ex.id}".encode()).hexdigest()[:8], 16)
        if ex.api.startswith("?.") or digest % 2:
            out.append(ex)
        else:
            out.append(ex.model_copy(update={"api": f"?.{_last_name(ex.api)}"}))
    return out


def wang_rule_table(snippets: list[WangSnippet]) -> list[ApiMapping]:
    """Seed rules plus every old -> new mapping seen in the Wang snippets."""
    seed_rules = json.loads(DEFAULT_RULES.read_text(encoding="utf-8"))
    mappings = {m["old_api"]: ApiMapping.model_validate(m) for m in seed_rules}
    for s in snippets:
        for old in s.deprecated:
            if old not in mappings:
                note = f"{_last_name(old)} is deprecated or removed in recent {s.library} versions."
                mappings[old] = ApiMapping(
                    old_api=old, new_api=s.replacement, library=s.library, note=note
                )
    return sorted(mappings.values(), key=lambda m: m.old_api)


def _summary(splits: dict[str, list[DetectorExample]]) -> dict[str, dict]:
    summary = {}
    for name, rows in splits.items():
        summary[name] = {
            "n": len(rows),
            "outdated": sum(r.label for r in rows),
            "current": sum(1 - r.label for r in rows),
            "by_library": dict(Counter(r.library for r in rows).most_common()),
            "by_kind": dict(Counter(r.kind for r in rows).most_common()),
            "old_apis": len({r.old_api for r in rows}),
        }
    return summary


def build(raw_dir: Path, out_dir: Path, folders: tuple[str, ...], seed: int = 0) -> dict:
    """Build examples, write both splits and the Wang rule table, and return the stats."""
    # old GitHub code has strings like "\s" that make every parse print a SyntaxWarning
    warnings.simplefilter("ignore", SyntaxWarning)
    snippets, dropped_lines = load_wang(raw_dir, folders)
    examples, no_candidate = [], 0
    for i, s in enumerate(snippets):
        ex = wang_example(i, s)
        if ex is None:
            no_candidate += 1
        else:
            examples.append(ex)

    # the same line can appear in many forks, keep one copy per (context, label)
    unique, seen = [], set()
    for ex in examples:
        if (ex.context, ex.label) not in seen:
            seen.add((ex.context, ex.label))
            unique.append(ex)

    synthetic = []
    for i, s in enumerate(synthetic_snippets(seed=seed)):
        ex = make_example(
            ex_id=f"synthetic-{i}",
            code=s.code,
            line=s.line,
            names={_last_name(s.old_api)},
            label=s.label,
            old_api=s.old_api,
            library=s.library,
            source="synthetic",
            group=s.group,
            kind=s.kind,
        )
        if ex is None:
            raise ValueError(f"synthetic template has no candidate on its target line: {s.code}")
        synthetic.append(ex)

    stats: dict = {
        "wang_samples_dropped_no_target_line": dropped_lines,
        "wang_snippets_dropped_no_candidate": no_candidate,
        "wang_duplicates_removed": len(examples) - len(unique),
    }
    split_keys = {"by_function": lambda e: e.group, "by_api": lambda e: e.old_api}
    for split_name, key in split_keys.items():
        splits = group_split(unique, key, seed=seed)
        # val and test keep the real names, so they match what the model sees in the editor
        splits["train"] = hide_resolved_names(splits["train"], seed)
        # synthetic hard cases are training data only, the hard-case test set is written by hand
        splits["train"].extend(synthetic)
        for name, rows in splits.items():
            write_jsonl(out_dir / split_name / f"{name}.jsonl", rows)
        stats[split_name] = _summary(splits)

    mappings = wang_rule_table(snippets)
    rules_json = json.dumps([m.model_dump(mode="json") for m in mappings], indent=2) + "\n"
    WANG_RULES.write_text(rules_json, encoding="utf-8")
    stats["rule_table"] = {"path": str(WANG_RULES.name), "rules": len(mappings)}
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the CodeBERT detector dataset.")
    parser.add_argument("--raw", type=Path, default=DATA_DIR / "raw" / "wang_icse25")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "processed" / "detector")
    parser.add_argument(
        "--all-libraries", action="store_true", help="also use the 4 extra libraries"
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    folders = tuple(LIBRARY_NAMES) if args.all_libraries else IN_SCOPE
    stats = build(args.raw, args.out, folders, args.seed)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
