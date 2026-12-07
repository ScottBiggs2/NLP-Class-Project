"""Compare the rule baseline, CodeBERT and both combined on several test sets, with latency."""

from __future__ import annotations

import argparse
import json
import statistics
import time
import warnings
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from ..baseline.rules import RuleDetector, RuleTable
from ..config import DEFAULT_RULES, PROJECT_ROOT
from ..eval.metrics import macro_f1, per_class
from ..interfaces import Detector
from ..io import read_jsonl
from ..schemas import ApiMapping, Finding
from .dataset import WANG_RULES, DetectorExample
from .hard_cases import HARD_CASES, unpack

DATA = PROJECT_ROOT / "data" / "processed" / "detector"
OUT = PROJECT_ROOT / "outputs" / "eval"


@dataclass(frozen=True)
class Case:
    id: str
    code: str
    line: int  # the line whose label we know
    label: int
    kind: str


class Both:
    """Union of two detectors: a line is flagged if either one flags it."""

    def __init__(self, first: Detector, second: Detector):
        self.first, self.second = first, second

    def predict(self, code: str) -> list[Finding]:
        return [*self.first.predict(code), *self.second.predict(code)]


def strip_imports(code: str, line: int) -> tuple[str, int]:
    """Remove the import lines at the top, like a snippet pasted from an AI answer."""
    lines = code.splitlines()
    i = 0
    while i < len(lines) and lines[i].startswith(("import ", "from ")):
        i += 1
    if i and i < len(lines) and not lines[i].strip():
        i += 1
    return "\n".join(lines[i:]) + "\n", line - i


def wang_cases(split_dir: Path, without_imports: bool = False) -> list[Case]:
    cases = []
    for ex in read_jsonl(split_dir / "test.jsonl", DetectorExample):
        code, line = (ex.code, ex.line)
        if without_imports:
            code, line = strip_imports(code, line)
        cases.append(Case(ex.id, code, line, ex.label, ex.kind))
    return cases


def hard_cases() -> list[Case]:
    cases = []
    for c in HARD_CASES:
        code, line = unpack(c)
        cases.append(Case(c.id, code, line, c.label, c.kind))
    return cases


def flag_all(detector: Detector, cases: list[Case]) -> tuple[list[int], list[float]]:
    """A case counts as flagged when the detector reports a finding on its target line."""
    flags, ms = [], []
    for case in cases:
        start = time.perf_counter()
        findings = detector.predict(case.code)
        ms.append((time.perf_counter() - start) * 1000)
        flags.append(int(any(f.line == case.line for f in findings)))
    return flags, ms


def run(detector: Detector, cases: list[Case]) -> dict:
    return summarize(cases, *flag_all(detector, cases))


def summarize(cases: list[Case], flags: list[int], ms: list[float]) -> dict:
    y_true, y_pred = [], []
    missed, false_alarms = [], []
    by_kind: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for case, flagged in zip(cases, flags, strict=True):
        y_true.append(case.label)
        y_pred.append(flagged)
        by_kind[case.kind].append((case.label, flagged))
        if case.label == 1 and not flagged:
            missed.append(case.id)
        if case.label == 0 and flagged:
            false_alarms.append(case.id)
    kinds = {}
    for kind, pairs in sorted(by_kind.items()):
        correct = sum(t == p for t, p in pairs)
        kinds[kind] = {"correct": correct, "n": len(pairs)}
    return {
        "macro_f1": round(macro_f1(y_true, y_pred), 4),
        "per_class": {str(c): asdict(m) for c, m in per_class(y_true, y_pred).items()},
        "n": len(cases),
        "missed": len(missed),
        "false_alarms": len(false_alarms),
        "by_kind": kinds,
        "ms_per_file": {
            "mean": round(statistics.mean(ms), 2),
            "median": round(statistics.median(ms), 2),
            "p95": round(sorted(ms)[int(0.95 * (len(ms) - 1))], 2),
        },
        "missed_ids": missed[:25],
        "false_alarm_ids": false_alarms[:25],
    }


def train_only_table(split_dir: Path) -> RuleTable:
    """Rules for the training APIs only, as if nobody had written rules for the test APIs."""
    seen = {ex.old_api for ex in read_jsonl(split_dir / "train.jsonl", DetectorExample)}
    full = json.loads(WANG_RULES.read_text(encoding="utf-8"))
    return RuleTable([ApiMapping.model_validate(m) for m in full if m["old_api"] in seen])


def markdown(results: dict) -> str:
    rows = [
        "| Test set | Detector | Macro-F1 | Missed | False alarms | Median ms/file |",
        "|---|---|---|---|---|---|",
    ]
    for test_set, by_detector in results.items():
        for name, r in by_detector.items():
            rows.append(
                f"| {test_set} (n={r['n']}) | {name} | {r['macro_f1']:.3f} | {r['missed']} | "
                f"{r['false_alarms']} | {r['ms_per_file']['median']:.1f} |"
            )
    return "\n".join(rows) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate rules vs CodeBERT vs both.")
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "outputs" / "codebert")
    parser.add_argument(
        "--model-by-api", type=Path, default=PROJECT_ROOT / "outputs" / "codebert_by_api"
    )
    parser.add_argument("--rules-only", action="store_true", help="skip CodeBERT (no model needed)")
    parser.add_argument("--limit", type=int, default=None, help="use only N cases per set")
    args = parser.parse_args()
    # old GitHub code has strings like "\s" that make every parse print a SyntaxWarning
    warnings.simplefilter("ignore", SyntaxWarning)

    rules_seed = RuleDetector(RuleTable.load(DEFAULT_RULES))
    rules_wang = RuleDetector(RuleTable.load(WANG_RULES))
    detectors: dict[str, Detector] = {"rules (5 seed)": rules_seed, "rules (43 Wang)": rules_wang}
    if not args.rules_only:
        from .codebert import CodeBertDetector

        detectors["CodeBERT"] = CodeBertDetector(args.model)

    test_sets = {
        "Wang, clean": wang_cases(DATA / "by_function"),
        "Wang, no imports": wang_cases(DATA / "by_function", without_imports=True),
        "Hard cases": hard_cases(),
    }
    results: dict = {}
    for set_name, cases in test_sets.items():
        cases = cases[: args.limit] if args.limit else cases
        results[set_name] = {}
        outputs = {}
        for name, detector in detectors.items():
            print(f"{set_name} / {name} ...", flush=True)
            outputs[name] = flag_all(detector, cases)
            results[set_name][name] = summarize(cases, *outputs[name])
        if "CodeBERT" in outputs:
            # reuse both runs instead of running CodeBERT again: flagged by either, time of both
            (rule_flags, rule_ms), (bert_flags, bert_ms) = (
                outputs["rules (43 Wang)"],
                outputs["CodeBERT"],
            )
            flags = [a | b for a, b in zip(rule_flags, bert_flags, strict=True)]
            ms = [a + b for a, b in zip(rule_ms, bert_ms, strict=True)]
            results[set_name]["rules + CodeBERT"] = summarize(cases, flags, ms)

    # Way B: test APIs were never seen in training, and the rules only know the training APIs
    unseen = wang_cases(DATA / "by_api")
    unseen = unseen[: args.limit] if args.limit else unseen
    results["Unseen APIs (Way B)"] = {
        "rules (training APIs only)": run(RuleDetector(train_only_table(DATA / "by_api")), unseen)
    }
    if not args.rules_only and (args.model_by_api / "config.json").exists():
        from .codebert import CodeBertDetector

        by_api = CodeBertDetector(args.model_by_api)
        results["Unseen APIs (Way B)"]["CodeBERT (Way B model)"] = run(by_api, unseen)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    table = markdown(results)
    (OUT / "results.md").write_text(table, encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
