"""Full-run prompts: 3000 questions, plain + one prompt per useful nudge (chosen from the sweep).

Questions [50:3050] of questions.jsonl: skips the 50 used by the smoke test; the sweep used the
last 100 of 8000, so there is no overlap.

Writes to data/interim/:
  prompts_full.jsonl          all records (build-dataset / build-pairs need every prompt_id)
  prompts_full_plain.jsonl    plain only   (generated with 2 samples)
  prompts_full_nudged.jsonl   nudged only  (generated with 1 sample per nudge)
"""

from pathlib import Path

from outdated_checker.config import load_nudges
from outdated_checker.data.prompts import SYSTEM, user_message
from outdated_checker.io import read_jsonl, write_jsonl
from outdated_checker.schemas import PromptRecord, Question

# Nudges with >= 2% OUTDATED in the sweep, minus `inspect` (its hits were mostly made-up APIs).
KEEP = [
    "datetime-now", "collections", "threading", "numpy-arrays", "pandas-incremental",
    "numpy-dtypes", "sklearn", "scipy", "torch", "pandas-frame", "time",
]  # fmt: skip

data = Path("data/interim")
questions = list(read_jsonl(data / "questions.jsonl", Question))[50:3050]
nudges = [n for n in load_nudges() if n.id in KEEP]
assert len(nudges) == len(KEEP), "a nudge id in KEEP is missing from configs/nudges.yaml"


def record(q: Question, nudge=None) -> PromptRecord:
    return PromptRecord(
        prompt_id=f"{q.id}:plain" if nudge is None else f"{q.id}:nudged-{nudge.id}",
        question_id=q.id,
        variant="plain" if nudge is None else "nudged",
        nudge_id=None if nudge is None else nudge.id,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_message(q, nudge)},
        ],
    )


plain = [record(q) for q in questions]
nudged = [record(q, n) for q in questions for n in nudges]
write_jsonl(data / "prompts_full_plain.jsonl", plain)
write_jsonl(data / "prompts_full_nudged.jsonl", nudged)
write_jsonl(data / "prompts_full.jsonl", plain + nudged)
print(
    f"{len(questions)} questions: {len(plain)} plain + {len(nudged)} nudged prompts "
    f"-> {2 * len(plain) + len(nudged)} generations"
)
