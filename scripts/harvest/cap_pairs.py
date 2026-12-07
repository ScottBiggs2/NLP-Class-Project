"""Cap the share of pairs whose rejected answer is a datetime.utcnow() warning (it dominated the
sweep: 46% of OUTDATED answers). Keeps every other pair; drops utcnow pairs deterministically.

    python scripts/harvest/cap_pairs.py <pairs_dir> [max_share]
Rewrites <pairs_dir>/pairs_{train,val,test}.jsonl in place (originals kept as *.uncapped.jsonl).
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path

pairs_dir = Path(sys.argv[1])
max_share = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25


def is_utcnow(p: dict) -> bool:
    return any("utcnow" in w or "utcfromtimestamp" in w for w in p.get("rejected_warnings", []))


for split in ("train", "val", "test"):
    f = pairs_dir / f"pairs_{split}.jsonl"
    rows = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line]
    other = [p for p in rows if not is_utcnow(p)]
    utc = sorted(
        (p for p in rows if is_utcnow(p)),
        key=lambda p: hashlib.sha1(p["chosen_id"].encode() + p["rejected_id"].encode()).hexdigest(),
    )
    # utc / (utc + other) <= max_share  =>  utc <= max_share / (1 - max_share) * other
    keep_utc = utc[: int(max_share / (1 - max_share) * len(other))]
    shutil.copy(f, f.with_suffix(".uncapped.jsonl"))
    kept = other + keep_utc
    f.write_text("".join(json.dumps(p) + "\n" for p in kept), encoding="utf-8")
    print(f"{split}: {len(rows)} -> {len(kept)} pairs (utcnow {len(utc)} -> {len(keep_utc)})")
