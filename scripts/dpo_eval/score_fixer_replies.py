"""Stage 2 (Docker): score stored replies with the normal fixer evaluation.
python scripts/dpo_eval/score_fixer_replies.py base dpo"""

import json
import sys

from outdated_checker.fixer.cases import CASES
from outdated_checker.fixer.evaluate import case_inputs, evaluate, summarize, validate
from outdated_checker.fixer.llm import LLMFixer
from outdated_checker.fixer.prompt import build_messages

from outdated_checker.verifier.runner import DockerSandbox

sandbox = DockerSandbox("verifier:new")
valid = {v.id for v in validate(CASES, sandbox, 8) if v.valid}
cases = [c for c in CASES if c.id in valid]
results = {}


class Replay:
    """ChatClient that returns the stored reply for each prompt."""

    def __init__(self, by_msgs: dict[str, str]):
        self.by_msgs = by_msgs

    def chat(self, messages):
        return self.by_msgs[json.dumps(messages)]


for name in sys.argv[1:]:
    replies = json.load(open(f"data/interim/fixer_replies_{name}.json"))
    by_msgs = {json.dumps(build_messages(*case_inputs(c))): replies[c.id]["reply"] for c in cases}

    res = evaluate(LLMFixer(Replay(by_msgs)), cases, sandbox, 8)
    results[name] = {r.id: r.clean for r in res}
    s = summarize(res)
    print(
        name,
        json.dumps(
            {
                k: (
                    v
                    if not isinstance(v, dict)
                    else {kk: v[kk] for kk in ("n", "api_fixed", "clean")}
                )
                for k, v in s.items()
                if k in ("overall", "easy", "hard")
            }
        ),
    )
a, b = sys.argv[1:3]
print("fixed only by", b, [k for k in results[a] if results[b][k] and not results[a][k]])
print("fixed only by", a, [k for k in results[a] if results[a][k] and not results[b][k]])
