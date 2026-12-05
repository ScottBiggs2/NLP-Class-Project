import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from outdated_checker.baseline.rules import RuleDetector
from outdated_checker.schemas import Finding


def check(code, factory=""):
    detector = RuleDetector()
    if factory:
        module, name = factory.split(":", 1)
        detector = getattr(importlib.import_module(module), name)()
    return [Finding.model_validate(f).model_dump() for f in detector.predict(code)]


if __name__ == "__main__":
    try:
        request = json.loads(sys.stdin.buffer.read().decode("utf-8"))
        result = check(request["code"], request.get("detectorFactory", ""))
        print(json.dumps(result))
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
