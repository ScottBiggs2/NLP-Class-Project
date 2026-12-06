import importlib
import json
import sys
from pathlib import Path
from contextlib import redirect_stdout

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

from outdated_checker.schemas import Finding

DEFAULT_FACTORY = 'outdated_checker.detector.onnx_detector:default_detector'
_detectors = {}


def check(code, factory=DEFAULT_FACTORY):
    if factory not in _detectors:
        if factory:
            module, name = factory.split(':', 1)
            _detectors[factory] = getattr(importlib.import_module(module), name)()
        else:
            from outdated_checker.baseline.rules import RuleDetector
            _detectors[factory] = RuleDetector()
    return [Finding.model_validate(f).model_dump() for f in _detectors[factory].predict(code)]


def handle(request):
    with redirect_stdout(sys.stderr):
        return check(request['code'], request.get('detectorFactory', DEFAULT_FACTORY))


if __name__ == '__main__':
    if '--server' in sys.argv:
        for line in sys.stdin.buffer:
            try:
                result = {'findings': handle(json.loads(line))}
            except Exception as exc:
                result = {'error': str(exc)}
            print(json.dumps(result), flush=True)
    else:
        try:
            print(json.dumps(handle(json.loads(sys.stdin.buffer.read()))))
        except Exception as exc:
            print(str(exc), file=sys.stderr)
            sys.exit(1)
