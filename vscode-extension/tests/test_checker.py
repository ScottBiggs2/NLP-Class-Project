"""Run from repository root: uv run python vscode-extension/tests/test_checker.py"""
import importlib.util
from pathlib import Path
import sys
import types

spec = importlib.util.spec_from_file_location('extension_checker', Path(__file__).resolve().parents[1] / 'checker.py')
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)
module = types.ModuleType('fake_detector')
loads = []

class Detector:
    def predict(self, code):
        return []

def factory():
    loads.append(1)
    return Detector()

module.factory = factory
sys.modules[module.__name__] = module
assert checker.check('one', 'fake_detector:factory') == []
assert checker.check('two', 'fake_detector:factory') == []
assert len(loads) == 1
print('Detector cache test passed')
