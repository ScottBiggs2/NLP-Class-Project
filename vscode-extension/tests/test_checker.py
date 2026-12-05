import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BRIDGE = ROOT / 'vscode-extension' / 'checker.py'


class CheckerTests(unittest.TestCase):
    def run_check(self, code):
        result = subprocess.run([sys.executable, str(BRIDGE)], input=json.dumps({'code': code}),
                                text=True, capture_output=True, check=True)
        return json.loads(result.stdout)

    def test_old_fixture(self):
        findings = self.run_check((ROOT / 'tests/fixtures/sample_old.py').read_text())
        self.assertEqual(len(findings), 4)
        self.assertEqual(findings[0]['old_api'], 'pandas.DataFrame.append')
        self.assertEqual(findings[0]['line'], 6)

    def test_current(self):
        self.assertEqual(self.run_check('import numpy as np\nx = np.zeros(3, dtype=float)'), [])

    def test_invalid_syntax(self):
        self.assertEqual(self.run_check('def broken('), [])

    def test_unicode(self):
        findings = self.run_check('import numpy as np\nx = "é😀"; y = np.int(3)')
        self.assertEqual(findings[0]['col'], len('x = "é😀"; y = '.encode('utf8')))


if __name__ == '__main__':
    unittest.main()
