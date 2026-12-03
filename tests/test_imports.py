import ast

from outdated_checker.parsing.imports import resolve_imports


def test_aliases():
    tree = ast.parse(
        "import pandas as pd\nimport os.path\nfrom sklearn.datasets import load_boston as lb\n"
        "from . import x\nfrom m import *\n"
    )
    assert resolve_imports(tree) == {
        "pd": "pandas",
        "os": "os",
        "lb": "sklearn.datasets.load_boston",
    }
