from outdated_checker.parsing.calls import extract_references


def names(src):
    return [r.qualname for r in extract_references(src)]


def test_alias_resolution_and_maximal_chain():
    assert names("import numpy as np\nnp.random.rand(3)") == ["numpy.random.rand"]


def test_attribute_reference_without_call():
    refs = extract_references("import numpy as np\nx = np.float")
    assert [(r.qualname, r.is_call) for r in refs] == [("numpy.float", False)]


def test_keywords_recorded():
    (ref,) = extract_references("import pandas as pd\npd.read_csv('f', sep=',', header=0)")
    assert ref.keywords == ("sep", "header")


def test_variable_type_inference():
    assert "pandas.DataFrame.append" in names(
        "import pandas as pd\ndf = pd.read_csv('f')\ndf.append(1)"
    )


def test_unresolved_names_ignored():
    assert names("items = []\nitems.append(1)") == []
