from outdated_checker.detector.candidates import MARK
from outdated_checker.detector.dataset import (
    group_split,
    hide_resolved_names,
    make_example,
    wang_example,
)
from outdated_checker.detector.synthetic import synthetic_snippets
from outdated_checker.detector.wang import import_header, to_snippet

FUNCTION = (
    "    def test_prod(self):\n"
    "        x = np.ones(3)\n"
    "        assert np.product(x) == 1\n"
    "        return x\n"
)


def _sample(category="outdated", cut_after=2):
    lines = FUNCTION.splitlines(keepends=True)
    return {
        "function": FUNCTION,
        "probing input": "".join(lines[:cut_after]),
        "alias dict": {"np.product": "numpy.product", "np.ones": "numpy.ones"},
        "deprecated api": ["numpy.product"],
        "replacement api": "numpy.prod",
        "category": category,
    }


def test_import_header_rebuilds_aliases():
    header = import_header(
        {
            "np.prod": "numpy.prod",
            "F.pad": "torch.nn.functional.pad",
            "DataFrame.clip": "pandas.DataFrame.clip",
            "torch.svd": "torch.svd",
        }
    )
    assert header == [
        "from pandas import DataFrame",
        "from torch.nn import functional as F",
        "import numpy as np",
        "import torch",
    ]


def test_snippet_is_parseable_and_points_at_the_target_line():
    s = to_snippet("numpy", _sample())
    lines = s.code.splitlines()
    assert lines[0] == "import numpy as np"
    assert lines[s.line - 1].strip() == "assert np.product(x) == 1"
    assert s.outdated


def test_snippet_dropped_when_target_line_lacks_the_api():
    assert to_snippet("numpy", _sample(cut_after=1)) is None


def test_wang_example_resolves_api_and_marks_context():
    ex = wang_example(0, to_snippet("numpy", _sample()))
    assert (ex.api, ex.label, ex.kind) == ("numpy.product", 1, "resolved")
    assert MARK + "    assert np.product(x) == 1" in ex.context


def test_group_split_keeps_groups_together_and_is_deterministic():
    ex = wang_example(0, to_snippet("numpy", _sample()))
    rows = [ex.model_copy(update={"id": str(i), "group": f"g{i % 7}"}) for i in range(70)]
    first = group_split(rows, key=lambda e: e.group)
    assert first == group_split(rows, key=lambda e: e.group)
    owners = {}
    for split, members in first.items():
        for r in members:
            assert owners.setdefault(r.group, split) == split


def test_hide_resolved_names_masks_about_half():
    ex = wang_example(0, to_snippet("numpy", _sample()))
    rows = [ex.model_copy(update={"id": str(i)}) for i in range(200)]
    hidden = sum(r.api == "?.product" for r in hide_resolved_names(rows))
    assert 60 < hidden < 140


def test_every_synthetic_template_has_a_candidate_and_both_labels_exist():
    snippets = synthetic_snippets(variants=2)
    labels_for_append = set()
    for s in snippets:
        name = s.old_api.rsplit(".", 1)[-1]
        ex = make_example(
            "x", s.code, s.line, {name}, s.label, s.old_api, s.library, "syn", s.group
        )
        assert ex is not None, s.code
        if name == "append":
            labels_for_append.add(s.label)
    assert labels_for_append == {0, 1}
