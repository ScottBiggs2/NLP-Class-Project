"""Small templated set of hard cases that the Wang data does not cover (training only)."""

from __future__ import annotations

import random
from dataclasses import dataclass

TARGET = "!!"  # marks the target line inside a template, removed when rendering


@dataclass(frozen=True)
class Template:
    old_api: str  # the deprecated API whose name appears on the target line
    library: str
    label: int  # 1 outdated, 0 current
    kind: str
    text: str


# The same variable names fill both labels, so only the surrounding code tells them apart
_POS_CLASS = """import pandas as pd


class {cls}:
    def __init__(self, path):
        self.{var} = pd.read_csv(path)

    def {fn}(self, {row}):
!!        {stmt}
        return self.{var}
"""

_POS_HELPER = """import pandas as pd


def load_{thing}(path):
    return pd.read_csv(path, index_col=0)


{var} = load_{thing}("{thing}.csv")
!!{stmt}
print({var}.shape)
"""

_POS_PARAM = """import pandas as pd


def {fn}({var}: pd.DataFrame, {row}):
!!    {stmt}
    return {var}
"""

# Statements that use a deprecated DataFrame method on `{owner}`
_DATAFRAME_STMTS = {
    "pandas.DataFrame.append": "{owner} = {owner}.append({row}, ignore_index=True)",
    "pandas.DataFrame.applymap": "{owner} = {owner}.applymap(lambda v: round(v, 2))",
    "pandas.DataFrame.swapaxes": "{owner} = {owner}.swapaxes(0, 1)",
    "pandas.DataFrame.pad": "{owner} = {owner}.pad(limit=2)",
    "pandas.DataFrame.iteritems": "pairs = list({owner}.iteritems())",
}

_NEGATIVES = [
    Template(
        "pandas.DataFrame.append",
        "python",
        0,
        "same_name_list",
        """class {cls}:
    def __init__(self):
        self.{var} = []

    def {fn}(self, {row}):
!!        self.{var}.append({row})
        return len(self.{var})
""",
    ),
    Template(
        "pandas.DataFrame.append",
        "python",
        0,
        "same_name_list",
        """def load_{thing}(path):
    with open(path) as f:
        return f.read().splitlines()


{var} = load_{thing}("{thing}.txt")
!!{var}.append("done")
print(len({var}))
""",
    ),
    Template(
        "pandas.DataFrame.append",
        "python",
        0,
        "same_name_list",
        """from collections import deque


def {fn}({var}: deque, {row}):
!!    {var}.append({row})
    return {var}
""",
    ),
    Template(
        "numpy.float",
        "torch",
        0,
        "same_name_tensor",
        """import torch


def {fn}({var}: torch.Tensor):
    mask = {var} > 0
!!    return mask.float().mean()
""",
    ),
    Template(
        "numpy.int",
        "torch",
        0,
        "same_name_tensor",
        """import torch


{var} = torch.rand(4, 3) * 10
!!labels = {var}.argmax(dim=1).int()
print(labels)
""",
    ),
    Template(
        "pandas.io.formats.style.Styler.render",
        "jinja2",
        0,
        "same_name_other_lib",
        """from jinja2 import Environment, FileSystemLoader

env = Environment(loader=FileSystemLoader("templates"))
{var} = env.get_template("{thing}.html")
!!html = {var}.render(title="{thing}")
""",
    ),
    Template(
        "pandas.io.formats.style.Styler.render",
        "pandas",
        1,
        "unresolved_owner",
        """import pandas as pd

frame = pd.read_csv("{thing}.csv")
{var} = frame.style.highlight_max(axis=0)
!!html = {var}.render()
""",
    ),
    Template(
        "pandas.DataFrame.first",
        "sqlalchemy",
        0,
        "same_name_other_lib",
        """from sqlalchemy.orm import Session


def {fn}(session: Session, user_id):
    {var} = session.query(User).filter_by(id=user_id)
!!    return {var}.first()
""",
    ),
    Template(
        "pandas.DataFrame.last",
        "pandas",
        1,
        "unresolved_owner",
        """import pandas as pd


def {fn}(path):
    {var} = pd.read_csv(path, index_col=0, parse_dates=True)
!!    return {var}.last("7D")
""",
    ),
    Template(
        "pandas.DataFrame.select",
        "bs4",
        0,
        "same_name_other_lib",
        """from bs4 import BeautifulSoup


def {fn}(page):
    {var} = BeautifulSoup(page, "html.parser")
!!    return {var}.select("div.{thing}")
""",
    ),
]

_VARS = ["data", "frame", "table", "records", "rows", "results", "values", "batch", "stats", "log"]
_ROWS = ["row", "entry", "record", "item", "sample"]
_FNS = ["process", "update", "collect", "handle", "summarize", "add_entry", "build_report"]
_CLASSES = ["Tracker", "Report", "Pipeline", "Store", "Recorder", "Buffer"]
_THINGS = ["sales", "users", "metrics", "orders", "events", "prices"]


def _templates() -> list[Template]:
    templates = list(_NEGATIVES)
    for old_api, stmt in _DATAFRAME_STMTS.items():
        for frame, owner in (
            (_POS_CLASS, "self.{var}"),
            (_POS_HELPER, "{var}"),
            (_POS_PARAM, "{var}"),
        ):
            text = frame.replace("{stmt}", stmt.replace("{owner}", owner))
            templates.append(Template(old_api, "pandas", 1, "unresolved_owner", text))
    return templates


def render(text: str, rng: random.Random) -> tuple[str, int]:
    """Fill a template with random names; returns the code and the 1-indexed target line."""
    filled = text.format(
        var=rng.choice(_VARS),
        row=rng.choice(_ROWS),
        fn=rng.choice(_FNS),
        cls=rng.choice(_CLASSES),
        thing=rng.choice(_THINGS),
    )
    lines = filled.splitlines()
    target = next(i for i, line in enumerate(lines) if line.startswith(TARGET))
    lines[target] = lines[target][len(TARGET) :]
    return "\n".join(lines) + "\n", target + 1


@dataclass(frozen=True)
class SyntheticSnippet:
    code: str
    line: int
    label: int
    old_api: str
    library: str
    kind: str
    group: str


def synthetic_snippets(variants: int = 12, seed: int = 0) -> list[SyntheticSnippet]:
    """Render every template `variants` times with different names, skipping exact repeats."""
    rng = random.Random(seed)
    out, seen = [], set()
    for t_index, t in enumerate(_templates()):
        for _ in range(variants):
            code, line = render(t.text, rng)
            if code in seen:
                continue
            seen.add(code)
            group = f"synthetic|{t_index}"
            out.append(SyntheticSnippet(code, line, t.label, t.old_api, t.library, t.kind, group))
    return out
