"""Hand-written hard cases for evaluation only (written separately from the training templates)."""

from __future__ import annotations

from dataclasses import dataclass

TARGET = "!!"


@dataclass(frozen=True)
class HardCase:
    id: str
    kind: str  # which weakness of the rules this case probes
    label: int  # 1 outdated, 0 current
    text: str  # code with the target line starting with "!!"


def unpack(case: HardCase) -> tuple[str, int]:
    """Return the code without the marker and the 1-indexed target line."""
    lines = case.text.strip("\n").splitlines()
    target = next(i for i, line in enumerate(lines) if line.startswith(TARGET))
    lines[target] = lines[target][len(TARGET) :]
    return "\n".join(lines) + "\n", target + 1


HARD_CASES = [
    # outdated calls the rules cannot see because the owner is not resolved
    HardCase(
        "self_df_append",
        "unresolved_owner",
        1,
        """
import pandas as pd


class Ledger:
    def __init__(self):
        self.df = pd.DataFrame(columns=["date", "amount"])

    def add(self, date, amount):
!!        self.df = self.df.append({"date": date, "amount": amount}, ignore_index=True)
""",
    ),
    HardCase(
        "helper_returns_frame",
        "unresolved_owner",
        1,
        """
import pandas as pd


def get_frame(path):
    return pd.read_excel(path)


!!table = get_frame("report.xlsx").applymap(str)
""",
    ),
    HardCase(
        "series_iteritems_attr",
        "unresolved_owner",
        1,
        """
import pandas as pd


class Prices:
    def __init__(self, values):
        self.series = pd.Series(values)

    def show(self):
!!        for day, price in self.series.iteritems():
            print(day, price)
""",
    ),
    HardCase(
        "styler_render",
        "unresolved_owner",
        1,
        """
import pandas as pd

df = pd.read_csv("scores.csv")
styled = df.style.format("{:.2f}").highlight_max()
!!html = styled.render()
""",
    ),
    HardCase(
        "param_append_after_pandas_use",
        "unresolved_owner",
        1,
        """
import pandas as pd


def add_total(frame):
    frame = frame.dropna().reset_index(drop=True)
    total = {"name": "total", "value": frame["value"].sum()}
!!    return frame.append(total, ignore_index=True)
""",
    ),
    # outdated calls in snippets that came without their imports (common in pasted AI answers)
    HardCase(
        "torch_svd_no_import",
        "missing_imports",
        1,
        """
def low_rank(weight, k):
    weight = weight - weight.mean(0)
!!    u, s, v = torch.svd(weight)
    return u[:, :k] @ torch.diag(s[:k])
""",
    ),
    HardCase(
        "np_product_no_import",
        "missing_imports",
        1,
        """
def volume(shape):
    dims = np.asarray(shape)
!!    return np.product(dims)
""",
    ),
    HardCase(
        "torch_cholesky_no_import",
        "missing_imports",
        1,
        """
def sample(mean, cov, n):
!!    chol = torch.cholesky(cov)
    noise = torch.randn(n, mean.shape[0])
    return mean + noise @ chol.T
""",
    ),
    # outdated calls in half-typed code that does not parse
    HardCase(
        "unclosed_append",
        "syntax_error",
        1,
        """
import pandas as pd

log = pd.DataFrame(columns=["step", "loss"])
for step in range(10):
!!    log = log.append({"step": step, "loss": 0.1 * step}
""",
    ),
    HardCase(
        "unclosed_cholesky",
        "syntax_error",
        1,
        """
import torch

cov = torch.eye(3)
!!chol = torch.cholesky(cov
mean = torch.zeros(3)
""",
    ),
    # resolved outdated calls, the rules should catch these too
    HardCase(
        "th_symeig_resolved",
        "resolved",
        1,
        """
import torch as th

a = th.rand(4, 4)
a = a @ a.T
!!values, vectors = th.symeig(a, eigenvectors=True)
""",
    ),
    HardCase(
        "gmm_resolved",
        "resolved",
        1,
        """
from sklearn.mixture import GMM

points = [[0.0], [0.1], [5.0], [5.2]]
!!model = GMM(n_components=2)
model.fit(points)
""",
    ),
    # current code that only shares a name with a deprecated API
    HardCase(
        "list_append",
        "same_name",
        0,
        """
def evens(numbers):
    result = []
    for n in numbers:
        if n % 2 == 0:
!!            result.append(n)
    return result
""",
    ),
    HardCase(
        "loss_history_append",
        "same_name",
        0,
        """
import torch


class Trainer:
    def __init__(self, model):
        self.model = model
        self.history = []

    def step(self, batch, target):
        loss = torch.nn.functional.mse_loss(self.model(batch), target)
!!        self.history.append(loss.item())
""",
    ),
    HardCase(
        "deque_append",
        "same_name",
        0,
        """
from collections import deque


def bfs(graph, start):
    queue = deque([start])
    seen = {start}
    while queue:
        node = queue.popleft()
        for nxt in graph[node]:
            if nxt not in seen:
                seen.add(nxt)
!!                queue.append(nxt)
    return seen
""",
    ),
    HardCase(
        "tensor_float",
        "same_name",
        0,
        """
import torch


def accuracy(logits, labels):
    correct = logits.argmax(dim=1) == labels
!!    return correct.float().mean().item()
""",
    ),
    HardCase(
        "jinja_render",
        "same_name",
        0,
        """
from jinja2 import Template

page = Template("<h1>{{ title }}</h1>")
!!html = page.render(title="Report")
""",
    ),
    HardCase(
        "sqlalchemy_first",
        "same_name",
        0,
        """
def find_user(session, name):
    query = session.query(User).filter(User.name == name)
!!    return query.first()
""",
    ),
    HardCase(
        "soup_select",
        "same_name",
        0,
        """
from bs4 import BeautifulSoup


def links(html):
    soup = BeautifulSoup(html, "html.parser")
!!    return [a["href"] for a in soup.select("a[href]")]
""",
    ),
    HardCase(
        "itertools_product",
        "same_name",
        0,
        """
from itertools import product

sizes = [8, 16]
rates = [0.1, 0.01]
!!for size, rate in product(sizes, rates):
    print(size, rate)
""",
    ),
    # current replacements of deprecated APIs
    HardCase(
        "linalg_svd",
        "replacement",
        0,
        """
import torch

x = torch.rand(5, 3)
!!u, s, vh = torch.linalg.svd(x, full_matrices=False)
""",
    ),
    HardCase(
        "np_linalg_norm",
        "replacement",
        0,
        """
import numpy as np

v = np.array([3.0, 4.0])
!!length = np.linalg.norm(v)
""",
    ),
    HardCase(
        "linalg_svd_no_import",
        "missing_imports",
        0,
        """
def compress(m, k):
!!    u, s, vh = torch.linalg.svd(m)
    return u[:, :k]
""",
    ),
    HardCase(
        "unclosed_list_append",
        "syntax_error",
        0,
        """
names = []
for row in open("people.txt"):
!!    names.append(row.strip(
print(len(names))
""",
    ),
]
