"""Hand-written fixer test set: small runnable programs that use an outdated API.

Each case has
- `code`: the outdated program. The flagged line starts with "!!" (removed before use).
- `tests`: asserts appended to the program. They check behavior, not which API was used.
- `solution`: a reference fix written by us, used to validate the case (it must run clean
  and pass the tests on the newest libraries) and never shown to the model.

APIs come from the Wang et al. mapping table (configs/rules_wang.json on codebert-detector).
Dataset fetchers (load_boston, fetch_mldata) are left out: the sandbox has no network.
Some torch APIs may still exist on the newest version with only a UserWarning; the validation
step (`python -m outdated_checker.fixer.evaluate --validate-only`) reports and drops those.

"hard" marks cases where a plain rename is not enough (argument order, return shape, changed
defaults or semantics), so results can be split into easy and hard.
"""

from __future__ import annotations

from dataclasses import dataclass

TARGET = "!!"


@dataclass(frozen=True)
class FixCase:
    id: str
    library: str
    old_api: str
    new_api: str
    note: str
    code: str
    tests: str
    solution: str
    hard: bool = False


def unpack(case: FixCase) -> tuple[str, int]:
    """The code without the marker, and the 1-indexed flagged line."""
    lines = case.code.strip("\n").splitlines()
    target = next(i for i, line in enumerate(lines) if line.startswith(TARGET))
    lines[target] = lines[target][len(TARGET) :]
    return "\n".join(lines) + "\n", target + 1


def _c(text: str) -> str:
    return text.strip("\n") + "\n"


CASES: list[FixCase] = [
    # ------------------------------------------------------------------ pandas
    FixCase(
        "df_append_row", "pandas", "pandas.DataFrame.append", "pandas.concat",
        "DataFrame.append was removed in pandas 2.0; use pd.concat.",
        _c(r'''
import pandas as pd


def add_row(df, name, score):
!!    return df.append({"name": name, "score": score}, ignore_index=True)


scores = pd.DataFrame({"name": ["a"], "score": [1]})
scores = add_row(scores, "b", 2)
'''),
        _c(r'''
assert list(scores["name"]) == ["a", "b"]
assert list(scores["score"]) == [1, 2]
'''),
        _c(r'''
import pandas as pd


def add_row(df, name, score):
    return pd.concat([df, pd.DataFrame([{"name": name, "score": score}])], ignore_index=True)


scores = pd.DataFrame({"name": ["a"], "score": [1]})
scores = add_row(scores, "b", 2)
'''),
    ),
    FixCase(
        "df_append_loop", "pandas", "pandas.DataFrame.append", "pandas.concat",
        "DataFrame.append was removed in pandas 2.0; use pd.concat.",
        _c(r'''
import pandas as pd


def build(rows):
    out = pd.DataFrame(columns=["x", "y"])
    for x, y in rows:
!!        out = out.append({"x": x, "y": y}, ignore_index=True)
    return out


result = build([(1, 2), (3, 4), (5, 6)])
'''),
        _c(r'''
assert len(result) == 3
assert result["x"].tolist() == [1, 3, 5]
assert result["y"].sum() == 12
'''),
        _c(r'''
import pandas as pd


def build(rows):
    return pd.DataFrame(list(rows), columns=["x", "y"])


result = build([(1, 2), (3, 4), (5, 6)])
'''),
    ),
    FixCase(
        "df_append_frame", "pandas", "pandas.DataFrame.append", "pandas.concat",
        "DataFrame.append was removed in pandas 2.0; use pd.concat.",
        _c(r'''
import pandas as pd

a = pd.DataFrame({"k": [1, 2]})
b = pd.DataFrame({"k": [3]})
!!both = a.append(b, ignore_index=True)
'''),
        _c(r'''
assert both["k"].tolist() == [1, 2, 3]
assert list(both.index) == [0, 1, 2]
'''),
        _c(r'''
import pandas as pd

a = pd.DataFrame({"k": [1, 2]})
b = pd.DataFrame({"k": [3]})
both = pd.concat([a, b], ignore_index=True)
'''),
    ),
    FixCase(
        "df_applymap_round", "pandas", "pandas.DataFrame.applymap", "pandas.DataFrame.map",
        "DataFrame.applymap was renamed to DataFrame.map in pandas 2.1 and removed in 3.0.",
        _c(r'''
import pandas as pd

prices = pd.DataFrame({"a": [1.234, 2.345], "b": [3.456, 4.567]})
!!rounded = prices.applymap(lambda v: round(v, 1))
'''),
        _c(r'''
assert rounded["a"].tolist() == [1.2, 2.3]
assert rounded["b"].tolist() == [3.5, 4.6]
'''),
        _c(r'''
import pandas as pd

prices = pd.DataFrame({"a": [1.234, 2.345], "b": [3.456, 4.567]})
rounded = prices.map(lambda v: round(v, 1))
'''),
    ),
    FixCase(
        "df_applymap_func", "pandas", "pandas.DataFrame.applymap", "pandas.DataFrame.map",
        "DataFrame.applymap was renamed to DataFrame.map in pandas 2.1 and removed in 3.0.",
        _c(r'''
import pandas as pd


def to_labels(df):
!!    return df.applymap(lambda v: f"#{v}")


labels = to_labels(pd.DataFrame({"x": [1, 2], "y": [3, 4]}))
'''),
        _c(r'''
assert labels.loc[0, "x"] == "#1"
assert labels["y"].tolist() == ["#3", "#4"]
'''),
        _c(r'''
import pandas as pd


def to_labels(df):
    return df.map(lambda v: f"#{v}")


labels = to_labels(pd.DataFrame({"x": [1, 2], "y": [3, 4]}))
'''),
    ),
    FixCase(
        "df_iteritems", "pandas", "pandas.DataFrame.iteritems", "pandas.DataFrame.items",
        "DataFrame.iteritems was removed in pandas 2.0; use DataFrame.items.",
        _c(r'''
import pandas as pd

df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
totals = {}
!!for name, col in df.iteritems():
    totals[name] = int(col.sum())
'''),
        _c(r'''
assert totals == {"a": 3, "b": 7}
'''),
        _c(r'''
import pandas as pd

df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
totals = {}
for name, col in df.items():
    totals[name] = int(col.sum())
'''),
    ),
    FixCase(
        "series_iteritems", "pandas", "pandas.Series.iteritems", "pandas.Series.items",
        "Series.iteritems was removed in pandas 2.0; use Series.items.",
        _c(r'''
import pandas as pd

s = pd.Series([10, 20, 30], index=["x", "y", "z"])
!!pairs = [(k, v) for k, v in s.iteritems()]
'''),
        _c(r'''
assert pairs == [("x", 10), ("y", 20), ("z", 30)]
'''),
        _c(r'''
import pandas as pd

s = pd.Series([10, 20, 30], index=["x", "y", "z"])
pairs = [(k, v) for k, v in s.items()]
'''),
    ),
    FixCase(
        "df_pad", "pandas", "pandas.DataFrame.pad", "pandas.DataFrame.ffill",
        "DataFrame.pad was deprecated in pandas 2.0 and removed in 3.0; use DataFrame.ffill.",
        _c(r'''
import numpy as np
import pandas as pd

df = pd.DataFrame({"t": [1.0, np.nan, np.nan, 4.0]})
!!filled = df.pad()
'''),
        _c(r'''
assert filled["t"].tolist() == [1.0, 1.0, 1.0, 4.0]
'''),
        _c(r'''
import numpy as np
import pandas as pd

df = pd.DataFrame({"t": [1.0, np.nan, np.nan, 4.0]})
filled = df.ffill()
'''),
    ),
    FixCase(
        "series_pad_limit", "pandas", "pandas.Series.pad", "pandas.Series.ffill",
        "Series.pad was deprecated in pandas 2.0 and removed in 3.0; use Series.ffill.",
        _c(r'''
import pandas as pd

s = pd.Series([1.0, None, None, 4.0])
!!s2 = s.pad(limit=1)
'''),
        _c(r'''
import math

vals = s2.tolist()
assert vals[0] == 1.0 and vals[1] == 1.0 and math.isnan(vals[2]) and vals[3] == 4.0
'''),
        _c(r'''
import pandas as pd

s = pd.Series([1.0, None, None, 4.0])
s2 = s.ffill(limit=1)
'''),
    ),
    FixCase(
        "df_first_offset", "pandas", "pandas.DataFrame.first", "pandas.DataFrame.loc",
        "DataFrame.first(offset) was deprecated in pandas 2.1 and removed in 3.0; "
        "select the rows by index with .loc or a boolean mask.",
        _c(r'''
import pandas as pd

idx = pd.date_range("2024-01-01", periods=10, freq="D")
ts = pd.DataFrame({"v": range(10)}, index=idx)
!!first_three = ts.first("3D")
'''),
        _c(r'''
assert first_three["v"].tolist() == [0, 1, 2]
'''),
        _c(r'''
import pandas as pd

idx = pd.date_range("2024-01-01", periods=10, freq="D")
ts = pd.DataFrame({"v": range(10)}, index=idx)
first_three = ts[ts.index < ts.index[0] + pd.Timedelta(days=3)]
'''),
        hard=True,
    ),
    FixCase(
        "df_last_offset", "pandas", "pandas.DataFrame.last", "pandas.DataFrame.loc",
        "DataFrame.last(offset) was deprecated in pandas 2.1 and removed in 3.0; "
        "select the rows by index with .loc or a boolean mask.",
        _c(r'''
import pandas as pd

idx = pd.date_range("2024-01-01", periods=10, freq="D")
ts = pd.DataFrame({"v": range(10)}, index=idx)
!!last_two = ts.last("2D")
'''),
        _c(r'''
assert last_two["v"].tolist() == [8, 9]
'''),
        _c(r'''
import pandas as pd

idx = pd.date_range("2024-01-01", periods=10, freq="D")
ts = pd.DataFrame({"v": range(10)}, index=idx)
last_two = ts[ts.index > ts.index[-1] - pd.Timedelta(days=2)]
'''),
        hard=True,
    ),
    FixCase(
        "df_swapaxes", "pandas", "pandas.DataFrame.swapaxes", "pandas.DataFrame.transpose",
        "DataFrame.swapaxes was deprecated in pandas 2.1 and removed in 3.0; use transpose.",
        _c(r'''
import pandas as pd

df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
!!flipped = df.swapaxes(0, 1)
'''),
        _c(r'''
assert flipped.loc["a"].tolist() == [1, 2]
assert list(flipped.columns) == [0, 1]
'''),
        _c(r'''
import pandas as pd

df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
flipped = df.transpose()
'''),
    ),
    FixCase(
        "df_select_cols", "pandas", "pandas.DataFrame.select", "pandas.DataFrame.loc",
        "DataFrame.select(crit, axis) was removed in pandas 1.0; use .loc with a list of labels.",
        _c(r'''
import pandas as pd

df = pd.DataFrame({"apple": [1], "banana": [2], "avocado": [3]})
!!a_cols = df.select(lambda c: c.startswith("a"), axis=1)
'''),
        _c(r'''
assert list(a_cols.columns) == ["apple", "avocado"]
'''),
        _c(r'''
import pandas as pd

df = pd.DataFrame({"apple": [1], "banana": [2], "avocado": [3]})
a_cols = df.loc[:, [c for c in df.columns if c.startswith("a")]]
'''),
        hard=True,
    ),
    FixCase(
        "read_csv_bad_lines", "pandas", "pandas.read_csv.error_bad_lines",
        "pandas.read_csv.on_bad_lines",
        "read_csv(error_bad_lines=...) was removed in pandas 2.0; use on_bad_lines.",
        _c(r'''
import io

import pandas as pd

raw = "a,b\n1,2\n3,4,5\n6,7\n"
!!df = pd.read_csv(io.StringIO(raw), error_bad_lines=False)
'''),
        _c(r'''
assert df["a"].tolist() == [1, 6]
assert len(df) == 2
'''),
        _c(r'''
import io

import pandas as pd

raw = "a,b\n1,2\n3,4,5\n6,7\n"
df = pd.read_csv(io.StringIO(raw), on_bad_lines="skip")
'''),
    ),
    FixCase(
        "read_csv_bad_lines_quiet", "pandas", "pandas.read_csv.error_bad_lines",
        "pandas.read_csv.on_bad_lines",
        "read_csv(error_bad_lines=..., warn_bad_lines=...) were removed in pandas 2.0; "
        "use on_bad_lines.",
        _c(r'''
import io

import pandas as pd


def load(text):
!!    return pd.read_csv(io.StringIO(text), error_bad_lines=False, warn_bad_lines=False)


df = load("id,val\n1,a\n2,b,extra\n3,c\n")
'''),
        _c(r'''
assert df["id"].tolist() == [1, 3]
assert df["val"].tolist() == ["a", "c"]
'''),
        _c(r'''
import io

import pandas as pd


def load(text):
    return pd.read_csv(io.StringIO(text), on_bad_lines="skip")


df = load("id,val\n1,a\n2,b,extra\n3,c\n")
'''),
    ),
    # ------------------------------------------------------------------- numpy
    FixCase(
        "np_float_dtype", "numpy", "numpy.float", "float",
        "The np.float alias was removed in NumPy 1.24; use float or np.float64.",
        _c(r'''
import numpy as np

!!x = np.zeros(3, dtype=np.float)
'''),
        _c(r'''
assert x.dtype == np.float64
assert x.sum() == 0
'''),
        _c(r'''
import numpy as np

x = np.zeros(3, dtype=float)
'''),
    ),
    FixCase(
        "np_float_isinstance", "numpy", "numpy.float", "float",
        "The np.float alias was removed in NumPy 1.24; it was the builtin float.",
        _c(r'''
import numpy as np


def is_number(v):
!!    return isinstance(v, (int, np.float))
'''),
        _c(r'''
assert is_number(3)
assert is_number(2.5)
assert not is_number("x")
'''),
        _c(r'''
import numpy as np


def is_number(v):
    return isinstance(v, (int, float))
'''),
    ),
    FixCase(
        "np_int_astype", "numpy", "numpy.int", "int",
        "The np.int alias was removed in NumPy 1.24; use int or np.int64.",
        _c(r'''
import numpy as np


def to_ints(values):
!!    return np.array(values).astype(np.int)


out = to_ints([1.7, 2.2, 3.9])
'''),
        _c(r'''
assert out.tolist() == [1, 2, 3]
assert out.dtype.kind == "i"
'''),
        _c(r'''
import numpy as np


def to_ints(values):
    return np.array(values).astype(int)


out = to_ints([1.7, 2.2, 3.9])
'''),
    ),
    FixCase(
        "np_alltrue", "numpy", "numpy.alltrue", "numpy.all",
        "np.alltrue was deprecated in NumPy 1.25 and removed in 2.0; use np.all.",
        _c(r'''
import numpy as np

mask = np.array([True, True, False])
!!ok = np.alltrue(mask[:2])
'''),
        _c(r'''
assert bool(ok) is True
'''),
        _c(r'''
import numpy as np

mask = np.array([True, True, False])
ok = np.all(mask[:2])
'''),
    ),
    FixCase(
        "np_alltrue_axis", "numpy", "numpy.alltrue", "numpy.all",
        "np.alltrue was deprecated in NumPy 1.25 and removed in 2.0; use np.all.",
        _c(r'''
import numpy as np

grid = np.array([[1, 1], [0, 1]])
!!cols = np.alltrue(grid > 0, axis=0)
'''),
        _c(r'''
assert cols.tolist() == [False, True]
'''),
        _c(r'''
import numpy as np

grid = np.array([[1, 1], [0, 1]])
cols = np.all(grid > 0, axis=0)
'''),
    ),
    FixCase(
        "np_cumproduct", "numpy", "numpy.cumproduct", "numpy.cumprod",
        "np.cumproduct was deprecated in NumPy 1.25 and removed in 2.0; use np.cumprod.",
        _c(r'''
import numpy as np

!!running = np.cumproduct([1, 2, 3, 4])
'''),
        _c(r'''
assert running.tolist() == [1, 2, 6, 24]
'''),
        _c(r'''
import numpy as np

running = np.cumprod([1, 2, 3, 4])
'''),
    ),
    FixCase(
        "np_product", "numpy", "numpy.product", "numpy.prod",
        "np.product was deprecated in NumPy 1.25 and removed in 2.0; use np.prod.",
        _c(r'''
import numpy as np


def volume(dims):
!!    return int(np.product(dims))
'''),
        _c(r'''
assert volume([2, 3, 4]) == 24
assert volume([5]) == 5
'''),
        _c(r'''
import numpy as np


def volume(dims):
    return int(np.prod(dims))
'''),
    ),
    FixCase(
        "np_product_axis", "numpy", "numpy.product", "numpy.prod",
        "np.product was deprecated in NumPy 1.25 and removed in 2.0; use np.prod.",
        _c(r'''
import numpy as np

m = np.arange(1, 7).reshape(2, 3)
!!rows = np.product(m, axis=1)
'''),
        _c(r'''
assert rows.tolist() == [6, 120]
'''),
        _c(r'''
import numpy as np

m = np.arange(1, 7).reshape(2, 3)
rows = np.prod(m, axis=1)
'''),
    ),
    # ------------------------------------------------------------ scikit-learn
    FixCase(
        "sk_jaccard_multilabel", "scikit-learn", "sklearn.metrics.jaccard_similarity_score",
        "sklearn.metrics.jaccard_score",
        "jaccard_similarity_score was removed in scikit-learn 0.23; use jaccard_score.",
        _c(r'''
import numpy as np
from sklearn.metrics import jaccard_similarity_score

y_true = np.array([[0, 1, 1], [1, 1, 0]])
y_pred = np.array([[1, 1, 1], [1, 0, 0]])
!!score = jaccard_similarity_score(y_true, y_pred)
'''),
        _c(r'''
assert abs(score - 7 / 12) < 1e-9
'''),
        _c(r'''
import numpy as np
from sklearn.metrics import jaccard_score

y_true = np.array([[0, 1, 1], [1, 1, 0]])
y_pred = np.array([[1, 1, 1], [1, 0, 0]])
score = jaccard_score(y_true, y_pred, average="samples")
'''),
        hard=True,
    ),
    FixCase(
        "sk_imputer_mean", "scikit-learn", "sklearn.preprocessing.Imputer",
        "sklearn.impute.SimpleImputer",
        "preprocessing.Imputer was removed in scikit-learn 0.22; use impute.SimpleImputer.",
        _c(r'''
import numpy as np
from sklearn.preprocessing import Imputer

X = np.array([[1.0, np.nan], [3.0, 4.0], [np.nan, 8.0]])
!!imp = Imputer(strategy="mean")
X_filled = imp.fit_transform(X)
'''),
        _c(r'''
assert X_filled.tolist() == [[1.0, 6.0], [3.0, 4.0], [2.0, 8.0]]
'''),
        _c(r'''
import numpy as np
from sklearn.impute import SimpleImputer

X = np.array([[1.0, np.nan], [3.0, 4.0], [np.nan, 8.0]])
imp = SimpleImputer(strategy="mean")
X_filled = imp.fit_transform(X)
'''),
    ),
    FixCase(
        "sk_imputer_median_args", "scikit-learn", "sklearn.preprocessing.Imputer",
        "sklearn.impute.SimpleImputer",
        "preprocessing.Imputer was removed in scikit-learn 0.22; use impute.SimpleImputer "
        "(it has no axis argument and expects missing_values=np.nan).",
        _c(r'''
import numpy as np
from sklearn.preprocessing import Imputer

X = np.array([[1.0, np.nan], [5.0, 2.0], [3.0, 6.0], [np.nan, 4.0]])
!!imp = Imputer(missing_values="NaN", strategy="median", axis=0)
X_filled = imp.fit_transform(X)
'''),
        _c(r'''
assert X_filled.tolist() == [[1.0, 4.0], [5.0, 2.0], [3.0, 6.0], [3.0, 4.0]]
'''),
        _c(r'''
import numpy as np
from sklearn.impute import SimpleImputer

X = np.array([[1.0, np.nan], [5.0, 2.0], [3.0, 6.0], [np.nan, 4.0]])
imp = SimpleImputer(missing_values=np.nan, strategy="median")
X_filled = imp.fit_transform(X)
'''),
        hard=True,
    ),
    FixCase(
        "sk_gmm", "scikit-learn", "sklearn.mixture.GMM", "sklearn.mixture.GaussianMixture",
        "mixture.GMM was removed in scikit-learn 0.20; use mixture.GaussianMixture.",
        _c(r'''
import numpy as np
from sklearn.mixture import GMM

X = np.array([[0.0], [0.1], [0.2], [10.0], [10.1], [10.2]])
!!model = GMM(n_components=2, random_state=0)
model.fit(X)
labels = model.predict(X)
'''),
        _c(r'''
assert len(set(labels[:3])) == 1 and len(set(labels[3:])) == 1
assert labels[0] != labels[3]
'''),
        _c(r'''
import numpy as np
from sklearn.mixture import GaussianMixture

X = np.array([[0.0], [0.1], [0.2], [10.0], [10.1], [10.2]])
model = GaussianMixture(n_components=2, random_state=0)
model.fit(X)
labels = model.predict(X)
'''),
    ),
    # ------------------------------------------------------------------- torch
    FixCase(
        "torch_eig", "torch", "torch.eig", "torch.linalg.eig",
        "torch.eig was deprecated in torch 1.9 and later removed; use torch.linalg.eig "
        "(it returns complex eigenvalues instead of an (n, 2) real tensor).",
        _c(r'''
import torch

a = torch.tensor([[2.0, 0.0], [0.0, 3.0]])
!!vals, _ = torch.eig(a)
eigs = sorted(vals[:, 0].tolist())
'''),
        _c(r'''
assert eigs == [2.0, 3.0]
'''),
        _c(r'''
import torch

a = torch.tensor([[2.0, 0.0], [0.0, 3.0]])
vals, _ = torch.linalg.eig(a)
eigs = sorted(vals.real.tolist())
'''),
        hard=True,
    ),
    FixCase(
        "torch_symeig", "torch", "torch.symeig", "torch.linalg.eigh",
        "torch.symeig was deprecated in torch 1.9 and later removed; use torch.linalg.eigh.",
        _c(r'''
import torch

a = torch.tensor([[2.0, 1.0], [1.0, 2.0]])
!!vals, vecs = torch.symeig(a, eigenvectors=True)
'''),
        _c(r'''
assert torch.allclose(vals, torch.tensor([1.0, 3.0]))
assert vecs.shape == (2, 2)
'''),
        _c(r'''
import torch

a = torch.tensor([[2.0, 1.0], [1.0, 2.0]])
vals, vecs = torch.linalg.eigh(a)
'''),
    ),
    FixCase(
        "torch_solve", "torch", "torch.solve", "torch.linalg.solve",
        "torch.solve(B, A) was deprecated in torch 1.9 and later removed; use "
        "torch.linalg.solve(A, B) (note the argument order).",
        _c(r'''
import torch

A = torch.tensor([[3.0, 1.0], [1.0, 2.0]])
B = torch.tensor([[9.0], [8.0]])
!!x, _ = torch.solve(B, A)
'''),
        _c(r'''
assert torch.allclose(x, torch.tensor([[2.0], [3.0]]))
'''),
        _c(r'''
import torch

A = torch.tensor([[3.0, 1.0], [1.0, 2.0]])
B = torch.tensor([[9.0], [8.0]])
x = torch.linalg.solve(A, B)
'''),
        hard=True,
    ),
    FixCase(
        "torch_lstsq", "torch", "torch.lstsq", "torch.linalg.lstsq",
        "torch.lstsq(B, A) was deprecated in torch 1.9 and later removed; use "
        "torch.linalg.lstsq(A, B).solution (note the argument order).",
        _c(r'''
import torch

A = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
B = torch.tensor([[1.0], [2.0], [3.0]])
!!sol, _ = torch.lstsq(B, A)
coef = sol[: A.shape[1]]
'''),
        _c(r'''
assert torch.allclose(coef, torch.tensor([[1.0], [2.0]]), atol=1e-5)
'''),
        _c(r'''
import torch

A = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
B = torch.tensor([[1.0], [2.0], [3.0]])
coef = torch.linalg.lstsq(A, B).solution[: A.shape[1]]
'''),
        hard=True,
    ),
    FixCase(
        "torch_matrix_rank", "torch", "torch.matrix_rank", "torch.linalg.matrix_rank",
        "torch.matrix_rank was deprecated in torch 1.9 and later removed; "
        "use torch.linalg.matrix_rank.",
        _c(r'''
import torch

m = torch.tensor([[1.0, 2.0], [2.0, 4.0]])
!!r = torch.matrix_rank(m)
'''),
        _c(r'''
assert int(r) == 1
'''),
        _c(r'''
import torch

m = torch.tensor([[1.0, 2.0], [2.0, 4.0]])
r = torch.linalg.matrix_rank(m)
'''),
    ),
    FixCase(
        "torch_chain_matmul", "torch", "torch.chain_matmul", "torch.linalg.multi_dot",
        "torch.chain_matmul is deprecated; use torch.linalg.multi_dot (takes a list).",
        _c(r'''
import torch

a = torch.ones(2, 3)
b = torch.ones(3, 4)
c = torch.ones(4, 1)
!!out = torch.chain_matmul(a, b, c)
'''),
        _c(r'''
assert out.shape == (2, 1)
assert torch.allclose(out, torch.full((2, 1), 12.0))
'''),
        _c(r'''
import torch

a = torch.ones(2, 3)
b = torch.ones(3, 4)
c = torch.ones(4, 1)
out = torch.linalg.multi_dot([a, b, c])
'''),
    ),
    FixCase(
        "torch_cholesky", "torch", "torch.cholesky", "torch.linalg.cholesky",
        "torch.cholesky is deprecated; use torch.linalg.cholesky.",
        _c(r'''
import torch

a = torch.tensor([[4.0, 2.0], [2.0, 3.0]])
!!L = torch.cholesky(a)
'''),
        _c(r'''
assert torch.allclose(L @ L.T, a)
assert L[0, 1] == 0
'''),
        _c(r'''
import torch

a = torch.tensor([[4.0, 2.0], [2.0, 3.0]])
L = torch.linalg.cholesky(a)
'''),
    ),
    FixCase(
        "torch_qr", "torch", "torch.qr", "torch.linalg.qr",
        "torch.qr is deprecated; use torch.linalg.qr.",
        _c(r'''
import torch

a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
!!q, r = torch.qr(a)
'''),
        _c(r'''
assert torch.allclose(q @ r, a, atol=1e-5)
'''),
        _c(r'''
import torch

a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
q, r = torch.linalg.qr(a)
'''),
    ),
    FixCase(
        "torch_svd", "torch", "torch.svd", "torch.linalg.svd",
        "torch.svd is deprecated; use torch.linalg.svd (it returns Vh, the transpose of V).",
        _c(r'''
import torch

a = torch.tensor([[3.0, 0.0], [0.0, 1.0]])
!!u, s, v = torch.svd(a)
recon = u @ torch.diag(s) @ v.T
'''),
        _c(r'''
assert torch.allclose(recon, a, atol=1e-5)
assert torch.allclose(s, torch.tensor([3.0, 1.0]))
'''),
        _c(r'''
import torch

a = torch.tensor([[3.0, 0.0], [0.0, 1.0]])
u, s, vh = torch.linalg.svd(a)
recon = u @ torch.diag(s) @ vh
'''),
        hard=True,
    ),
    FixCase(
        "torch_norm", "torch", "torch.norm", "torch.linalg.norm",
        "torch.norm is deprecated; use torch.linalg.norm (or vector_norm / matrix_norm).",
        _c(r'''
import torch

v = torch.tensor([3.0, 4.0])
!!n = torch.norm(v)
'''),
        _c(r'''
assert float(n) == 5.0
'''),
        _c(r'''
import torch

v = torch.tensor([3.0, 4.0])
n = torch.linalg.norm(v)
'''),
    ),
    FixCase(
        "torch_triangular_solve", "torch", "torch.triangular_solve",
        "torch.linalg.solve_triangular",
        "torch.triangular_solve(b, A) is deprecated; use torch.linalg.solve_triangular(A, b, "
        "upper=...) (note the argument order; it returns only the solution).",
        _c(r'''
import torch

A = torch.tensor([[2.0, 1.0], [0.0, 4.0]])
b = torch.tensor([[5.0], [8.0]])
!!x, _ = torch.triangular_solve(b, A, upper=True)
'''),
        _c(r'''
assert torch.allclose(x, torch.tensor([[1.5], [2.0]]))
'''),
        _c(r'''
import torch

A = torch.tensor([[2.0, 1.0], [0.0, 4.0]])
b = torch.tensor([[5.0], [8.0]])
x = torch.linalg.solve_triangular(A, b, upper=True)
'''),
        hard=True,
    ),
    FixCase(
        "torch_lu", "torch", "torch.lu", "torch.linalg.lu_factor",
        "torch.lu and torch.lu_solve are deprecated; use torch.linalg.lu_factor and "
        "torch.linalg.lu_solve(LU, pivots, B) (note the argument order).",
        _c(r'''
import torch

A = torch.tensor([[4.0, 3.0], [6.0, 3.0]])
b = torch.tensor([[10.0], [12.0]])
!!LU, piv = torch.lu(A)
x = torch.lu_solve(b, LU, piv)
'''),
        _c(r'''
assert torch.allclose(x, torch.tensor([[1.0], [2.0]]), atol=1e-5)
'''),
        _c(r'''
import torch

A = torch.tensor([[4.0, 3.0], [6.0, 3.0]])
b = torch.tensor([[10.0], [12.0]])
LU, piv = torch.linalg.lu_factor(A)
x = torch.linalg.lu_solve(LU, piv, b)
'''),
        hard=True,
    ),
    FixCase(
        "torch_upsample", "torch", "torch.nn.functional.upsample",
        "torch.nn.functional.interpolate",
        "F.upsample is deprecated; use F.interpolate.",
        _c(r'''
import torch
import torch.nn.functional as F

x = torch.arange(4.0).reshape(1, 1, 2, 2)
!!y = F.upsample(x, scale_factor=2, mode="nearest")
'''),
        _c(r'''
assert y.shape == (1, 1, 4, 4)
assert y[0, 0, 0, :].tolist() == [0.0, 0.0, 1.0, 1.0]
'''),
        _c(r'''
import torch
import torch.nn.functional as F

x = torch.arange(4.0).reshape(1, 1, 2, 2)
y = F.interpolate(x, scale_factor=2, mode="nearest")
'''),
    ),
    FixCase(
        "torch_upsample_bilinear", "torch", "torch.nn.functional.upsample_bilinear",
        "torch.nn.functional.interpolate",
        "F.upsample_bilinear is deprecated; use F.interpolate(..., mode='bilinear', "
        "align_corners=True) to keep the same output.",
        _c(r'''
import torch
import torch.nn.functional as F

x = torch.arange(4.0).reshape(1, 1, 2, 2)
!!y = F.upsample_bilinear(x, scale_factor=2)
'''),
        _c(r'''
assert y.shape == (1, 1, 4, 4)
assert torch.allclose(y[0, 0, 0], torch.tensor([0.0, 1 / 3, 2 / 3, 1.0]), atol=1e-5)
'''),
        _c(r'''
import torch
import torch.nn.functional as F

x = torch.arange(4.0).reshape(1, 1, 2, 2)
y = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=True)
'''),
        hard=True,
    ),
    FixCase(
        "torch_upsample_nearest", "torch", "torch.nn.functional.upsample_nearest",
        "torch.nn.functional.interpolate",
        "F.upsample_nearest is deprecated; use F.interpolate(..., mode='nearest').",
        _c(r'''
import torch
import torch.nn.functional as F

x = torch.arange(4.0).reshape(1, 1, 2, 2)
!!y = F.upsample_nearest(x, scale_factor=2)
'''),
        _c(r'''
assert y.shape == (1, 1, 4, 4)
assert y[0, 0, 3, :].tolist() == [2.0, 2.0, 3.0, 3.0]
'''),
        _c(r'''
import torch
import torch.nn.functional as F

x = torch.arange(4.0).reshape(1, 1, 2, 2)
y = F.interpolate(x, scale_factor=2, mode="nearest")
'''),
    ),
    FixCase(
        "torch_weight_norm", "torch", "torch.nn.utils.weight_norm",
        "torch.nn.utils.parametrizations.weight_norm",
        "torch.nn.utils.weight_norm is deprecated; use "
        "torch.nn.utils.parametrizations.weight_norm.",
        _c(r'''
import torch
import torch.nn as nn
from torch.nn.utils import weight_norm

!!layer = weight_norm(nn.Linear(3, 2))
out = layer(torch.ones(1, 3))
'''),
        _c(r'''
assert out.shape == (1, 2)
'''),
        _c(r'''
import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import weight_norm

layer = weight_norm(nn.Linear(3, 2))
out = layer(torch.ones(1, 3))
'''),
    ),
    FixCase(
        "torch_assert_allclose", "torch", "torch.testing.assert_allclose",
        "torch.testing.assert_close",
        "torch.testing.assert_allclose is deprecated; use torch.testing.assert_close.",
        _c(r'''
import torch

a = torch.tensor([1.0, 2.0])
b = a + 1e-7
!!torch.testing.assert_allclose(a, b)
checked = True
'''),
        _c(r'''
assert checked
'''),
        _c(r'''
import torch

a = torch.tensor([1.0, 2.0])
b = a + 1e-7
torch.testing.assert_close(a, b)
checked = True
'''),
    ),
    FixCase(
        "torch_functional_call", "torch", "torch.nn.utils.stateless.functional_call",
        "torch.func.functional_call",
        "torch.nn.utils.stateless.functional_call is deprecated; use torch.func.functional_call.",
        _c(r'''
import torch
import torch.nn as nn
from torch.nn.utils.stateless import functional_call

model = nn.Linear(2, 1, bias=False)
params = {"weight": torch.tensor([[1.0, 2.0]])}
!!out = functional_call(model, params, (torch.tensor([[3.0, 4.0]]),))
'''),
        _c(r'''
assert float(out) == 11.0
'''),
        _c(r'''
import torch
import torch.nn as nn
from torch.func import functional_call

model = nn.Linear(2, 1, bias=False)
params = {"weight": torch.tensor([[1.0, 2.0]])}
out = functional_call(model, params, (torch.tensor([[3.0, 4.0]]),))
'''),
    ),
    FixCase(
        "torch_module_backward_hook", "torch",
        "torch.nn.modules.module.register_module_backward_hook",
        "torch.nn.modules.module.register_module_full_backward_hook",
        "register_module_backward_hook is deprecated; use register_module_full_backward_hook.",
        _c(r'''
import torch
import torch.nn as nn
from torch.nn.modules.module import register_module_backward_hook

calls = []
!!handle = register_module_backward_hook(lambda m, gi, go: calls.append(type(m).__name__))
lin = nn.Linear(2, 1)
lin(torch.ones(1, 2, requires_grad=True)).sum().backward()
handle.remove()
'''),
        _c(r'''
assert "Linear" in calls
'''),
        _c(r'''
import torch
import torch.nn as nn
from torch.nn.modules.module import register_module_full_backward_hook

calls = []
handle = register_module_full_backward_hook(lambda m, gi, go: calls.append(type(m).__name__))
lin = nn.Linear(2, 1)
lin(torch.ones(1, 2, requires_grad=True)).sum().backward()
handle.remove()
'''),
    ),
]  # fmt: skip
