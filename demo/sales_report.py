"""Demo: a small analytics script written the way an older AI assistant might write it.

Save the file to see the Outdated Checker squiggles, then Ctrl+. -> "Fix with Qwen" on a line.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.preprocessing import Imputer


def load_sales(rows):
    df = pd.DataFrame(columns=["region", "amount"])
    for region, amount in rows:
        df = df.append({"region": region, "amount": amount}, ignore_index=True)
    return df


def column_report(df):
    report = {}
    for name, column in df.iteritems():
        report[name] = column.nunique()
    return report


def format_table(df):
    return df.applymap(lambda v: f"{v:.2f}" if isinstance(v, float) else v)


def growth_factor(rates):
    return np.product(1 + np.asarray(rates))


def all_positive(values):
    return np.alltrue(np.asarray(values) > 0)


def fill_missing(X):
    return Imputer(strategy="mean").fit_transform(X)


def fit_trend(A, b):
    solution, _ = torch.solve(b, A)
    return solution


def principal_axes(cov):
    eigenvalues, eigenvectors = torch.symeig(cov, eigenvectors=True)
    return eigenvalues, eigenvectors


def vector_size(v):
    return torch.norm(v)


def upscale(image):
    return F.upsample(image, scale_factor=2, mode="nearest")
