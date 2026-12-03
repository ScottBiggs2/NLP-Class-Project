"""Self-contained version of sample_old.py: runs end to end on old library versions."""

import io

import numpy as np
import pandas as pd
from sklearn.datasets import load_boston

df = pd.DataFrame({"a": [1, 2]})
df = df.append({"a": 3}, ignore_index=True)
x = np.zeros(3, dtype=np.float)
data = pd.read_csv(io.StringIO("a,b\n1,2\n"), error_bad_lines=False)
boston = load_boston()
print("ok")
