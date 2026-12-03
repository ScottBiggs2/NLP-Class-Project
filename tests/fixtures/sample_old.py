import numpy as np
import pandas as pd
from sklearn.datasets import load_boston

df = pd.DataFrame({"a": [1, 2]})
df = df.append({"a": 3}, ignore_index=True)
x = np.zeros(3, dtype=np.float)
data = pd.read_csv("f.csv", error_bad_lines=False)
boston = load_boston()
items = []
items.append(1)  # list.append must NOT be flagged
