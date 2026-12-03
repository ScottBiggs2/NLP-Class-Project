Here is how to combine two frames:

```python
import pandas as pd

df = pd.DataFrame({"a": [1]})
df = df.append({"a": 2}, ignore_index=True)
```

And a shell step:

```bash
pip install pandas
```

An untagged block:

```
x = 1
```
