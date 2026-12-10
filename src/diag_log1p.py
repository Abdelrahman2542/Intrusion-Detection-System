# Diagnostic only: does np.log1p on the numeric columns (before MinMax) help K-means Stage 1?
# Does NOT touch models/ and does NOT use the test set: everything is measured on validation.
# Run from the project root:  .venv\Scripts\python.exe src\diag_log1p.py
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, MinMaxScaler

ROOT = Path(__file__).resolve().parents[1]

# Same data, Backdoor removal and validation split as train_standin.py
train = pd.read_csv(ROOT / "data/UNSW_NB15_training-set.csv")
train = train[train["attack_cat"] != "Backdoor"]
train, val = train_test_split(train, test_size=0.15, stratify=train["attack_cat"], random_state=42)

drop_cols = ["id", "attack_cat", "label"]
cat_cols = ["proto", "service", "state"]
num_cols = [c for c in train.columns if c not in drop_cols + cat_cols]
assert (train[num_cols] >= 0).all().all(), "log1p needs non-negative values"


def make_preprocessor(use_log):
    # log1p(x) = log(1 + x): shrinks huge values (bytes, rate, load) so they don't all end up near 0 after MinMax
    num_steps = [FunctionTransformer(np.log1p), MinMaxScaler()] if use_log else [MinMaxScaler()]
    return ColumnTransformer([
        ("drop", "drop", drop_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ("num", make_pipeline(*num_steps), num_cols),
    ])


is_normal = val["label"].values == 0
for name, use_log in [("current (MinMax)", False), ("log1p + MinMax", True)]:
    pre = make_preprocessor(use_log).fit(train)
    X_train = pre.transform(train)
    X_val = pre.transform(val)

    kmeans = KMeans(n_clusters=5, n_init=10, random_state=42)
    kmeans.fit(X_train[train["label"].values == 0])            # normal traffic only

    dist = kmeans.transform(X_val).min(axis=1)                  # distance to nearest centroid
    cutoff = np.percentile(dist[is_normal], 95)                 # same 95th-percentile rule
    flagged = dist > cutoff

    print(f"\n{name}")
    print(f"  detection rate (val attacks flagged):   {100 * flagged[~is_normal].mean():.1f} %")
    print(f"  false alarm rate (val normals flagged): {100 * flagged[is_normal].mean():.1f} %")
    print("  detection rate per attack type (%):")
    per_type = pd.Series(flagged[~is_normal], index=val["attack_cat"].values[~is_normal])
    print((100 * per_type.groupby(level=0).mean()).round(1).to_string())
