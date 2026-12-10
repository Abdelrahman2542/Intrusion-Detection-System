# Step 2: train the STAND-IN models (K-means for Stage 1, Random Forest for Stage 2)
# and save them in the handoff format. Teammates' real models will replace these files.
# Run from the project root:  .venv\Scripts\python.exe src\train_standin.py --overwrite
from pathlib import Path
import argparse
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]

# Regeneration replaces the active prototype, so it must be explicitly requested.
parser = argparse.ArgumentParser(description="Regenerate temporary models; not final team training.")
parser.add_argument("--overwrite", action="store_true", help="Replace active stage models, config and stand-in results")
args = parser.parse_args()
if not args.overwrite:
    parser.error("Pass --overwrite to replace the active models and configuration. See README.md.")

# 1) Read the official split
train = pd.read_csv(ROOT / "data/UNSW_NB15_training-set.csv")
test = pd.read_csv(ROOT / "data/UNSW_NB15_testing-set.csv")

# 2) Remove Backdoor from training (it is our unseen "zero-day" attack, test only)
train = train[train["attack_cat"] != "Backdoor"]

# 3) Stratified 15% validation split (SPECS S3), used ONLY to pick the two cutoffs
tr, val = train_test_split(train, test_size=0.15, stratify=train["attack_cat"], random_state=42)
assert (len(tr), len(val)) == (147555, 26040)   # SPECS S3 check
print("tr:", tr.shape, " val:", val.shape, " test:", test.shape)

# 4) Karim's preprocessor (SPECS S4): already fit on tr, here we only transform.
#    It picks its 42 feature columns by name, so id/attack_cat/label can stay in the DataFrame.
preprocessor = joblib.load(ROOT / "models/preprocessor.joblib")
X_tr = preprocessor.transform(tr)
X_val = preprocessor.transform(val)
X_test = preprocessor.transform(test)
print("features after preprocessing:", X_tr.shape[1])

# 5) Stage 1: K-means on NORMAL traffic only
normal_train = X_tr[tr["label"].values == 0]
start = time.perf_counter()
kmeans = KMeans(n_clusters=5, n_init=10, random_state=42)   # prototype only; team detector is in 03_kmeans_detector.ipynb
kmeans.fit(normal_train)
s1_train_time = time.perf_counter() - start

# score = distance to the nearest centroid (far from every cluster = not normal)
val_dist = kmeans.transform(X_val).min(axis=1)
stage1_threshold = np.percentile(val_dist[val["label"].values == 0], 95)   # 95% of normal val rows pass as Normal
print("Stage 1 cutoff (95th pct of normal val distances):", round(stage1_threshold, 4))

# 6) Stage 2: Random Forest on KNOWN attack types only (no Normal, no Backdoor)
attack_train = tr["label"].values == 1
start = time.perf_counter()
clf = RandomForestClassifier(n_estimators=50, max_depth=15, n_jobs=-1, random_state=42)  # small = small file
clf.fit(X_tr[attack_train], tr["attack_cat"][attack_train])
s2_train_time = time.perf_counter() - start

# confidence cutoff: 5th percentile of the top probability on validation attacks,
# so 95% of known attacks keep their predicted type and the least sure 5% become "Unknown"
attack_val = val["label"].values == 1
val_conf = clf.predict_proba(X_val[attack_val]).max(axis=1)
stage2_conf_threshold = np.percentile(val_conf, 5)
print("Stage 2 confidence cutoff (5th pct of val max prob):", round(stage2_conf_threshold, 4))

# 7) Save the two stage models + config.json (the handoff contract); the preprocessor is Karim's, never saved here
joblib.dump(kmeans, ROOT / "models/stage1.joblib", compress=3)
joblib.dump(clf, ROOT / "models/stage2.joblib", compress=3)

config = {
    "standin": True,                     # the app shows a warning banner; real configs leave this out
    "stage1_type": "kmeans",
    "stage1_threshold": float(stage1_threshold),
    "stage2_type": "sklearn",
    "stage2_conf_threshold": float(stage2_conf_threshold),
    "class_names": list(clf.classes_),   # same order as predict_proba columns
}
with open(ROOT / "models/config.json", "w") as f:
    json.dump(config, f, indent=2)

# 8) Test-set metrics for the comparison page (cutoffs are already fixed, test is only measured)
# Stage 1: normal (0) vs attack (1) on the whole test set, Backdoor included
start = time.perf_counter()
s1_pred = (kmeans.transform(X_test).min(axis=1) > stage1_threshold).astype(int)
s1_pred_time = time.perf_counter() - start
s1_true = test["label"].values

# Stage 2: attack type on the known attacks of the test set
known = ((test["label"] == 1) & (test["attack_cat"] != "Backdoor")).values
start = time.perf_counter()
s2_pred = clf.predict(X_test[known])
s2_pred_time = time.perf_counter() - start
s2_true = test["attack_cat"].values[known]

print("\nStage 1 (K-means) - normal vs attack")
print(confusion_matrix(s1_true, s1_pred))
print(classification_report(s1_true, s1_pred, target_names=["Normal", "Attack"]))
print("Stage 2 (Random Forest) - attack type")
print(classification_report(s2_true, s2_pred, zero_division=0))

rows = []
for model, stage, y_true, y_pred, train_t, pred_t, path in [
    ("K-means (stand-in)", 1, s1_true, s1_pred, s1_train_time, s1_pred_time, ROOT / "models/stage1.joblib"),
    ("Random Forest (stand-in)", 2, s2_true, s2_pred, s2_train_time, s2_pred_time, ROOT / "models/stage2.joblib"),
]:
    rows.append({
        "model": model,
        "stage": stage,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "train_time_s": train_t,
        "predict_time_s": pred_t,
        "size_mb": os.path.getsize(path) / 1024**2,
    })
results = pd.DataFrame(rows).round(4)
results.to_csv(ROOT / "results/standin.csv", index=False)
print(results)
