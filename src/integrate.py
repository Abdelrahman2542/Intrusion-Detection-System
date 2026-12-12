# Step 5: final integration (SPECS role 5).
# 1) check the S3 split and the shared preprocessor
# 2) load every teammate model safely and check its inputs / outputs
# 3) recompute val macro-F1 and test metrics, compare with the owners' results
# 4) choose the best model per stage on VALIDATION (SPECS S7)
# 5) copy the winners to models/stage1.* / stage2.* and write models/config.json
# Teammates' files are only read, never changed. Outputs go to results/eval/.
# Run from the project root:  .venv\Scripts\python.exe src\integrate.py
import hashlib
import importlib
import json
import os
import pickle
import re
import shutil
import time
import zipfile

import joblib.numpy_pickle as jnp
import keras
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

ROOT = os.path.join(os.path.dirname(__file__), "..")


def path(p):
    return os.path.join(ROOT, p)


# ---------------- 1) Data: the S3 split ----------------
train = pd.read_csv(path("data/UNSW_NB15_training-set.csv"))
test = pd.read_csv(path("data/UNSW_NB15_testing-set.csv"))
train = train[train["attack_cat"] != "Backdoor"]   # Backdoor = zero-day, never in training
tr, val = train_test_split(train, test_size=0.15, stratify=train["attack_cat"], random_state=42)
print("tr / val / test rows:", len(tr), len(val), len(test))
assert (len(tr), len(val), len(test)) == (147555, 26040, 82332)
assert (test["attack_cat"] == "Backdoor").sum() == 583
KNOWN = sorted(tr.loc[tr["label"] == 1, "attack_cat"].unique())   # the 8 known attack types
assert len(KNOWN) == 8

# ---------------- 2) Safe loading ----------------
# A .joblib file is a pickle, and loading a pickle can run code. This unpickler only lets
# scikit-learn classes and numpy arrays / numbers / ufuncs through; anything else stops the load.
EXTRA = {("joblib.numpy_pickle", "NumpyArrayWrapper"), ("copyreg", "_reconstructor"),
         ("builtins", "object"), ("builtins", "slice")}


def allowed(module, name):
    if (module, name) in EXTRA:
        return True
    if module.split(".")[0] not in ("sklearn", "numpy"):
        return False
    obj = getattr(importlib.import_module(module), name, None)
    if module.startswith("sklearn"):
        return isinstance(obj, type)                                  # a scikit-learn class
    return (name in ("_reconstruct", "scalar") or obj is np.ndarray   # rebuild arrays and numbers
            or isinstance(obj, np.ufunc)                              # e.g. np.log1p in the preprocessor
            or (isinstance(obj, type) and issubclass(obj, (np.dtype, np.generic))))


class SafeUnpickler(jnp.NumpyUnpickler):
    def find_class(self, module, name):
        if not allowed(module, name):
            raise pickle.UnpicklingError(f"blocked unsafe object {module}.{name}")
        return super().find_class(module, name)


def safe_joblib_load(p):
    with open(p, "rb") as f:
        # joblib's own helper (pinned joblib 1.6.0): unzips compressed files
        with jnp._validate_fileobject_and_memmap(f, p, None) as (fobj, _):
            return SafeUnpickler(p, fobj, True).load()


def safe_keras_load(p):
    # a .keras file is a zip; config.json lists every layer. Only built-in Keras layers are
    # accepted (no Lambda / custom code), and safe_mode=True refuses to run stored code.
    with zipfile.ZipFile(p) as z:
        config = z.read("config.json").decode()
    modules = set(re.findall(r'"module": "([^"]+)"', config))
    if '"Lambda"' in config or not all(m.startswith("keras") for m in modules):
        raise ValueError("custom or Lambda layers")
    return keras.models.load_model(p, safe_mode=True)


def sha256(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# the shared preprocessor (Karim's): same file Ehab recorded, 194 output columns
meta = json.load(open(path("models/abdelrahman_e_metadata.json")))["models"]
pre_path = path("models/preprocessor.joblib")
print("preprocessor SHA-256:", sha256(pre_path))
assert sha256(pre_path) == meta["SVM"]["preprocessor_sha256"]
pre = safe_joblib_load(pre_path)
X_val = pre.transform(val)
X_test = pre.transform(test)
N_FEATURES = len(pre.get_feature_names_out())
print("features after preprocessing:", N_FEATURES)
assert X_val.shape[1] == X_test.shape[1] == N_FEATURES == 194

# ---------------- 3) Recompute every model's numbers ----------------
MODELS = [  # SPECS name, stage, file
    ("K-means", 1, "models/stage1_kmeans.joblib"),
    ("Autoencoder", 1, "models/stage1_ae.keras"),
    ("KNN", 2, "models/stage2_knn.joblib"),
    ("Decision Tree", 2, "models/stage2_dt.joblib"),
    ("Random Forest", 2, "models/stage2_rf.joblib"),
    ("MLP", 2, "models/stage2_mlp.keras"),
    ("SVM", 2, "models/stage2_svm.joblib"),
]
# what the owners reported on validation (Karim, Abdelrahman M.: printed in their notebooks
# 03_kmeans_detector / 04_classical_models (4 decimals); Ehab: his metadata file)
REPORTED_VAL_F1 = {"K-means": 0.7277694496131728, "KNN": 0.6004, "Decision Tree": 0.6743,
                   "Random Forest": 0.6589, "Autoencoder": meta["Autoencoder"]["validation_macro_f1"],
                   "MLP": meta["MLP"]["validation_macro_f1"], "SVM": meta["SVM"]["validation_macro_f1"]}
REPORTED_THRESHOLD = {"K-means": 1.1531702038903258, "Autoencoder": meta["Autoencoder"]["threshold"]}

y1_val, y1_test = val["label"].values, test["label"].values          # Stage 1 truth: 0 normal / 1 attack
val_known = y1_val == 1                                                # val has no Backdoor
test_known = ((test["label"] == 1) & (test["attack_cat"] != "Backdoor")).values
test_backdoor = (test["attack_cat"] == "Backdoor").values
y2_val = val["attack_cat"].values[val_known]
y2_test = test["attack_cat"].values[test_known]


def stage1_scores(model, X):   # the same scores as src/pipeline.py
    if isinstance(model, keras.Model):
        return np.mean((X - model.predict(X, verbose=0)) ** 2, axis=1)   # reconstruction error (MSE)
    return model.transform(X).min(axis=1)                                 # distance to nearest centroid


def stage2_proba(model, X):
    if isinstance(model, keras.Model):
        return model.predict(X, verbose=0)   # softmax output
    return model.predict_proba(X)


rows = []     # our numbers, one row per model
kept = {}     # loaded models + what the install / info steps need
for name, stage, file in MODELS:
    p = path(file)
    row = {"model": name, "stage": stage, "file": file, "problems": ""}
    try:
        model = safe_keras_load(p) if file.endswith(".keras") else safe_joblib_load(p)
    except Exception as e:
        row["problems"] = f"not loaded: {e}"
        print(name, "->", row["problems"])
        rows.append(row)
        continue

    # checks: a bare model (S6), 194 input features, Stage 2 = the 8 known types in output order
    problems = []
    if isinstance(model, Pipeline):
        problems.append("saved as a Pipeline")
    width = model.input_shape[-1] if isinstance(model, keras.Model) else model.n_features_in_
    if width != N_FEATURES:
        problems.append(f"expects {width} features")
    if stage == 2:
        if isinstance(model, keras.Model):
            # Ehab's MLP: classes = LabelEncoder fitted on the tr attack labels (also in his metadata)
            classes = list(LabelEncoder().fit(tr.loc[tr["label"] == 1, "attack_cat"]).classes_)
            if model.output_shape[-1] != len(classes) or classes != meta[name]["class_names"]:
                problems.append("output classes do not match")
        else:
            classes = list(model.classes_)
        if classes != KNOWN:
            problems.append(f"classes {classes}")
    row["problems"] = "; ".join(problems)

    if stage == 1:
        s_val = stage1_scores(model, X_val)
        threshold = np.percentile(s_val[~val_known], 95)   # S6: 95th pct of val Normal scores
        val_pred = (s_val > threshold).astype(int)
        start = time.perf_counter()
        s_test = stage1_scores(model, X_test)
        test_pred = (s_test > threshold).astype(int)
        row["predict_time_s"] = time.perf_counter() - start
        y_val, y_test = y1_val, y1_test
        row.update({"threshold": threshold,
                    "val_detection_rate": val_pred[y1_val == 1].mean(),
                    "val_false_alarm_rate": val_pred[y1_val == 0].mean(),
                    "test_detection_rate": test_pred[y1_test == 1].mean(),
                    "test_false_alarm_rate": test_pred[y1_test == 0].mean()})
        kept[name] = {"model": model, "threshold": threshold, "test_scores": s_test}
    else:
        p_val = stage2_proba(model, X_val[val_known])
        val_pred = np.array(classes)[p_val.argmax(axis=1)]   # same as the app: argmax of the probabilities
        start = time.perf_counter()
        p_test = stage2_proba(model, X_test[test_known])
        test_pred = np.array(classes)[p_test.argmax(axis=1)]
        row["predict_time_s"] = time.perf_counter() - start
        y_val, y_test = y2_val, y2_test
        cutoff = np.percentile(p_val.max(axis=1), 5)          # role 5: 5th pct of the top val probability
        row["stage2_cutoff"] = cutoff
        kept[name] = {"model": model, "classes": classes, "cutoff": cutoff,
                      "top_known": p_test.max(axis=1),
                      "top_backdoor": stage2_proba(model, X_test[test_backdoor]).max(axis=1)}

    row["val_f1"] = f1_score(y_val, val_pred, average="macro")
    row["accuracy"] = accuracy_score(y_test, test_pred)
    row["precision"] = precision_score(y_test, test_pred, average="macro", zero_division=0)
    row["recall"] = recall_score(y_test, test_pred, average="macro", zero_division=0)
    row["f1"] = f1_score(y_test, test_pred, average="macro")
    row["size_mb"] = os.path.getsize(p) / 1024**2
    print(f"{name}: val macro-F1 {row['val_f1']:.4f}, test macro-F1 {row['f1']:.4f}, "
          f"predict {row['predict_time_s']:.2f} s {row['problems']}")
    rows.append(row)

ours = pd.DataFrame(rows)
os.makedirs(path("results/eval"), exist_ok=True)

# compare with the owners' results CSVs (S8) and their reported val F1 / thresholds
reported = pd.concat([pd.read_csv(path(f"results/{f}")) for f in
                      ["karim_results.csv", "abdelrahman_m_results.csv", "abdelrahman_e_results.csv"]])
reported = reported.set_index("model")
checks = []
for _, r in ours[ours["problems"] == ""].iterrows():
    for metric in ["accuracy", "precision", "recall", "f1", "size_mb"]:
        checks.append({"model": r["model"], "check": f"test {metric}" if metric != "size_mb" else "size_mb",
                       "reported": reported.loc[r["model"], metric], "recomputed": r[metric]})
    checks.append({"model": r["model"], "check": "val macro-F1",
                   "reported": REPORTED_VAL_F1[r["model"]], "recomputed": r["val_f1"]})
    if r["model"] in REPORTED_THRESHOLD:
        checks.append({"model": r["model"], "check": "stage 1 threshold",
                       "reported": REPORTED_THRESHOLD[r["model"]], "recomputed": r["threshold"]})
checks = pd.DataFrame(checks)
checks["difference"] = checks["recomputed"] - checks["reported"]
# scores match within 1e-4 (the notebooks print 4 decimals); thresholds within 0.01 % (relative)
is_threshold = checks["check"] == "stage 1 threshold"
checks["match"] = np.where(is_threshold, (checks["difference"] / checks["reported"]).abs() <= 1e-4,
                           checks["difference"].abs() <= 1e-4)
checks.to_csv(path("results/eval/verification.csv"), index=False)
print("\nVerification (recomputed vs reported)")
print(checks.to_string(index=False))

# ---------------- 4) Selection on validation (S7) ----------------
# best val macro-F1 wins. "Close" = within 0.01 of the best (our rule); then the faster
# model wins (prediction time measured here, on one machine), then the smaller file.
CLOSE = 0.01
ours["selected"] = False
ours["reason"] = ""
winners = {}
for stage in (1, 2):
    cand = ours[(ours["stage"] == stage) & (ours["problems"] == "")]
    best = cand["val_f1"].max()
    close = cand[cand["val_f1"] >= best - CLOSE].sort_values(["predict_time_s", "size_mb"])
    win = close.iloc[0]
    winners[stage] = win["model"]
    ours.loc[ours["model"] == win["model"], "selected"] = True
    if len(close) == 1:
        reason = f"highest val macro-F1; no other model within {CLOSE}"
    else:
        reason = f"within {CLOSE} of the best val macro-F1 ({', '.join(close['model'])}); fastest of these"
    ours.loc[ours["model"] == win["model"], "reason"] = reason
    print(f"\nStage {stage} winner: {win['model']} ({reason})")
ours.drop(columns=["file"]).to_csv(path("results/eval/selection.csv"), index=False)

# For information only (selection stays per S7): each Stage 2 candidate behind the chosen
# Stage 1, with its own 5th-percentile cutoff. How many Backdoor / known attacks become "Unknown"?
s1 = kept[winners[1]]
flagged = s1["test_scores"] > s1["threshold"]
info = []
for name, k in kept.items():
    if "cutoff" in k:
        info.append({"stage2_model": name, "cutoff": k["cutoff"],
                     "backdoor_detection_rate": flagged[test_backdoor].mean(),
                     "backdoor_unknown_rate": (flagged[test_backdoor] & (k["top_backdoor"] < k["cutoff"])).mean(),
                     "known_attacks_unknown_rate": (flagged[test_known] & (k["top_known"] < k["cutoff"])).mean()})
info = pd.DataFrame(info)
info.to_csv(path("results/eval/stage2_unknown_rates.csv"), index=False)
print(f"\nInfo only, behind {winners[1]}:")
print(info.to_string(index=False))

# ---------------- 5) Install the winners for the app ----------------
# models/stage1.* and stage2.* are the app's copies; the owners' named files stay as they are
for old in ["stage1.joblib", "stage1.keras", "stage2.joblib", "stage2.keras"]:
    if os.path.exists(path(f"models/{old}")):
        os.remove(path(f"models/{old}"))
installed = {}
for stage in (1, 2):
    src = dict((n, f) for n, s, f in MODELS)[winners[stage]]
    dst = f"models/stage{stage}" + os.path.splitext(src)[1]
    shutil.copyfile(path(src), path(dst))
    assert sha256(path(src)) == sha256(path(dst))
    installed[stage] = dst
    print(f"installed {src} -> {dst}")

s2 = kept[winners[2]]
config = {
    "stage1_type": "autoencoder" if installed[1].endswith(".keras") else "kmeans",
    "stage1_threshold": float(s1["threshold"]),
    "stage2_type": "keras" if installed[2].endswith(".keras") else "sklearn",
    "stage2_conf_threshold": float(s2["cutoff"]),
    "class_names": s2["classes"],   # same order as the model's probability columns
}
with open(path("models/config.json"), "w") as f:
    json.dump(config, f, indent=2)
print(json.dumps(config, indent=2))
