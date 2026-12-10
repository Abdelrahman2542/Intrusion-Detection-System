# Step 3: the two-stage system.
# load_models() reads everything from models/, predict(df, models) labels each flow record
# as "Normal", an attack type, or "Unknown attack". No model is hard-coded here:
# teammates' real models replace the files in models/ and this code stays the same.
import json
import os

import joblib
import numpy as np
import pandas as pd

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def load_models():
    with open(os.path.join(MODELS_DIR, "config.json")) as f:
        config = json.load(f)
    preprocessor = joblib.load(os.path.join(MODELS_DIR, "preprocessor.joblib"))

    if config["stage1_type"] == "kmeans":
        stage1 = joblib.load(os.path.join(MODELS_DIR, "stage1.joblib"))
    else:  # "autoencoder"
        import keras   # only needed (and installed) if the team picks the autoencoder
        stage1 = keras.models.load_model(os.path.join(MODELS_DIR, "stage1.keras"))

    if config["stage2_type"] == "sklearn":
        stage2 = joblib.load(os.path.join(MODELS_DIR, "stage2.joblib"))
    else:  # "keras"
        import keras   # only needed (and installed) if the team picks the Keras MLP
        stage2 = keras.models.load_model(os.path.join(MODELS_DIR, "stage2.keras"))

    return preprocessor, stage1, stage2, config


def predict(df, models):
    preprocessor, stage1, stage2, config = models

    # check the uploaded data has every column the preprocessor uses (id/attack_cat/label are optional)
    needed = [c for name, trans, cols in preprocessor.transformers_ if trans != "drop" for c in cols]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    X = preprocessor.transform(df)

    # Stage 1: anomaly score (higher = less like normal traffic)
    if config["stage1_type"] == "kmeans":
        score = stage1.transform(X).min(axis=1)                            # distance to nearest centroid
    else:
        score = np.mean((X - stage1.predict(X, verbose=0)) ** 2, axis=1)   # reconstruction error (MSE)
    flagged = score > config["stage1_threshold"]

    results = np.full(len(df), "Normal", dtype=object)

    # Stage 2: attack type, only for the flagged records
    if flagged.any():
        if config["stage2_type"] == "sklearn":
            proba = stage2.predict_proba(X[flagged])
        else:
            proba = stage2.predict(X[flagged], verbose=0)                  # softmax output = probabilities
        types = np.array(config["class_names"])[proba.argmax(axis=1)]     # most likely type
        confident = proba.max(axis=1) >= config["stage2_conf_threshold"]
        results[flagged] = np.where(confident, types, "Unknown attack")

    return results


# Quick self-check:  .venv\Scripts\python.exe src\pipeline.py
if __name__ == "__main__":
    models = load_models()
    test = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "data", "UNSW_NB15_testing-set.csv"))
    sample = test.sample(2000, random_state=1).drop(columns=["attack_cat", "label"])   # like an uploaded file

    pred = predict(sample, models)
    allowed = {"Normal", "Unknown attack"} | set(models[3]["class_names"])
    assert len(pred) == len(sample)
    assert set(pred) <= allowed, set(pred) - allowed
    print(pd.Series(pred).value_counts())

    try:
        predict(sample.drop(columns=["proto"]), models)
        raise AssertionError("missing column was not caught")
    except ValueError as e:
        print("missing-column check OK:", e)
    print("self-check passed")
