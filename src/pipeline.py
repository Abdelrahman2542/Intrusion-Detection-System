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
    if config.get("stage1_type") not in {"kmeans", "autoencoder"}:
        raise ValueError("config.json: stage1_type must be kmeans or autoencoder")
    if config.get("stage2_type") not in {"sklearn", "keras"}:
        raise ValueError("config.json: stage2_type must be sklearn or keras")
    for key in ["stage1_threshold", "stage2_conf_threshold"]:
        value = config.get(key)
        if not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"config.json: {key} must be a finite number")
    if not 0 <= config["stage2_conf_threshold"] <= 1:
        raise ValueError("config.json: stage2_conf_threshold must be between 0 and 1")
    classes = config.get("class_names")
    if not isinstance(classes, list) or not classes or not all(isinstance(c, str) for c in classes):
        raise ValueError("config.json: class_names must be a nonempty list of names")
    if len(set(classes)) != len(classes):
        raise ValueError("config.json: class_names must be unique")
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

    # A wrong class order silently assigns the wrong attack names to probabilities.
    if config["stage2_type"] == "sklearn" and list(stage2.classes_) != classes:
        raise ValueError("config.json: class_names order does not match the Stage 2 model")
    width = len(preprocessor.get_feature_names_out())
    for name, model in [("Stage 1", stage1), ("Stage 2", stage2)]:
        expects = model.input_shape[-1] if hasattr(model, "input_shape") else model.n_features_in_   # Keras / sklearn
        if expects != width:
            raise ValueError(f"{name} expects {expects} features, the shared preprocessor gives {width}")

    return preprocessor, stage1, stage2, config


def predict(df, models):
    preprocessor, stage1, stage2, config = models
    if df.empty:
        raise ValueError("The CSV contains no flow records")
    if not df.columns.is_unique:
        raise ValueError("The CSV contains duplicate column names")

    # check the uploaded data has every column the preprocessor uses (id/attack_cat/label are optional)
    needed = [c for name, trans, cols in preprocessor.transformers_ if trans != "drop" for c in cols]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    X = preprocessor.transform(df)
    if not np.isfinite(X).all():
        raise ValueError("Flow features must contain finite values, without missing values")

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
