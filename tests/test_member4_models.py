"""Check delivered models against recorded measurements and the existing inference API.

Requires requirements-deep-learning.txt. Loads artifacts; never retrains models or
changes the active app config. Run after both member 4 notebooks have completed.
"""
import hashlib
import json
from pathlib import Path
import sys
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pipeline import predict


class Member4Artifacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tensorflow as tf
        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(2)
        cls.keras = tf.keras
        cls.metadata = json.loads((ROOT / "models/abdelrahman_e_metadata.json").read_text())['models']
        cls.results = pd.read_csv(ROOT / "results/abdelrahman_e_results.csv").set_index("model")
        cls.pre = joblib.load(ROOT / "models/preprocessor.joblib")
        cls.ae = cls.keras.models.load_model(ROOT / "models/stage1_ae.keras")
        cls.mlp = cls.keras.models.load_model(ROOT / "models/stage2_mlp.keras")
        cls.svm = joblib.load(ROOT / "models/stage2_svm.joblib")
        cls.test = pd.read_csv(ROOT / "data/UNSW_NB15_testing-set.csv")
        cls.X = cls.pre.transform(cls.test.drop(columns=["id", "label", "attack_cat"]))
        cls.known = ~cls.test.attack_cat.isin(["Normal", "Backdoor"])

    def test_artifact_provenance_and_results_schema(self):
        self.assertEqual(set(self.results.index), {"Autoencoder", "MLP", "SVM"})
        self.assertTrue(self.results.index.is_unique)
        pre_hash = hashlib.sha256((ROOT / "models/preprocessor.joblib").read_bytes()).hexdigest()
        for name, model in self.metadata.items():
            self.assertEqual(model["preprocessor_sha256"], pre_hash)
            self.assertEqual(model["split"]["train"], 147555)
            self.assertEqual(model["split"]["validation"], 26040)
            row = self.results.loc[name]
            self.assertEqual(row.stage, 1 if name == "Autoencoder" else 2)
            self.assertTrue(row[["accuracy", "precision", "recall", "f1"]].between(0, 1).all())
            self.assertGreaterEqual(row.train_time_s, 0)
            self.assertGreaterEqual(row.predict_time_s, 0)
            self.assertAlmostEqual(row.size_mb, (ROOT / model["artifact"]).stat().st_size / 1024**2)

    def test_svm_training_cap_and_class_order(self):
        train = pd.read_csv(ROOT / "data/UNSW_NB15_training-set.csv")
        train = train[train.attack_cat != "Backdoor"]
        tr, _ = train_test_split(train, test_size=0.15, stratify=train.attack_cat, random_state=42)
        counts = tr.loc[tr.attack_cat != "Normal", "attack_cat"].value_counts().clip(upper=3000)
        self.assertEqual(self.metadata["SVM"]["training_counts"], counts.to_dict())
        self.assertEqual(self.svm.classes_.tolist(), self.metadata["MLP"]["class_names"])
        self.assertEqual(self.svm.classes_.tolist(), self.metadata["SVM"]["class_names"])
        self.assertNotIn("Backdoor", self.svm.classes_)
        self.assertNotIn("Normal", self.svm.classes_)

    def test_ae_promotion_preserves_classifiers_and_validation_threshold(self):
        before = json.loads((ROOT / "report/member4_pre_ae_tuning_metadata.json").read_text())["models"]
        details = self.metadata["Autoencoder"]
        promotion = details["tuning_experiment"]
        for name in ["MLP", "SVM"]:
            self.assertEqual(self.metadata[name], before[name])
            artifact = self.metadata[name]["artifact"]
            actual_hash = hashlib.sha256((ROOT / artifact).read_bytes()).hexdigest()
            self.assertEqual(actual_hash, promotion["preserved_artifacts_sha256"][artifact])
        original_rows = (ROOT / "report/member4_pre_ae_tuning_results.csv").read_text().splitlines()
        current_rows = (ROOT / "results/abdelrahman_e_results.csv").read_text().splitlines()
        for prefix in ["MLP,", "SVM,"]:
            self.assertEqual(next(r for r in original_rows if r.startswith(prefix)),
                             next(r for r in current_rows if r.startswith(prefix)))
        ae_hash = hashlib.sha256((ROOT / details["artifact"]).read_bytes()).hexdigest()
        self.assertEqual(ae_hash, promotion["promoted_artifact_sha256"])
        self.assertEqual([self.ae.input_shape[-1]] + [layer.units for layer in self.ae.layers], details["architecture"])
        self.assertGreater(details["validation_macro_f1"], before["Autoencoder"]["validation_macro_f1"])
        train = pd.read_csv(ROOT / "data/UNSW_NB15_training-set.csv")
        train = train[train.attack_cat != "Backdoor"]
        _, val = train_test_split(train, test_size=0.15, stratify=train.attack_cat, random_state=42)
        X = self.pre.transform(val.drop(columns=["id", "attack_cat", "label"]))
        scores = np.mean((X - self.ae.predict(X, verbose=0)) ** 2, axis=1)
        threshold = np.percentile(scores[val.attack_cat == "Normal"], 95)
        self.assertAlmostEqual(threshold, details["threshold"], places=12)
        self.assertAlmostEqual(f1_score(val.label, scores > threshold, average="macro"), details["validation_macro_f1"], places=10)

    def test_followup_retains_or_improves_validation_score(self):
        baseline = json.loads((ROOT / "report/member4_baseline_metadata.json").read_text())["models"]
        trials = pd.read_csv(ROOT / "report/member4/training_experiments.csv")
        self.assertFalse(any("test" in column for column in trials.columns))
        for name in ["Autoencoder", "MLP"]:
            if name == "MLP" and "weighting_experiment" in self.metadata[name]:
                candidates = pd.read_csv(ROOT / "report/member4/mlp_class_weight_experiments.csv")
            else:
                candidates = trials[trials.model == name]
            selected = candidates[candidates.selected]
            self.assertEqual(len(selected), 1)
            self.assertAlmostEqual(selected.iloc[0].validation_macro_f1, candidates.validation_macro_f1.max())
            self.assertAlmostEqual(selected.iloc[0].validation_macro_f1, self.metadata[name]["validation_macro_f1"])
            self.assertGreaterEqual(self.metadata[name]["validation_macro_f1"], baseline[name]["validation_macro_f1"] - 1e-10)

    def test_weighting_only_promotes_a_strict_validation_improvement(self):
        details = self.metadata["MLP"]["weighting_experiment"]
        before = json.loads((ROOT / "report/member4_pre_weighting_metadata.json").read_text())["models"]["MLP"]
        self.assertAlmostEqual(details["baseline_validation_macro_f1"], before["validation_macro_f1"])
        self.assertAlmostEqual(details["selected_validation_macro_f1"], self.metadata["MLP"]["validation_macro_f1"])
        self.assertEqual(details["weights_computed_from"], "training attack labels only")
        self.assertFalse(details["validation_metrics_weighted"])
        self.assertEqual(len(details["candidates"]), 3)  # incumbent and exactly two new trials
        train = pd.read_csv(ROOT / "data/UNSW_NB15_training-set.csv")
        train = train[train.attack_cat != "Backdoor"]
        tr, _ = train_test_split(train, test_size=0.15, stratify=train.attack_cat, random_state=42)
        counts = tr.loc[tr.attack_cat != "Normal", "attack_cat"].value_counts()
        for mode, exponent in [("balanced", 1.0), ("sqrt_balanced", 0.5)]:
            actual = details["class_weights_by_trial"][mode]
            self.assertEqual(set(actual), set(counts.index))
            for name, count in counts.items():
                self.assertAlmostEqual(actual[name], (counts.sum() / (8 * count)) ** exponent)
        if details["replacement_performed"]:
            self.assertGreater(details["selected_validation_macro_f1"], details["baseline_validation_macro_f1"])
        else:
            self.assertAlmostEqual(details["selected_validation_macro_f1"], details["baseline_validation_macro_f1"])
            actual_hash = hashlib.sha256((ROOT / "models/stage2_mlp.keras").read_bytes()).hexdigest()
            self.assertEqual(actual_hash, details["incumbent_artifact_sha256"])
            prior_results = pd.read_csv(ROOT / "report/member4_pre_weighting_results.csv").set_index("model")
            pd.testing.assert_series_equal(self.results.loc["MLP"], prior_results.loc["MLP"])

    def test_saved_models_reproduce_full_test_metrics(self):
        # Recompute the published metrics from reloaded artifacts on the correct subsets.
        scores = np.mean((self.X - self.ae.predict(self.X, verbose=0)) ** 2, axis=1)
        known_X = self.X[self.known]
        mlp_proba = self.mlp.predict(known_X, verbose=0)
        svm_proba = self.svm.predict_proba(known_X)
        mlp_classes = np.array(self.metadata["MLP"]["class_names"])
        predictions = {
            "Autoencoder": (self.test.label.to_numpy(), (scores > self.metadata["Autoencoder"]["threshold"]).astype(int)),
            "MLP": (self.test.loc[self.known, "attack_cat"].to_numpy(), mlp_classes[mlp_proba.argmax(axis=1)]),
            "SVM": (self.test.loc[self.known, "attack_cat"].to_numpy(), self.svm.classes_[svm_proba.argmax(axis=1)]),
        }
        for name, (truth, prediction) in predictions.items():
            actual = {
                "accuracy": accuracy_score(truth, prediction),
                "precision": precision_score(truth, prediction, average="macro", zero_division=0),
                "recall": recall_score(truth, prediction, average="macro", zero_division=0),
                "f1": f1_score(truth, prediction, average="macro", zero_division=0),
            }
            for metric, value in actual.items():
                self.assertAlmostEqual(value, self.results.loc[name, metric], places=10)

    def test_existing_pipeline_accepts_both_new_classifier_formats(self):
        sample = self.test.iloc[:64].drop(columns=["id", "attack_cat", "label"])
        classes = self.metadata["MLP"]["class_names"]
        for kind, classifier in [("keras", self.mlp), ("sklearn", self.svm)]:
            config = {
                "stage1_type": "autoencoder", "stage2_type": kind,
                # Exercise Stage 2 for every record without selecting deployment cutoffs.
                "stage1_threshold": -1.0, "stage2_conf_threshold": 0.0,
                "class_names": classes,
            }
            prediction = predict(sample, (self.pre, self.ae, classifier, config))
            self.assertEqual(len(prediction), len(sample))
            self.assertLessEqual(set(prediction), set(classes))


if __name__ == "__main__":
    unittest.main()
