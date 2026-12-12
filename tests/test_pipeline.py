"""Integration checks using the committed models; never trains or changes artifacts."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pipeline import load_models, predict


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = load_models()
        cls.demo = pd.read_csv(ROOT / "data/sample_demo.csv")

    def test_labels_and_column_order_do_not_affect_predictions(self):
        expected = predict(self.demo, self.models)
        features = self.demo.drop(columns=["id", "attack_cat", "label"])
        actual = predict(features[features.columns[::-1]], self.models)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(len(actual), 200)
        self.assertLessEqual(set(actual), {"Normal", "Unknown attack", *self.models[3]["class_names"]})

    def test_missing_column(self):
        with self.assertRaisesRegex(ValueError, "Missing columns.*proto"):
            predict(self.demo.drop(columns="proto"), self.models)

    def test_empty_records(self):
        with self.assertRaisesRegex(ValueError, "no flow records"):
            predict(self.demo.iloc[:0], self.models)

    def test_missing_numeric_value(self):
        data = self.demo.copy()
        data.loc[0, "dur"] = np.nan
        with self.assertRaisesRegex(ValueError, "finite values"):
            predict(data, self.models)

    def test_unseen_category(self):
        data = self.demo.iloc[:1].copy()
        data["proto"] = "unseen_proto_xyz"
        self.assertEqual(len(predict(data, self.models)), 1)

    def test_wrong_class_order_is_rejected(self):
        config = copy.deepcopy(self.models[3])
        config["class_names"].reverse()
        with patch("pipeline.json.load", return_value=config):
            with self.assertRaisesRegex(ValueError, "class_names order"):
                load_models()

    def test_unknown_stage_type_is_rejected(self):
        config = dict(self.models[3], stage1_type="typo")
        with patch("pipeline.json.load", return_value=config):
            with self.assertRaisesRegex(ValueError, "stage1_type"):
                load_models()

    def test_keras_model_with_wrong_input_width_is_rejected(self):
        config = dict(self.models[3], stage1_type="autoencoder")
        wrong_ae = SimpleNamespace(input_shape=(None, 10))   # stands in for a Keras model built for 10 features
        with patch("pipeline.json.load", return_value=config), \
                patch("keras.models.load_model", return_value=wrong_ae):
            with self.assertRaisesRegex(ValueError, "Stage 1 expects 10 features"):
                load_models()


if __name__ == "__main__":
    unittest.main()
