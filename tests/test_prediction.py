"""Basic checks for input validation and saved-pipeline predictions."""

import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import joblib
import numpy as np
import pandas as pd

from src.prediction import feature_schema, predict_customer, validate_customer


class ExamplePipeline:
    """A small test double for checking validation without training a model."""

    feature_names_in_ = ["tenure", "Contract"]
    classes_ = np.array([0, 1])
    named_steps = {
        "preprocessing": SimpleNamespace(
            transformers_=[("numeric", None, ["tenure"]),
                           ("categorical", None, ["Contract"])],
            named_transformers_={
                "categorical": SimpleNamespace(categories_=[["Month-to-month", "Two year"]])
            },
        )
    }

    def predict_proba(self, rows):
        return np.array([[0.7, 0.3]])

    def predict(self, rows):
        return np.array([0])


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = ExamplePipeline()
        self.customer = {"tenure": 12, "Contract": "Month-to-month"}

    def test_feature_order_and_prediction(self):
        row = validate_customer(self.customer, self.pipeline)
        self.assertEqual(list(row.columns), ["tenure", "Contract"])
        self.assertEqual(predict_customer(self.customer, self.pipeline), (0.3, 0))

    def test_missing_or_extra_features_rejected(self):
        for customer in [{"tenure": 12}, {**self.customer, "customerID": "abc"}]:
            with self.assertRaises(ValueError):
                validate_customer(customer, self.pipeline)

    def test_unknown_category_rejected(self):
        with self.assertRaises(ValueError):
            validate_customer({**self.customer, "Contract": "Unknown"}, self.pipeline)

    def test_invalid_numbers_rejected(self):
        for value in [-1, float("nan"), float("inf"), 1.5, "invalid"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_customer({**self.customer, "tenure": value}, self.pipeline)

    def test_real_saved_pipeline_when_available(self):
        root = Path(__file__).resolve().parent.parent
        path = Path(os.environ.get("CHURN_MODEL_PATH", root / "models" / "churn_model.joblib"))
        if not path.is_file():
            self.skipTest("Saved pipeline unavailable; set CHURN_MODEL_PATH to run this check.")
        pipeline = joblib.load(path)
        names, _, _ = feature_schema(pipeline)
        data = pd.read_csv(root / "data" / "telco_churn_cleaned.csv")
        customer = data.loc[0, names].to_dict()
        probability, label = predict_customer(customer, pipeline)
        direct = pipeline.predict_proba(pd.DataFrame([customer], columns=names))[0, 1]
        self.assertAlmostEqual(probability, direct)
        self.assertIn(label, (0, 1))
        self.assertTrue(0 <= probability <= 1)


if __name__ == "__main__":
    unittest.main()
