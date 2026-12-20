"""Exercise the example profiles in the Streamlit dashboard."""

import os
from pathlib import Path
import unittest

import joblib
from streamlit.testing.v1 import AppTest

from src.example_profiles import EXAMPLE_PROFILES
from src.prediction import predict_customer


ROOT = Path(__file__).resolve().parent.parent
MODEL = Path(os.environ.get("CHURN_MODEL_PATH", ROOT / "models" / "churn_model.joblib"))


@unittest.skipUnless(MODEL.is_file(), "Generate the model or set CHURN_MODEL_PATH.")
class DashboardTests(unittest.TestCase):
    def test_examples_fill_fields_and_use_the_pipeline(self):
        pipeline = joblib.load(MODEL)
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
        app.sidebar.radio[0].set_value("Customer prediction").run()
        self.assertFalse(app.exception)

        for name, profile in EXAMPLE_PROFILES.items():
            with self.subTest(profile=name):
                selector = next(w for w in app.selectbox if w.label == "Start with an example")
                selector.set_value(name).run()
                self.assertFalse(app.exception)
                for feature, value in profile.items():
                    self.assertEqual(app.session_state[f"input_{feature}"], value)
                probability, _ = predict_customer(profile, pipeline)
                self.assertEqual(app.metric[0].value, f"{probability:.1%}")


if __name__ == "__main__":
    unittest.main()
