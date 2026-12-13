import unittest
from pathlib import Path

import pandas as pd

from insurance_model import feature_importances, train_model


DATA_PATH = Path(__file__).resolve().parent / "medical_insurance.csv"


class InsuranceModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = pd.read_csv(DATA_PATH)
        cls.model, cls.metrics = train_model(cls.data)

    def test_training_produces_finite_metrics_and_predictions(self) -> None:
        self.assertEqual(
            set(self.metrics),
            {"r2", "adjusted_r2", "mae", "mse", "rmse"},
        )
        self.assertTrue(all(pd.notna(value) for value in self.metrics.values()))
        self.assertTrue(
            all(
                self.metrics[key] >= 0
                for key in ("mae", "mse", "rmse")
            )
        )

        prediction = self.model.predict(self.data.loc[:0, ["age", "bmi", "children", "sex", "smoker", "region"]])
        self.assertEqual(len(prediction), 1)
        self.assertGreaterEqual(prediction[0], 0)

    def test_unseen_category_can_be_predicted(self) -> None:
        profile = pd.DataFrame(
            [
                {
                    "age": 35,
                    "bmi": 27.5,
                    "children": 1,
                    "sex": "female",
                    "smoker": "no",
                    "region": "new-region",
                }
            ]
        )

        prediction = self.model.predict(profile)

        self.assertEqual(len(prediction), 1)
        self.assertTrue(pd.notna(prediction[0]))

    def test_feature_importances_match_model_features(self) -> None:
        importances = feature_importances(self.model)

        self.assertGreater(len(importances), 0)
        self.assertAlmostEqual(float(importances["importance"].sum()), 1.0, places=6)

    def test_training_rejects_missing_required_columns(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            train_model(self.data.drop(columns=["smoker"]))


if __name__ == "__main__":
    unittest.main()
