import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import json

import joblib
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

from api.main import app
from src.inference import ChurnPredictor


class TestAPI(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        folder = Path(self.tmp.name)
        x = pd.DataFrame({"age": [18, 30, 45, 60], "contract": ["M", "Y", "M", "Y"]})
        preprocess = ColumnTransformer([
            ("num", Pipeline([("imputer", SimpleImputer()), ("scaler", StandardScaler())]), ["age"]),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore"))]), ["contract"])
        ])
        model = Pipeline([("preprocessor", preprocess), ("model", LogisticRegression())]).fit(x, [0, 0, 1, 1])
        joblib.dump({"pipeline": model, "threshold": 0.5, "features": list(x), "model_name": "test fixture"}, folder / "churn_model.joblib")
        (folder / "feature_schema.json").write_text(json.dumps({"age": {"type": "number", "default": 37.5}, "contract": {"type": "category", "values": ["M", "Y"]}}))
        self.predictor = ChurnPredictor(folder)
        self.patch = patch("api.main.get_predictor", return_value=self.predictor)
        self.patch.start()
        self.client = TestClient(app)

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def test_health_schema(self):
        self.assertEqual(self.client.get("/health").status_code, 200)
        self.assertEqual(self.client.get("/schema").json()["features"], ["age", "contract"])

    def test_single(self):
        r = self.client.post("/predict", json={"age": 40, "contract": "Y"})
        self.assertEqual(r.status_code, 200)
        score = r.json()["risk_score"]
        self.assertTrue(0 <= score <= 1)
        self.assertEqual(r.json()["prediction"], int(score >= 0.5))

    def test_bad_inputs(self):
        for record in [{"age": 40}, {"age": "bad", "contract": "Y"}, {"age": 40, "contract": "unknown"}]:
            self.assertEqual(self.client.post("/predict", json=record).status_code, 422)

    def test_batch(self):
        r = self.client.post("/predict/batch", json={"customers": [{"age": 40, "contract": "Y"}, {"age": 22, "contract": "M"}]})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(r.json()["predictions"]), 2)

if __name__ == "__main__":
    unittest.main()
