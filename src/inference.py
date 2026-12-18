"""Load only your own trusted Kaggle model artifacts."""
import json
import math
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class ChurnPredictor:
    def __init__(self, model_dir=ROOT / "models"):
        model_dir = Path(model_dir)
        bundle = joblib.load(model_dir / "churn_model.joblib")
        self.pipeline = bundle["pipeline"]
        self.features = list(bundle["features"])
        self.threshold = float(bundle["threshold"])
        self.model_name = bundle["model_name"]
        self.schema = json.loads(
            (model_dir / "feature_schema.json").read_text(encoding="utf-8")
        )
        if set(self.features) != set(self.schema):
            raise ValueError("Model feature list and schema disagree")
        # Recover fitted native category types from the saved training pipeline.
        pre = self.pipeline.named_steps["preprocessor"]
        cat = next((t for t in pre.transformers_ if t[0] == "cat"), None)
        self.categories = {}
        if cat:
            _, transformer, columns = cat
            encoder = transformer.named_steps["encoder"]
            for col, values in zip(columns, encoder.categories_):
                native = [v.item() if hasattr(v, "item") else v for v in values]
                self.categories[col] = {str(v): v for v in native}
                self.schema[col]["values"] = list(self.categories[col])
        if not 0 <= self.threshold <= 1:
            raise ValueError("Invalid model threshold")

    def normalize(self, record):
        missing = set(self.features) - set(record)
        extra = set(record) - set(self.features)
        if missing or extra:
            raise ValueError(f"Missing fields: {sorted(missing)}; unexpected: {sorted(extra)}")
        result = {}
        for col in self.features:
            value = record[col]
            if value is None:
                result[col] = float("nan")
            elif self.schema[col]["type"] == "number":
                if isinstance(value, bool):
                    raise ValueError(f"{col} must be numeric")
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    raise ValueError(f"{col} must be numeric") from None
                if not math.isfinite(value):
                    raise ValueError(f"{col} must be finite or null")
                result[col] = value
            else:
                options = self.categories.get(col, {})
                key = str(value)
                if key not in options:
                    raise ValueError(f"{col}: unknown category {key!r}")
                result[col] = options[key]
        return result

    def predict_many(self, records):
        frame = pd.DataFrame([self.normalize(r) for r in records], columns=self.features)
        scores = self.pipeline.predict_proba(frame)[:, 1]
        return [
            {"prediction": int(score >= self.threshold),
             "label": "Churn risk detected" if score >= self.threshold else "Below risk threshold",
             "risk_score": float(score), "threshold": self.threshold,
             "model": self.model_name}
            for score in scores
        ]
