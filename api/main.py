from functools import lru_cache
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.inference import ChurnPredictor

app = FastAPI(title="Customer Churn Risk API", version="1.0.0",
              description="Synthetic-data portfolio demo. Scores are not calibrated probabilities.")


@lru_cache
def get_predictor():
    return ChurnPredictor()


def ready():
    try:
        return get_predictor()
    except (OSError, ValueError, ImportError) as exc:
        raise HTTPException(503, detail="Model unavailable. Check artifacts and dependencies.") from exc


class BatchRequest(BaseModel):
    customers: list[dict[str, Any]] = Field(min_length=1, max_length=1000)


@app.get("/health")
def health():
    model = ready()
    return {"status": "ok", "model": model.model_name, "threshold": model.threshold}


@app.get("/schema")
def schema():
    model = ready()
    return {"features": model.features, "fields": model.schema}


@app.post("/predict")
def predict(customer: dict[str, Any]):
    try:
        return ready().predict_many([customer])[0]
    except ValueError as exc:
        raise HTTPException(422, detail=str(exc)) from exc


@app.post("/predict/batch")
def predict_batch(batch: BatchRequest):
    try:
        return {"predictions": ready().predict_many(batch.customers)}
    except ValueError as exc:
        raise HTTPException(422, detail=str(exc)) from exc
