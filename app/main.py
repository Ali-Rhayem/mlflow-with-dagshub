"""FastAPI app serving the model that was fetched from DagsHub when the image was built.

Single endpoint:
    POST /predict  {"inputs": [[64 pixel values], ...]}  ->  {"predictions": [digit, ...], ...}
"""
import json
import os
from pathlib import Path

import mlflow.sklearn
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_INFO = json.loads(Path(os.environ.get("MODEL_INFO", "/app/model/model_info.json")).read_text())
model = mlflow.sklearn.load_model(MODEL_INFO["path"])
N_FEATURES = getattr(model, "n_features_in_", None)

# Docs pages are switched off so the app exposes /predict only.
app = FastAPI(title="Digits classifier", docs_url=None, redoc_url=None, openapi_url=None)


class PredictRequest(BaseModel):
    inputs: list[list[float]]  # one row per image: 8x8 pixel intensities (0-16), flattened


@app.post("/predict")
def predict(request: PredictRequest):
    if not request.inputs:
        raise HTTPException(status_code=422, detail="inputs must contain at least one row")
    if N_FEATURES and any(len(row) != N_FEATURES for row in request.inputs):
        raise HTTPException(status_code=422, detail=f"each row must contain {N_FEATURES} values")
    predictions = model.predict(np.asarray(request.inputs, dtype=float))
    return {
        "predictions": [int(p) for p in predictions],
        "model_name": MODEL_INFO["model_name"],
        "model_version": MODEL_INFO["model_version"],
    }
