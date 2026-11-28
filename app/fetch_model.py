"""Build-time step: download the latest registered version of the model from DagsHub (MLflow).

Run by the Dockerfile while the image builds:
    python app/fetch_model.py /app/model

Reads MLFLOW_TRACKING_URI, MLFLOW_TRACKING_USERNAME and MODEL_NAME from the environment.
The DagsHub token comes from the Docker build secret "dagshub_token" (or MLFLOW_TRACKING_PASSWORD),
so it is never stored in the image.
"""
import json
import os
import sys
from pathlib import Path

import mlflow
from mlflow import MlflowClient

SECRET_FILE = Path("/run/secrets/dagshub_token")

model_name = os.environ.get("MODEL_NAME", "RandomForestDigits")
destination = Path(sys.argv[1] if len(sys.argv) > 1 else "model")

if SECRET_FILE.exists():
    os.environ["MLFLOW_TRACKING_PASSWORD"] = SECRET_FILE.read_text().strip()
if not os.environ.get("MLFLOW_TRACKING_URI"):
    sys.exit("MLFLOW_TRACKING_URI is not set")
if os.environ["MLFLOW_TRACKING_URI"].startswith("http") and not os.environ.get("MLFLOW_TRACKING_PASSWORD"):
    sys.exit("No DagsHub token: pass it as the build secret 'dagshub_token'")

mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
client = MlflowClient()

try:
    versions = client.search_model_versions(f"name='{model_name}'")
except Exception:  # servers without the search endpoint
    versions = client.get_registered_model(model_name).latest_versions
if not versions:
    sys.exit(f"No registered versions of model '{model_name}'")
latest = max(versions, key=lambda version: int(version.version))

mlflow.artifacts.download_artifacts(
    artifact_uri=f"models:/{model_name}/{latest.version}", dst_path=str(destination))
model_dir = next(destination.rglob("MLmodel")).parent  # folder holding the MLflow model

info = {"model_name": model_name, "model_version": str(latest.version),
        "run_id": latest.run_id, "path": str(model_dir.resolve())}
(destination / "model_info.json").write_text(json.dumps(info, indent=2))
print(f"Fetched {model_name} version {latest.version} (run {latest.run_id}) into {model_dir}")
