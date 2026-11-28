# mlflow-with-dagshub

AIDE502 Assignment 4: DVC with Azure Blob Storage, MLflow tracking on DagsHub, and a FastAPI app
that serves the trained model from a Docker image built by GitHub Actions.

- DagsHub (MLflow experiments and model registry): https://dagshub.com/ALIRH/mlflow-with-dagshub
- `MLFlowSetup.ipynb` trains two RandomForest models on the digits dataset, logs them to
  DagsHub and registers the best one as `RandomForestDigits`.

## Model API

| File | What it does |
|---|---|
| `app/fetch_model.py` | Runs during `docker build`: downloads the latest registered version of `RandomForestDigits` from DagsHub through MLflow |
| `app/main.py` | FastAPI app with a single endpoint, `POST /predict` |
| `Dockerfile` | Builds the image; the DagsHub token is passed as a build secret, so it is not stored in the image |
| `.github/workflows/build.yml` | On every push to `main` (or a manual run): builds the image, smoke-tests `/predict`, pushes it to `ghcr.io/ali-rhayem/mlflow-with-dagshub` |

The workflow needs one repository secret, `DAGSHUB_TOKEN` (your DagsHub access token).

### Request

```bash
curl -X POST http://localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"inputs": [[0, 0, 5, 13, 9, 1, 0, 0, 0, 0, 13, 15, 10, 15, 5, 0, 0, 3, 15, 2, 0, 11, 8, 0, 0, 4, 12, 0, 0, 8, 8, 0, 0, 5, 8, 0, 0, 9, 8, 0, 0, 4, 11, 0, 1, 12, 7, 0, 0, 2, 14, 5, 10, 12, 0, 0, 0, 0, 6, 13, 10, 0, 0, 0]]}'
# {"predictions": [0], "model_name": "RandomForestDigits", "model_version": "1"}
```

Each row is one 8x8 image flattened to 64 pixel values (0 to 16).

### Build and run locally

```bash
export DAGSHUB_TOKEN=<your DagsHub token>
docker build --secret id=dagshub_token,env=DAGSHUB_TOKEN -t digits-api .
docker run -p 8000:8000 digits-api
```
