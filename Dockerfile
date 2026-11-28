FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

# Same MLflow version the model was logged with.
RUN pip install --no-cache-dir "mlflow==2.22.5" "sqlalchemy<2.1" fastapi uvicorn

COPY app/ app/

# Where the model comes from. The token is NOT a build arg: it is passed as a build secret.
ARG MLFLOW_TRACKING_URI=https://dagshub.com/ALIRH/mlflow-with-dagshub.mlflow
ARG MLFLOW_TRACKING_USERNAME=ALIRH
ARG MODEL_NAME=RandomForestDigits
# Changes on every CI run, so the model download below is never taken from the build cache.
ARG MODEL_REFRESH=manual

# Fetch the latest registered model from DagsHub, then install the exact libraries it was trained with.
RUN --mount=type=secret,id=dagshub_token \
    echo "Model refresh: ${MODEL_REFRESH}" && \
    python app/fetch_model.py /app/model && \
    pip install --no-cache-dir -r "$(dirname "$(find /app/model -name MLmodel | head -1)")/requirements.txt"

ENV MODEL_INFO=/app/model/model_info.json
EXPOSE 8000
CMD ["uvicorn", "main:app", "--app-dir", "app", "--host", "0.0.0.0", "--port", "8000"]
