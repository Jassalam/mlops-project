"""Prediction API for the green-taxi trip-duration model.

Run locally:
    uv run uvicorn src.api:app --reload

Monitoring: Prometheus metrics are exposed on /metrics, and every successful
prediction is appended to monitoring/requests.csv for the Evidently report.

Scope: this is a historical replay. ``trip_distance`` is the taximeter distance
measured during a completed trip, so predictions describe finished trips rather
than estimates available at pickup time.
"""

import csv
import json
import logging
import threading
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, Field
from starlette.responses import Response

from src.preprocess import (
    FEATURES,
    MAX_DISTANCE_MILES,
    MIN_DISTANCE_MILES,
    ROOT_DIR,
    prepare_features,
    to_records,
)

MODEL_PATH = ROOT_DIR / "models" / "model.joblib"
METADATA_PATH = ROOT_DIR / "models" / "model_metadata.json"
REQUEST_LOG_PATH = ROOT_DIR / "monitoring" / "requests.csv"
REQUEST_LOG_FIELDS = ["timestamp", *FEATURES, "prediction", "model_version"]

# NYC TLC taxi zones are numbered 1-265 (264/265 are "Unknown"/"Outside NYC").
MIN_ZONE_ID, MAX_ZONE_ID = 1, 265

logger = logging.getLogger(__name__)
REQUEST_LOG_LOCK = threading.Lock()

# --- Prometheus metrics: system behaviour -----------------------------------
HTTP_REQUESTS = Counter(
    "taxi_api_http_requests_total",
    "HTTP requests handled by the API.",
    ["method", "path", "status"],
)
HTTP_LATENCY = Histogram(
    "taxi_api_http_request_duration_seconds",
    "HTTP request latency in seconds.",
    ["path"],
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1),
)
# --- Prometheus metrics: model behaviour ------------------------------------
PREDICTED_DURATION = Histogram(
    "taxi_api_predicted_duration_minutes",
    "Distribution of predicted trip durations.",
    buckets=(2, 5, 10, 15, 20, 30, 45, 60, 90),
)
INPUT_TRIP_DISTANCE = Histogram(
    "taxi_api_input_trip_distance_miles",
    "Distribution of the trip_distance feature received by /predict.",
    buckets=(0.5, 1, 2, 3, 5, 8, 12, 20, 50, 100),
)
MODEL_INFO = Gauge(
    "taxi_api_model_info",
    "Served model (value is always 1; metadata in labels).",
    ["model_version", "mlflow_run_id", "dataset"],
)
MODEL_RMSE = Gauge("taxi_api_model_rmse_minutes", "Test RMSE of the served model.")


class TripFeatures(BaseModel):
    """One completed trip, using the features the model was trained on."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [{"PULocationID": 74, "DOLocationID": 75, "trip_distance": 1.5}]
        }
    )

    PULocationID: int = Field(
        ..., ge=MIN_ZONE_ID, le=MAX_ZONE_ID, description="TLC pickup zone ID."
    )
    DOLocationID: int = Field(
        ..., ge=MIN_ZONE_ID, le=MAX_ZONE_ID, description="TLC drop-off zone ID."
    )
    trip_distance: float = Field(
        ...,
        ge=MIN_DISTANCE_MILES,
        le=MAX_DISTANCE_MILES,
        allow_inf_nan=False,
        description="Taximeter distance in miles, measured during the trip.",
    )


class PredictionResponse(BaseModel):
    """Predicted trip duration plus the model that produced it."""

    duration_minutes: float = Field(..., description="Predicted trip duration.")
    model_version: str | None = Field(
        None, description="MLflow registry version of the served model."
    )
    mlflow_run_id: str | None = Field(None, description="MLflow run that trained it.")


def load_model(
    model_path: Path = MODEL_PATH, metadata_path: Path = METADATA_PATH
) -> tuple[Any, dict[str, Any]]:
    """Load the trained pipeline and its metadata written by src/train.py."""
    missing = [p for p in (model_path, metadata_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing model files {[str(p) for p in missing]}. "
            "Run `uv run dvc repro` first."
        )
    model = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("features") != FEATURES:
        raise ValueError(
            f"Model was trained on {metadata.get('features')}, API expects {FEATURES}."
        )
    return model, metadata


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup and keep it on app.state."""
    app.state.model, app.state.metadata = load_model()
    record_model_metrics(app.state.metadata)
    logger.info("Loaded model version %s", app.state.metadata.get("model_version"))
    yield


app = FastAPI(
    title="Green Taxi Trip Duration API",
    version="1.0.0",
    description=(
        "Predicts NYC green-taxi trip duration (minutes) from pickup zone, "
        "drop-off zone and taximeter distance. Historical replay: "
        "`trip_distance` is measured during the trip, not known at pickup."
    ),
    lifespan=lifespan,
)


@app.middleware("http")
async def track_requests(request: Request, call_next):
    """Count requests and measure latency for every endpoint except /metrics."""
    path = request.url.path
    if path == "/metrics":
        return await call_next(request)
    start = perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        HTTP_LATENCY.labels(path=path).observe(perf_counter() - start)
        HTTP_REQUESTS.labels(method=request.method, path=path, status=status).inc()


def record_model_metrics(metadata: dict[str, Any]) -> None:
    """Publish the served model's identity and offline RMSE as gauges."""
    MODEL_INFO.clear()
    MODEL_INFO.labels(
        model_version=str(metadata.get("model_version", "unknown")),
        mlflow_run_id=str(metadata.get("mlflow_run_id", "unknown")),
        dataset=str(metadata.get("dataset", "unknown")),
    ).set(1)
    if "rmse" in metadata:
        MODEL_RMSE.set(metadata["rmse"])


def append_request_log(trip: "TripFeatures", prediction: float, version: Any) -> None:
    """Append one prediction to the CSV used by the Evidently report."""
    row = {
        "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds"),
        **trip.model_dump(),
        "prediction": prediction,
        "model_version": version,
    }
    with REQUEST_LOG_LOCK:
        REQUEST_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        new_file = not REQUEST_LOG_PATH.exists()
        with REQUEST_LOG_PATH.open("a", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=REQUEST_LOG_FIELDS)
            if new_file:
                writer.writeheader()
            writer.writerow(row)


def predict_duration(model: Any, trip: TripFeatures) -> float:
    """Apply the training-time feature preparation and predict one trip."""
    features = prepare_features(pd.DataFrame([trip.model_dump()]))
    return float(model.predict(to_records(features))[0])


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check."""
    return {"status": "ok"}


@app.get("/metrics")
def metrics() -> Response:
    """Prometheus scrape endpoint."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/model")
def model_info(request: Request) -> dict[str, Any]:
    """Metadata of the served model (dataset, RMSE, MLflow run and version)."""
    return request.app.state.metadata


@app.post("/predict", response_model=PredictionResponse)
def predict(trip: TripFeatures, request: Request) -> PredictionResponse:
    """Predict the duration of a single trip in minutes."""
    metadata = request.app.state.metadata
    try:
        duration = predict_duration(request.app.state.model, trip)
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction unavailable") from exc
    version = metadata.get("model_version")
    PREDICTED_DURATION.observe(duration)
    INPUT_TRIP_DISTANCE.observe(trip.trip_distance)
    try:
        append_request_log(trip, round(duration, 4), version)
    except OSError:
        # Monitoring must never break serving.
        logger.exception("Could not write request log")
    return PredictionResponse(
        duration_minutes=round(duration, 2),
        model_version=None if version is None else str(version),
        mlflow_run_id=metadata.get("mlflow_run_id"),
    )
