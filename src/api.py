"""Prediction API for the green-taxi trip-duration model.

Run locally:
    uv run uvicorn src.api:app --reload

Scope: this is a historical replay. ``trip_distance`` is the taximeter distance
measured during a completed trip, so predictions describe finished trips rather
than estimates available at pickup time.
"""

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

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

# NYC TLC taxi zones are numbered 1-265 (264/265 are "Unknown"/"Outside NYC").
MIN_ZONE_ID, MAX_ZONE_ID = 1, 265

logger = logging.getLogger(__name__)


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


def predict_duration(model: Any, trip: TripFeatures) -> float:
    """Apply the training-time feature preparation and predict one trip."""
    features = prepare_features(pd.DataFrame([trip.model_dump()]))
    return float(model.predict(to_records(features))[0])


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check."""
    return {"status": "ok"}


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
    return PredictionResponse(
        duration_minutes=round(duration, 2),
        model_version=None if version is None else str(version),
        mlflow_run_id=metadata.get("mlflow_run_id"),
    )
