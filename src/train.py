"""Train the green-taxi trip-duration model and track it with MLflow.

Usage:
    uv run dvc repro                                  # preferred: uses params.yaml
    uv run python -m src.train --year 2024 --month 1  # direct run
"""

import hashlib
import json
import logging
import os
import subprocess
from pathlib import Path

import click
import joblib
import mlflow
import pandas as pd
from dotenv import load_dotenv
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline

from src.preprocess import (
    FEATURES,
    ROOT_DIR,
    TARGET,
    data_path,
    download_data,
    load_data,
    preprocess,
    to_records,
)

MODEL_DIR = ROOT_DIR / "models"
MODEL_PATH = MODEL_DIR / "model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
REPORTS_DIR = ROOT_DIR / "reports"
METRICS_PATH = REPORTS_DIR / "train_metrics.json"

EXPERIMENT_NAME = "green-taxi-monitoring"
REGISTERED_MODEL_NAME = "green-taxi-ride-duration"
MODEL_ALIAS = "production"
TEST_SIZE = 0.2
RANDOM_STATE = 42

logging.getLogger("mlflow.utils").setLevel(logging.WARNING)


def split_data(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split preprocessed data into train and test sets."""
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def file_md5(path: Path) -> str:
    """MD5 of a file (the same hash DVC uses for it in .dvc/cache)."""
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit() -> str:
    """Current git commit, or 'unknown' outside a git checkout."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT_DIR, text=True
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def build_pipeline() -> Pipeline:
    """One-hot encode zones with DictVectorizer, then fit a linear regression."""
    return make_pipeline(DictVectorizer(), LinearRegression())


def evaluate(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series) -> float:
    """Return the RMSE (minutes) of the pipeline on the given data."""
    y_pred = pipeline.predict(to_records(X))
    return float(root_mean_squared_error(y, y_pred))


def save_model(pipeline: Pipeline, metadata: dict) -> Path:
    """Persist the pipeline and its metadata to models/."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2))
    return MODEL_PATH


def setup_mlflow() -> None:
    """Point MLflow at the tracking URI from .env and select the experiment."""
    load_dotenv(ROOT_DIR / ".env")
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(EXPERIMENT_NAME)


def register_model(model_info, run_id: str) -> str:
    """Register the logged model and point the production alias at it."""
    client = MlflowClient()
    try:
        client.create_registered_model(
            name=REGISTERED_MODEL_NAME,
            tags={"framework": "scikit-learn"},
            description="Model to predict ride duration in NYC",
        )
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
    mv = client.create_model_version(
        name=REGISTERED_MODEL_NAME,
        source=model_info.model_uri,
        model_id=model_info.model_id,
        run_id=run_id,
    )
    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME, version=mv.version, alias=MODEL_ALIAS
    )
    return mv.version


def train(
    year: int,
    month: int,
    color: str = "green",
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    register: bool = True,
) -> dict:
    """Run the full pipeline: data -> preprocess -> train -> evaluate -> save -> log."""
    raw_path = data_path(year, month, color)
    if not raw_path.exists():
        raw_path = download_data(year, month, color)
    raw_df = load_data(raw_path)
    data_md5 = file_md5(raw_path)
    df = preprocess(raw_df)
    X_train, X_test, y_train, y_test = split_data(df, test_size, random_state)

    setup_mlflow()
    with mlflow.start_run() as run:
        mlflow.set_tags(
            {
                "model": "linear regression",
                "dataset": f"{color}-taxi",
                "year": year,
                "month": month,
                "features": FEATURES,
                "target": TARGET,
                "git_commit": git_commit(),
                "data_md5": data_md5,
            }
        )
        mlflow.log_params(
            {
                "color": color,
                "year": year,
                "month": month,
                "test_size": test_size,
                "random_state": random_state,
                "model_type": "DictVectorizer+LinearRegression",
            }
        )
        # Use the DVC md5 as the dataset digest so MLflow and dvc.lock agree.
        mlflow.log_input(
            mlflow.data.from_pandas(
                raw_df.head(0),
                source=str(raw_path.relative_to(ROOT_DIR)),
                name=raw_path.name,
                digest=data_md5,
            ),
            context="training",
        )

        pipeline = build_pipeline()
        pipeline.fit(to_records(X_train), y_train)
        rmse = evaluate(pipeline, X_test, y_test)

        mlflow.log_metrics(
            {"rmse": rmse, "train_rows": len(X_train), "test_rows": len(X_test)}
        )
        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline, name="mlflow-model", serialization_format="skops"
        )

        metrics = {
            "rmse": round(rmse, 4),
            "train_rows": len(X_train),
            "test_rows": len(X_test),
        }
        metadata = {
            "features": FEATURES,
            "target": TARGET,
            "dataset": raw_path.name,
            "data_md5": data_md5,
            "mlflow_run_id": run.info.run_id,
            **metrics,
        }
        if register:
            metadata["model_version"] = register_model(model_info, run.info.run_id)

        save_model(pipeline, metadata)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n")
        mlflow.log_artifact(str(METADATA_PATH), artifact_path="metadata")
        mlflow.log_artifact(str(METRICS_PATH), artifact_path="reports")

    return metadata


@click.command()
@click.option("--year", default=2024, show_default=True, type=int)
@click.option("--month", default=1, show_default=True, type=click.IntRange(1, 12))
@click.option("--color", default="green", show_default=True)
@click.option("--test-size", default=TEST_SIZE, show_default=True, type=float)
@click.option("--random-state", default=RANDOM_STATE, show_default=True, type=int)
@click.option(
    "--register/--no-register",
    default=True,
    show_default=True,
    help="Register the model in the MLflow registry with the production alias.",
)
def main(
    year: int,
    month: int,
    color: str,
    test_size: float,
    random_state: int,
    register: bool,
) -> None:
    """Train the trip-duration model on one month of taxi data."""
    metadata = train(year, month, color, test_size, random_state, register)
    click.echo(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
