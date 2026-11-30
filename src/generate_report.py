"""Build an Evidently drift report from the API request log.

Reference: a sample of the training month (features + model predictions).
Current:   the logged API requests (features + predictions served).

Usage:
    uv run python -m src.generate_report                 # all logged requests
    uv run python -m src.generate_report --last 500      # most recent batch only
"""

import json
from pathlib import Path

import click
import joblib
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset, DataSummaryPreset

from src.api import METADATA_PATH, MODEL_PATH, REQUEST_LOG_PATH
from src.preprocess import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERICAL_FEATURES,
    ROOT_DIR,
    data_path,
    load_data,
    preprocess,
    to_records,
)

REPORT_DIR = ROOT_DIR / "monitoring" / "reports"
REFERENCE_SAMPLE_SIZE = 5000
MIN_CURRENT_ROWS = 30
PREDICTION = "prediction"
# Pickup/drop-off zones have ~250 categories, so a few hundred requests from an
# unchanged distribution already give Jensen-Shannon distances of ~0.18-0.24
# (checked by replaying a held-out sample of the training month). The default
# 0.1 threshold would flag drift on every batch; 0.3 sits above that noise floor.
ZONE_DRIFT_THRESHOLD = 0.3

DATA_DEFINITION = DataDefinition(
    numerical_columns=NUMERICAL_FEATURES + [PREDICTION],
    categorical_columns=CATEGORICAL_FEATURES,
)


def reference_data(seed: int = 42) -> pd.DataFrame:
    """Sample the training month and score it with the served model."""
    metadata = json.loads(METADATA_PATH.read_text())
    raw_path = data_path_from_metadata(metadata)
    df = preprocess(load_data(raw_path))
    df = df.sample(n=min(REFERENCE_SAMPLE_SIZE, len(df)), random_state=seed)
    model = joblib.load(MODEL_PATH)
    df[PREDICTION] = model.predict(to_records(df))
    return df[FEATURES + [PREDICTION]].reset_index(drop=True)


def data_path_from_metadata(metadata: dict) -> Path:
    """Locate the training parquet named in the model metadata."""
    # dataset looks like "green_tripdata_2024-01.parquet"
    color, _, period = Path(metadata["dataset"]).stem.split("_")
    year, month = period.split("-")
    return data_path(int(year), int(month), color)


def current_data(last: int | None = None) -> pd.DataFrame:
    """Load logged API requests (optionally only the most recent rows)."""
    if not REQUEST_LOG_PATH.exists():
        raise click.ClickException(
            f"{REQUEST_LOG_PATH} not found. Send requests first: "
            "uv run python -m src.send_requests"
        )
    df = pd.read_csv(REQUEST_LOG_PATH)
    if last:
        df = df.tail(last)
    if len(df) < MIN_CURRENT_ROWS:
        raise click.ClickException(
            f"Only {len(df)} logged requests; send at least {MIN_CURRENT_ROWS}."
        )
    df[CATEGORICAL_FEATURES] = df[CATEGORICAL_FEATURES].astype(str)
    return df[FEATURES + [PREDICTION]].reset_index(drop=True)


def drift_summary(snapshot_dict: dict) -> dict:
    """Extract the drifted-column share and per-column drift tests."""
    summary: dict = {"columns": {}}
    for metric in snapshot_dict["metrics"]:
        config, value = metric["config"], metric["value"]
        kind = config["type"].rsplit(":", 1)[-1]
        if kind == "DriftedColumnsCount":
            summary["drifted_columns"] = int(value["count"])
            summary["drifted_share"] = round(float(value["share"]), 4)
        elif kind == "ValueDrift":
            method, threshold = config["method"], config["threshold"]
            score = float(value)
            # p-value tests drift below the threshold; distances drift above it.
            drifted = score < threshold if "p_value" in method else score >= threshold
            summary["columns"][config["column"]] = {
                "method": method,
                "score": round(score, 4),
                "threshold": threshold,
                "drift_detected": drifted,
            }
    return summary


@click.command()
@click.option("--last", type=int, default=None, help="Only use the last N requests.")
@click.option("--name", default="drift_report", show_default=True)
def main(last: int | None, name: str) -> None:
    """Compare logged requests with the training reference and save the report."""
    reference = Dataset.from_pandas(reference_data(), data_definition=DATA_DEFINITION)
    current_df = current_data(last)
    current = Dataset.from_pandas(current_df, data_definition=DATA_DEFINITION)

    report = Report(
        metrics=[
            DataDriftPreset(cat_threshold=ZONE_DRIFT_THRESHOLD),
            DataSummaryPreset(),
        ]
    )
    snapshot = report.run(reference_data=reference, current_data=current)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    html_path = REPORT_DIR / f"{name}.html"
    json_path = REPORT_DIR / f"{name}.json"
    snapshot.save_html(str(html_path))
    summary = {"current_rows": len(current_df), **drift_summary(snapshot.dict())}
    json_path.write_text(json.dumps(summary, indent=2) + "\n")

    click.echo(json.dumps(summary, indent=2))
    click.echo(f"Wrote {html_path} and {json_path}")


if __name__ == "__main__":
    main()
