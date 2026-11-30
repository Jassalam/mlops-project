"""Replay real taxi trips from a later month against the prediction API.

The model is trained on 2024-01; replaying 2024-02 simulates production traffic.
``--shift`` sends a deliberately distorted batch (longer trips concentrated in
a few zones) to demonstrate drift detection.

Usage:
    uv run python -m src.send_requests                       # 500 trips from 2024-02
    uv run python -m src.send_requests --shift --n 500       # shifted batch
"""

import click
import pandas as pd
import requests

from src.preprocess import FEATURES, ROOT_DIR, download_data, load_data, preprocess

MONITORING_DATA_DIR = ROOT_DIR / "data" / "monitoring"


def sample_trips(
    year: int, month: int, n: int, seed: int, color: str = "green"
) -> pd.DataFrame:
    """Sample n cleaned trips (features only) from a month of TLC data."""
    path = download_data(year, month, color, data_dir=MONITORING_DATA_DIR)
    df = preprocess(load_data(path))
    return df[FEATURES].sample(n=min(n, len(df)), random_state=seed)


def shift_trips(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Distort the batch: 2.5x longer trips, all from the 5 busiest pickup zones."""
    shifted = df.copy()
    shifted["trip_distance"] = (shifted["trip_distance"] * 2.5).clip(upper=100)
    top_zones = df["PULocationID"].value_counts().index[:5]
    shifted["PULocationID"] = (
        pd.Series(top_zones).sample(len(df), replace=True, random_state=seed).values
    )
    return shifted


def to_payloads(df: pd.DataFrame) -> list[dict]:
    """Convert feature rows into JSON payloads matching the API schema."""
    return [
        {
            "PULocationID": int(row.PULocationID),
            "DOLocationID": int(row.DOLocationID),
            "trip_distance": float(row.trip_distance),
        }
        for row in df.itertuples(index=False)
    ]


@click.command()
@click.option("--url", default="http://127.0.0.1:8000", show_default=True)
@click.option("--year", default=2024, show_default=True, type=int)
@click.option("--month", default=2, show_default=True, type=click.IntRange(1, 12))
@click.option("--n", "n_requests", default=500, show_default=True, type=int)
@click.option("--seed", default=0, show_default=True, type=int)
@click.option("--shift", is_flag=True, help="Send a deliberately shifted batch.")
def main(
    url: str, year: int, month: int, n_requests: int, seed: int, shift: bool
) -> None:
    """Send a batch of prediction requests to the API."""
    trips = sample_trips(year, month, n_requests, seed)
    if shift:
        trips = shift_trips(trips, seed)

    predictions = []
    with requests.Session() as session:
        for payload in to_payloads(trips):
            response = session.post(f"{url}/predict", json=payload, timeout=5)
            response.raise_for_status()
            predictions.append(response.json()["duration_minutes"])

    label = "shifted" if shift else "replay"
    mean = sum(predictions) / len(predictions)
    click.echo(
        f"Sent {len(predictions)} {label} requests from {year}-{month:02d}; "
        f"mean predicted duration {mean:.2f} min."
    )


if __name__ == "__main__":
    main()
