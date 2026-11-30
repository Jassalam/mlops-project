"""Download, load and clean NYC Green Taxi trip data for the duration model.

This is a historical replay: ``trip_distance`` is the taximeter distance measured
during the trip, so it is not available at pickup time.
"""

from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "raw"
DATA_URL_TEMPLATE = (
    "https://d37ci6vzurychx.cloudfront.net/trip-data/"
    "{color}_tripdata_{year}-{month:02d}.parquet"
)

CATEGORICAL_FEATURES = ["PULocationID", "DOLocationID"]
NUMERICAL_FEATURES = ["trip_distance"]
FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
TARGET = "duration"

MIN_DURATION_MIN, MAX_DURATION_MIN = 1, 60
MIN_DISTANCE_MILES, MAX_DISTANCE_MILES = 0.1, 100


def data_path(
    year: int, month: int, color: str = "green", data_dir: Path = DATA_DIR
) -> Path:
    """Return the local path of one monthly trip-data file."""
    return data_dir / f"{color}_tripdata_{year}-{month:02d}.parquet"


def download_data(
    year: int, month: int, color: str = "green", data_dir: Path = DATA_DIR
) -> Path:
    """Download one month of trip data unless it is already present."""
    path = data_path(year, month, color, data_dir)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = DATA_URL_TEMPLATE.format(color=color, year=year, month=month)
        urlretrieve(url, path)
    return path


def load_data(path: Path) -> pd.DataFrame:
    """Read a raw trip-data parquet file."""
    return pd.read_parquet(path)


def add_duration(df: pd.DataFrame) -> pd.DataFrame:
    """Add the trip duration in minutes from the Green Taxi timestamps."""
    df = df.copy()
    df[TARGET] = (
        df["lpep_dropoff_datetime"] - df["lpep_pickup_datetime"]
    ).dt.total_seconds() / 60
    return df


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cast location IDs to strings so they are treated as categories.

    Used both for training data and for inference inputs.
    """
    df = df.copy()
    df[CATEGORICAL_FEATURES] = df[CATEGORICAL_FEATURES].astype(str)
    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Compute duration, drop outliers and keep only model columns."""
    df = add_duration(df)
    df = df[df[TARGET].between(MIN_DURATION_MIN, MAX_DURATION_MIN)]
    df = df[df["trip_distance"].between(MIN_DISTANCE_MILES, MAX_DISTANCE_MILES)]
    df = prepare_features(df)
    return df[FEATURES + [TARGET]].reset_index(drop=True)


def to_records(df: pd.DataFrame) -> list[dict]:
    """Convert feature rows to the dict format expected by DictVectorizer."""
    return df[FEATURES].to_dict(orient="records")
