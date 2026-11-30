"""Download one month of NYC TLC trip data into data/raw/ (DVC `download` stage).

Usage:
    uv run python -m src.download_data --year 2024 --month 1
"""

import click

from src.preprocess import download_data


@click.command()
@click.option("--year", default=2024, show_default=True, type=int)
@click.option("--month", default=1, show_default=True, type=click.IntRange(1, 12))
@click.option("--color", default="green", show_default=True)
def main(year: int, month: int, color: str) -> None:
    """Fetch the monthly parquet file from the public TLC bucket."""
    path = download_data(year, month, color)
    click.echo(f"Data available at {path}")


if __name__ == "__main__":
    main()
