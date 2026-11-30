"""Smoke-test the prediction API in-process (no server needed).

Usage:
    uv run python -m src.check_api
"""

import asyncio

import httpx
import joblib

from src import api

EXAMPLE_TRIP = {"PULocationID": 74, "DOLocationID": 75, "trip_distance": 1.5}


async def check_api() -> None:
    """Exercise health, model info, prediction and input validation."""
    # ASGITransport does not run the lifespan, so load the model explicitly.
    api.app.state.model, api.app.state.metadata = api.load_model()
    expected = api.predict_duration(
        joblib.load(api.MODEL_PATH), api.TripFeatures(**EXAMPLE_TRIP)
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as client:
        health = await client.get("/health")
        assert health.status_code == 200, health.text
        assert health.json() == {"status": "ok"}

        info = await client.get("/model")
        assert info.status_code == 200, info.text
        assert info.json()["features"] == api.FEATURES

        prediction = await client.post("/predict", json=EXAMPLE_TRIP)
        assert prediction.status_code == 200, prediction.text
        body = prediction.json()
        assert 1 <= body["duration_minutes"] <= 60, body
        assert body["duration_minutes"] == round(expected, 2), body

        for bad in (
            {**EXAMPLE_TRIP, "trip_distance": -1},
            {**EXAMPLE_TRIP, "PULocationID": 999},
            {"PULocationID": 74, "DOLocationID": 75},
        ):
            invalid = await client.post("/predict", json=bad)
            assert invalid.status_code == 422, (bad, invalid.text)

    print(f"API checks passed: health, model info, prediction {body}, HTTP 422.")


if __name__ == "__main__":
    asyncio.run(check_api())
