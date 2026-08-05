"""
Prediction routes.

POST /predict          — single sensor reading
POST /predict/batch    — up to 1000 readings at once
POST /simulate         — generate N simulated readings and predict on them
GET  /simulate/stream  — Server-Sent Events: real-time simulated sensor feed
"""

import asyncio
import json
from datetime import datetime, timezone
from typing import Optional

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from loguru import logger

from src.api.cache import cache_get, cache_set, get_redis, make_key
from src.api.dependencies import get_predictor, get_simulator
from src.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    FailureModeResult,
    PredictionResponse,
    SimulateRequest,
    SimulateResponse,
    SensorInput,
)
from src.models.predict import FailurePredictor

router = APIRouter(tags=["predictions"])

FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF"]


# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------

def _row_to_response(row: pd.Series) -> PredictionResponse:
    """Convert a result DataFrame row into a PredictionResponse."""
    return PredictionResponse(
        machine_failure=bool(row["machine_failure_predicted"]),
        machine_failure_probability=float(row["machine_failure_probability"]),
        failure_modes={
            mode: FailureModeResult(
                predicted=bool(row[f"{mode}_predicted"]),
                probability=float(row[f"{mode}_probability"]),
            )
            for mode in FAILURE_MODES
        },
        timestamp=datetime.now(timezone.utc),
    )


def _predict_df(df: pd.DataFrame, predictor: FailurePredictor) -> list[PredictionResponse]:
    results_df = predictor.predict(df)
    return [_row_to_response(results_df.iloc[i]) for i in range(len(results_df))]


# -----------------------------------------------------------------------
# Single prediction
# -----------------------------------------------------------------------

@router.post("/predict", response_model=PredictionResponse, summary="Predict failure for one reading")
def predict_single(
    reading: SensorInput,
    predictor: FailurePredictor = Depends(get_predictor),
):
    redis = get_redis()
    cache_key = make_key("predict", reading.model_dump())

    cached = cache_get(redis, cache_key)
    if cached:
        logger.debug("Cache hit for single prediction")
        return PredictionResponse(**cached)

    df = pd.DataFrame([reading.to_row()])
    responses = _predict_df(df, predictor)
    result = responses[0]

    cache_set(redis, cache_key, result.model_dump(mode="json"))
    return result


# -----------------------------------------------------------------------
# Batch prediction
# -----------------------------------------------------------------------

@router.post("/predict/batch", response_model=BatchPredictionResponse, summary="Predict failure for multiple readings")
def predict_batch(
    request: BatchPredictionRequest,
    predictor: FailurePredictor = Depends(get_predictor),
):
    if not request.readings:
        raise HTTPException(status_code=400, detail="readings list is empty")

    df = pd.DataFrame([r.to_row() for r in request.readings])
    responses = _predict_df(df, predictor)

    n_fail = sum(1 for r in responses if r.machine_failure)
    return BatchPredictionResponse(
        total=len(responses),
        failures_detected=n_fail,
        failure_rate=round(n_fail / len(responses), 4),
        results=responses,
    )


# -----------------------------------------------------------------------
# Simulate batch
# -----------------------------------------------------------------------

@router.post("/simulate", response_model=SimulateResponse, summary="Generate simulated readings and predict")
def simulate_batch(
    request: SimulateRequest,
    predictor: FailurePredictor = Depends(get_predictor),
):
    sim = get_simulator(failure_rate=request.failure_rate, seed=request.seed)
    sim_df = sim.generate_batch(request.n)

    n_simulated_failures = int(sim_df["_simulated_failure"].sum())
    input_df = sim_df.drop(columns=["_simulated_failure"])

    responses = _predict_df(input_df, predictor)
    n_predicted_failures = sum(1 for r in responses if r.machine_failure)

    return SimulateResponse(
        n_generated=request.n,
        n_failures_simulated=n_simulated_failures,
        n_failures_predicted=n_predicted_failures,
        results=responses,
    )


# -----------------------------------------------------------------------
# Simulate stream (Server-Sent Events)
# -----------------------------------------------------------------------

@router.get("/simulate/stream", summary="Real-time SSE stream of simulated sensor predictions")
async def simulate_stream(
    failure_rate: float = Query(default=0.0157, ge=0.0, le=1.0),
    interval: float = Query(default=1.0, ge=0.1, le=10.0, description="Seconds between readings"),
    max_readings: Optional[int] = Query(default=None, ge=1, le=10000),
    seed: Optional[int] = Query(default=None),
    predictor: FailurePredictor = Depends(get_predictor),
):
    """
    Returns a Server-Sent Events stream.
    Each event is a JSON object with the sensor values and prediction results.

    Connect with:  curl -N "http://localhost:8000/simulate/stream?interval=1"
    Or EventSource in JavaScript.
    """
    sim = get_simulator(failure_rate=failure_rate, seed=seed)

    async def event_generator():
        count = 0
        for raw in sim.stream(interval_seconds=0, max_readings=max_readings):
            simulated_failure = raw.pop("_simulated_failure")
            df = pd.DataFrame([raw])

            try:
                results_df = predictor.predict(df)
                row = results_df.iloc[0]
                event = {
                    "id": int(raw["id"]),
                    "sensor": {k: v for k, v in raw.items() if k != "id"},
                    "machine_failure": bool(row["machine_failure_predicted"]),
                    "machine_failure_probability": float(row["machine_failure_probability"]),
                    "failure_modes": {
                        mode: {
                            "predicted": bool(row[f"{mode}_predicted"]),
                            "probability": float(row[f"{mode}_probability"]),
                        }
                        for mode in FAILURE_MODES
                    },
                    "simulated_failure_gt": bool(simulated_failure),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
            except Exception as e:
                logger.error(f"Stream prediction error: {e}")
                event = {"error": str(e), "id": raw.get("id")}

            yield f"data: {json.dumps(event)}\n\n"
            count += 1

            # Yield control and wait for the next interval
            await asyncio.sleep(interval)

        yield "data: {\"event\": \"stream_end\"}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
