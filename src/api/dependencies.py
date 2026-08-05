"""
FastAPI dependency providers.

FailurePredictor is loaded once at startup and reused across all requests.
SteelPlantSimulator is lightweight — created per-request with caller-supplied params.
"""

from functools import lru_cache

from src.data.simulator import SteelPlantSimulator
from src.models.predict import FailurePredictor


@lru_cache(maxsize=1)
def get_predictor() -> FailurePredictor:
    """Singleton — loads all pkl models from disk exactly once."""
    return FailurePredictor()


def get_simulator(failure_rate: float = 0.0157, seed: int | None = None) -> SteelPlantSimulator:
    """Create a fresh simulator with the given parameters."""
    return SteelPlantSimulator(failure_rate=failure_rate, seed=seed)
