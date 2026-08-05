"""
Real-time steel plant sensor simulator.

Generates realistic sensor readings based on distributions learned from the
training dataset (EDA notebook). Supports both batch generation and a streaming
generator that yields one reading at a time — mimicking a live sensor feed.

Usage:
    sim = SteelPlantSimulator(seed=42)

    # One-shot batch
    df = sim.generate_batch(n=100)

    # Real-time stream (1 reading/sec, stops after 60 readings)
    for reading in sim.stream(interval_seconds=1.0, max_readings=60):
        print(reading)

    # Inject a guaranteed failure scenario
    reading = sim.generate_failure_reading()
"""

import time 

from typing import Generators, optional
import time 
import numpy as np
import pandas as pd 


import time
from typing import Generator, Optional

import numpy as np
import pandas as pd
from loguru import logger

# -------------------------------------------------------------------
# Statistical distributions derived from EDA on 136,429 training rows
# -------------------------------------------------------------------
_SENSOR_PARAMS = {
    "Air temperature [K]":     {"mean": 299.86, "std": 1.86,  "lo": 295.3, "hi": 304.4},
    "Process temperature [K]": {"mean": 309.94, "std": 1.39,  "lo": 305.8, "hi": 313.8},
    "Rotational speed [rpm]":  {"mean": 1520.0, "std": 139.0, "lo": 1181,  "hi": 2886},
    "Torque [Nm]":             {"mean": 40.35,  "std": 8.50,  "lo": 3.8,   "hi": 76.6},
    "Tool wear [min]":         {"mean": 104.4,  "std": 64.0,  "lo": 0.0,   "hi": 253.0},
}

# Relative shifts when the machine is actually failing (from EDA comparisons)
_FAILURE_SHIFTS = {
    "Rotational speed [rpm]": -0.084,   # 8.4% lower
    "Torque [Nm]":            +0.295,   # 29.5% higher
    "Tool wear [min]":        +0.419,   # 41.9% higher
}

# Machine type distribution from training data: L=69.9%, M=23.6%, H=6.5%
_TYPE_CHOICES = ["L", "M", "H"]
_TYPE_PROBS   = [0.699, 0.236, 0.065]
_TYPE_ENCODE  = {"L": 0, "M": 1, "H": 2}

DEFAULT_FAILURE_RATE = 0.0157   # 1.57% — matches training data


class SteelPlantSimulator:
    """
    Simulates live sensor readings from a steel plant machine.

    Parameters
    ----------
    failure_rate : float
        Probability that any individual reading represents a failing machine.
        Default 0.0157 matches the real dataset.
    seed : int, optional
        Random seed for reproducibility.
    """

    def __init__(self, failure_rate: float = DEFAULT_FAILURE_RATE, seed: Optional[int] = None):
        self.failure_rate = failure_rate
        self._rng = np.random.default_rng(seed)
        self._counter = 0

    # ------------------------------------------------------------------
    # Core reading generator
    # ------------------------------------------------------------------

    def _sample_reading(self, force_failure: bool = False) -> dict:
        self._counter += 1
        is_failure = force_failure or (self._rng.random() < self.failure_rate)

        machine_type = self._rng.choice(_TYPE_CHOICES, p=_TYPE_PROBS)

        reading: dict = {
            "id":   self._counter,
            "Type": _TYPE_ENCODE[machine_type],
        }

        for sensor, params in _SENSOR_PARAMS.items():
            mean = params["mean"]
            if is_failure and sensor in _FAILURE_SHIFTS:
                mean = mean * (1.0 + _FAILURE_SHIFTS[sensor])
            value = float(self._rng.normal(mean, params["std"]))
            value = round(float(np.clip(value, params["lo"], params["hi"])), 2)
            reading[sensor] = value

        # Ground-truth label — used for offline evaluation / dashboard colouring
        reading["_simulated_failure"] = int(is_failure)
        return reading

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_batch(self, n: int) -> pd.DataFrame:
        """Generate n readings as a DataFrame."""
        logger.info(f"Generating batch of {n} simulated readings...")
        records = [self._sample_reading() for _ in range(n)]
        df = pd.DataFrame(records)
        n_fail = df["_simulated_failure"].sum()
        logger.info(f"Batch ready — {n_fail}/{n} simulated failures ({100*n_fail/n:.2f}%)")
        return df

    def generate_failure_reading(self) -> dict:
        """Force-generate a single reading that represents a failing machine."""
        return self._sample_reading(force_failure=True)

    def stream(
        self,
        interval_seconds: float = 1.0,
        max_readings: Optional[int] = None,
    ) -> Generator[dict, None, None]:
        """
        Yield one sensor reading at a time.

        Parameters
        ----------
        interval_seconds : float
            Pause between readings (set to 0 for no delay).
        max_readings : int, optional
            Stop after this many readings. None = infinite.
        """
        count = 0
        logger.info(
            f"Starting sensor stream "
            f"(interval={interval_seconds}s, max={max_readings or '∞'})"
        )
        while max_readings is None or count < max_readings:
            reading = self._sample_reading()
            yield reading
            count += 1
            if interval_seconds > 0:
                time.sleep(interval_seconds)
        logger.info(f"Stream finished after {count} readings.")


# ------------------------------------------------------------------
# Quick demo
# ------------------------------------------------------------------
if __name__ == "__main__":
    sim = SteelPlantSimulator(seed=42)

    print("=== Batch of 10 readings ===")
    df = sim.generate_batch(10)
    print(df.to_string(index=False))

    print("\n=== 5 readings via stream (no delay) ===")
    for r in sim.stream(interval_seconds=0, max_readings=5):
        status = "FAIL" if r["_simulated_failure"] else "OK  "
        print(f"[{status}] id={r['id']}  RPM={r['Rotational speed [rpm]']}  "
              f"Torque={r['Torque [Nm]']}  Wear={r['Tool wear [min]']}")

    print("\n=== Forced failure reading ===")
    f = sim.generate_failure_reading()
    print(f)