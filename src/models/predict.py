"""
Two-stage failure prediction pipeline.

Stage 1 — Machine Failure (Model 1 / LightGBM):
    Given raw sensor readings, predict whether the machine will fail.

Stage 2 — Failure Mode (Model 2 / mode-specific classifiers):
    For each row predicted as a failure, identify the root cause:
    TWF (Tool Wear), HDF (Heat Dissipation), PWF (Power/Process), OSF (Overstrain).

Usage:
    predictor = FailurePredictor()

    # DataFrame of raw sensor readings
    results = predictor.predict(df)

    # Single reading as dict
    result = predictor.predict_single({"Type": "L", "Air temperature [K]": 300.0, ...})
"""

import joblib
from pathlib import Path

import pandas as pd
from loguru import logger

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from config import MODELS_DIR
from src.data.feature_engineering import engineer_features
from src.data.ingestion import encode_type

# Features fed into both models (must match training order)
FEATURE_COLS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "temp_delta",
    "power",
    "wear_torque",
    "wear_bin",
    "rpm_torque",
]

FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF"]

# Model 2 scalers were fitted with these column names (spaces/brackets removed)
_COL_RENAME_MODEL2 = {
    "Air temperature [K]":     "Air_temperature_K",
    "Process temperature [K]": "Process_temperature_K",
    "Rotational speed [rpm]":  "Rotational_speed_rpm",
    "Torque [Nm]":             "Torque_Nm",
    "Tool wear [min]":         "Tool_wear_min",
}


def _load_pkl(path: Path):
    return joblib.load(path)


class FailurePredictor:
    """Loads all saved models and runs the full two-stage prediction pipeline."""

    def __init__(self):
        logger.info("Loading Model 1 (machine failure)...")
        self._model1    = _load_pkl(MODELS_DIR / "model1_best.pkl")
        self._scaler1   = _load_pkl(MODELS_DIR / "scaler.pkl")
        self._threshold1 = _load_pkl(MODELS_DIR / "model1_threshold.pkl")

        logger.info("Loading Model 2 (failure modes)...")
        self._model2     = {}
        self._scaler2    = {}
        self._threshold2 = {}
        for mode in FAILURE_MODES:
            m = mode.lower()
            self._model2[mode]     = _load_pkl(MODELS_DIR / f"model2_{m}.pkl")
            self._scaler2[mode]    = _load_pkl(MODELS_DIR / f"scaler_{m}.pkl")
            self._threshold2[mode] = _load_pkl(MODELS_DIR / f"threshold_{m}.pkl")

        logger.info("All models loaded successfully.")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        # Encode Type if still string (L/M/H → 0/1/2)
        if "Type" in df.columns and df["Type"].dtype == object:
            df = encode_type(df)
        df = engineer_features(df)
        return df[FEATURE_COLS]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run both stages on a DataFrame of raw sensor readings.

        Returns the input DataFrame augmented with prediction columns:
            machine_failure_predicted   (0 / 1)
            machine_failure_probability (float)
            TWF_predicted, TWF_probability
            HDF_predicted, HDF_probability
            PWF_predicted, PWF_probability
            OSF_predicted, OSF_probability
        """
        X = self._prepare(df)

        # Stage 1
        X_scaled1 = self._scaler1.transform(X)
        proba1 = self._model1.predict_proba(X_scaled1)[:, 1]
        pred1  = (proba1 >= self._threshold1).astype(int)

        results = df.copy().reset_index(drop=True)
        results["machine_failure_predicted"]   = pred1
        results["machine_failure_probability"] = proba1.round(4)

        # Initialise mode columns at 0
        for mode in FAILURE_MODES:
            results[f"{mode}_predicted"]   = 0
            results[f"{mode}_probability"] = 0.0

        # Stage 2 — only on predicted failures
        failure_mask = pred1 == 1
        n_fail = failure_mask.sum()
        logger.info(f"Stage 1: {n_fail}/{len(df)} predicted failures → running Stage 2")

        if n_fail > 0:
            X_fail = X[failure_mask].rename(columns=_COL_RENAME_MODEL2)
            for mode in FAILURE_MODES:
                scaler = self._scaler2[mode]
                scaled_arr = scaler.transform(X_fail)
                # Preserve feature names to avoid sklearn warning
                X_scaled2 = pd.DataFrame(scaled_arr, columns=scaler.feature_names_in_)
                proba2 = self._model2[mode].predict_proba(X_scaled2)[:, 1]
                pred2  = (proba2 >= self._threshold2[mode]).astype(int)
                results.loc[failure_mask, f"{mode}_predicted"]   = pred2
                results.loc[failure_mask, f"{mode}_probability"] = proba2.round(4)

        # Cast mode prediction columns to int
        for mode in FAILURE_MODES:
            results[f"{mode}_predicted"] = results[f"{mode}_predicted"].astype(int)

        return results

    def predict_single(self, reading: dict) -> dict:
        """Predict on a single sensor reading passed as a dict."""
        result_df = self.predict(pd.DataFrame([reading]))
        row = result_df.iloc[0].to_dict()
        int_cols = ["machine_failure_predicted"] + [f"{m}_predicted" for m in FAILURE_MODES]
        for col in int_cols:
            row[col] = int(row[col])
        return row


# ------------------------------------------------------------------
# Quick demo
# ------------------------------------------------------------------
if __name__ == "__main__":
    from src.data.simulator import SteelPlantSimulator

    sim = SteelPlantSimulator(seed=0)
    df  = sim.generate_batch(20)
    df  = df.drop(columns=["_simulated_failure"])    # remove ground truth before predicting

    predictor = FailurePredictor()
    results   = predictor.predict(df)

    cols = [
        "id", "Type", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]",
        "machine_failure_predicted", "machine_failure_probability",
        "HDF_predicted", "OSF_predicted",
    ]
    print(results[cols].to_string(index=False))
