"""
Full training pipeline — reproduces notebooks 03 and 04 as importable Python.

Steps:
    1. Load cleaned + feature-engineered data
    2. Split into train / validation (stratified)
    3. Scale features
    4. Apply SMOTE on training split only
    5. Train Model 1 (LightGBM — machine failure)
    6. Tune threshold for Model 1
    7. Train Model 2 per failure mode (TWF, HDF, PWF, OSF)
    8. Save all artifacts to models/

Usage:
    python -m src.models.train
"""

import joblib
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from loguru import logger
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from config import MODELS_DIR, PROCESSED_DIR, RANDOM_STATE, TEST_SIZE
from src.models.evaluate import evaluate_binary, find_optimal_threshold
from src.models.mlflow_registry import log_model1_run, log_model2_run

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

# Best model config from notebook 03 comparison
MODEL1_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "max_depth": 6,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "verbose": -1,
}

# Best model per failure mode from notebook 04
MODE_MODELS = {
    "TWF": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
    "HDF": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
    "PWF": LGBMClassifier(n_estimators=200, learning_rate=0.05, random_state=RANDOM_STATE, verbose=-1),
    "OSF": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
}


def _save(obj, path: Path) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    logger.info(f"Saved → {path.name}")


def train_model1(df: pd.DataFrame) -> None:
    """Train LightGBM binary classifier for machine failure."""
    logger.info("=== Training Model 1: Machine Failure ===")

    X = df[FEATURE_COLS]
    y = df["Machine failure"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s   = scaler.transform(X_val)

    logger.info(f"Applying SMOTE (train shape before: {X_train_s.shape})")
    smote = SMOTE(random_state=RANDOM_STATE)
    X_resampled, y_resampled = smote.fit_resample(X_train_s, y_train)
    logger.info(f"After SMOTE: {X_resampled.shape}")

    model = LGBMClassifier(**MODEL1_PARAMS)
    model.fit(X_resampled, y_resampled)

    proba_val = model.predict_proba(X_val_s)[:, 1]
    threshold = find_optimal_threshold(y_val, proba_val)
    pred_val  = (proba_val >= threshold).astype(int)

    metrics = evaluate_binary(y_val, pred_val, proba_val, label="Model1-LightGBM")

    _save(model,     MODELS_DIR / "model1_best.pkl")
    _save(scaler,    MODELS_DIR / "scaler.pkl")
    _save(threshold, MODELS_DIR / "model1_threshold.pkl")

    log_model1_run(
        model=model,
        scaler=scaler,
        threshold=threshold,
        metrics=metrics,
        params=MODEL1_PARAMS,
        X_val_sample=X_val_s[:50],
    )


def train_model2(df: pd.DataFrame) -> None:
    """Train one binary classifier per failure mode on the failure-only subset."""
    logger.info("=== Training Model 2: Failure Modes ===")

    failure_df = df[df["Machine failure"] == 1].copy()
    logger.info(f"Failure subset: {len(failure_df)} rows")

    X = failure_df[FEATURE_COLS]

    for mode in FAILURE_MODES:
        logger.info(f"--- Mode: {mode} ---")
        y = failure_df[mode]
        pos = y.sum()
        logger.info(f"  Positives: {pos}/{len(y)} ({100*pos/len(y):.1f}%)")

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
        )

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_s   = scaler.transform(X_val)

        smote = SMOTE(random_state=RANDOM_STATE)
        X_res, y_res = smote.fit_resample(X_train_s, y_train)

        model = MODE_MODELS[mode]
        model.fit(X_res, y_res)

        proba_val = model.predict_proba(X_val_s)[:, 1]
        threshold = find_optimal_threshold(y_val, proba_val)
        pred_val  = (proba_val >= threshold).astype(int)

        metrics = evaluate_binary(y_val, pred_val, proba_val, label=f"Model2-{mode}")

        m = mode.lower()
        _save(model,     MODELS_DIR / f"model2_{m}.pkl")
        _save(scaler,    MODELS_DIR / f"scaler_{m}.pkl")
        _save(threshold, MODELS_DIR / f"threshold_{m}.pkl")

        model_params = model.get_params() if hasattr(model, "get_params") else {}
        log_model2_run(
            mode=mode,
            model=model,
            scaler=scaler,
            threshold=threshold,
            metrics=metrics,
            params=model_params,
            X_val_sample=X_val_s[:50],
        )


def run_training() -> None:
    """End-to-end training pipeline from processed data."""
    data_path = PROCESSED_DIR / "train_featured.csv"
    if not data_path.exists():
        raise FileNotFoundError(
            f"Processed training data not found at {data_path}. "
            "Run the feature engineering notebook first."
        )

    logger.info(f"Loading training data from {data_path}")
    df = pd.read_csv(data_path)
    logger.info(f"Loaded {len(df)} rows × {len(df.columns)} columns")

    train_model1(df)
    train_model2(df)
    logger.info("Training complete. All artifacts saved to models/")


if __name__ == "__main__":
    run_training()
