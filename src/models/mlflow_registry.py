"""
MLflow experiment tracking for the Tata Steel failure prediction pipeline.

Every call to train_model1() or train_model2() in train.py logs a run here.
Runs are stored locally in mlruns/ (no server needed).

View results:
    mlflow ui --port 5000   →   http://localhost:5000

What gets logged per run:
    Tags     : model_type, algorithm, failure_mode (Model 2)
    Params   : hyperparameters, smote settings, test_size, random_state
    Metrics  : F1, precision, recall, AUC-ROC, TP, FP, FN, TN, threshold
    Artifacts: trained model (via MLflow model registry), confusion matrix JSON
"""

import json
import sys
from pathlib import Path
from typing import Any

import mlflow
import mlflow.lightgbm
import mlflow.sklearn
import numpy as np
from loguru import logger

sys.path.append(str(Path(__file__).parent.parent.parent))
from config import EXPERIMENT_NAME, MLFLOW_TRACKING_URI

EXPERIMENT_MODEL1 = f"{EXPERIMENT_NAME}-model1"
EXPERIMENT_MODEL2 = f"{EXPERIMENT_NAME}-model2"


# -----------------------------------------------------------------------
# Setup
# -----------------------------------------------------------------------

def setup_mlflow() -> None:
    """Configure tracking URI. Call once before any logging."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    logger.info(f"MLflow tracking URI: {MLFLOW_TRACKING_URI}")


def _get_or_create_experiment(name: str) -> str:
    setup_mlflow()
    exp = mlflow.get_experiment_by_name(name)
    if exp is None:
        exp_id = mlflow.create_experiment(name)
        logger.info(f"Created MLflow experiment: '{name}'")
    else:
        exp_id = exp.experiment_id
    mlflow.set_experiment(name)
    return exp_id


# -----------------------------------------------------------------------
# Model 1 — machine failure (LightGBM)
# -----------------------------------------------------------------------

def log_model1_run(
    model,
    scaler,
    threshold: float,
    metrics: dict,
    params: dict,
    X_val_sample=None,
) -> str:
    """
    Log a complete Model 1 training run.

    Parameters
    ----------
    model      : trained LightGBM classifier
    scaler     : fitted StandardScaler
    threshold  : optimal decision threshold
    metrics    : dict from evaluate_binary()
    params     : model hyperparameters dict
    X_val_sample : small sample of validation data for MLflow model signature

    Returns
    -------
    run_id : str
    """
    _get_or_create_experiment(EXPERIMENT_MODEL1)

    with mlflow.start_run(run_name="LightGBM-MachineFaulure") as run:
        # Tags
        mlflow.set_tags({
            "model_type":  "model1_machine_failure",
            "algorithm":   "LightGBM",
            "stage":       "training",
        })

        # Hyperparameters
        log_params = {k: v for k, v in params.items() if k not in ("n_jobs", "verbose")}
        log_params["threshold"] = threshold
        mlflow.log_params(log_params)

        # Evaluation metrics
        metric_keys = ["f1", "precision", "recall", "auc_roc", "TP", "FP", "FN", "TN"]
        mlflow.log_metrics({k: metrics[k] for k in metric_keys if k in metrics})

        # Confusion matrix as JSON artifact
        _log_confusion_matrix(metrics.get("confusion_matrix"), "model1_confusion_matrix")

        # Model artifact
        try:
            signature = mlflow.models.infer_signature(
                X_val_sample, model.predict(X_val_sample)
            ) if X_val_sample is not None else None
            mlflow.lightgbm.log_model(model, artifact_path="model1", signature=signature)
        except Exception as e:
            logger.warning(f"Could not log LightGBM model artifact: {e}")

        run_id = run.info.run_id
        logger.info(
            f"MLflow run logged — Model 1 | "
            f"F1={metrics.get('f1', '?')}  AUC={metrics.get('auc_roc', '?')}  "
            f"run_id={run_id}"
        )
        return run_id


# -----------------------------------------------------------------------
# Model 2 — failure mode classifiers
# -----------------------------------------------------------------------

def log_model2_run(
    mode: str,
    model,
    scaler,
    threshold: float,
    metrics: dict,
    params: dict,
    X_val_sample=None,
) -> str:
    """
    Log a Model 2 training run for one failure mode.

    Parameters
    ----------
    mode  : one of TWF / HDF / PWF / OSF
    (rest same as log_model1_run)
    """
    _get_or_create_experiment(EXPERIMENT_MODEL2)

    algorithm = type(model).__name__

    with mlflow.start_run(run_name=f"{algorithm}-{mode}") as run:
        mlflow.set_tags({
            "model_type":   "model2_failure_mode",
            "algorithm":    algorithm,
            "failure_mode": mode,
            "stage":        "training",
        })

        log_params = {k: v for k, v in params.items() if k not in ("n_jobs", "verbose")}
        log_params["threshold"] = threshold
        log_params["failure_mode"] = mode
        mlflow.log_params(log_params)

        metric_keys = ["f1", "precision", "recall", "auc_roc", "TP", "FP", "FN", "TN"]
        mlflow.log_metrics({k: metrics[k] for k in metric_keys if k in metrics})

        _log_confusion_matrix(metrics.get("confusion_matrix"), f"model2_{mode.lower()}_confusion_matrix")

        try:
            signature = mlflow.models.infer_signature(
                X_val_sample, model.predict(X_val_sample)
            ) if X_val_sample is not None else None
            mlflow.sklearn.log_model(model, artifact_path=f"model2_{mode.lower()}", signature=signature)
        except Exception as e:
            logger.warning(f"Could not log {mode} model artifact: {e}")

        run_id = run.info.run_id
        logger.info(
            f"MLflow run logged — Model 2 [{mode}] | "
            f"F1={metrics.get('f1', '?')}  AUC={metrics.get('auc_roc', '?')}  "
            f"run_id={run_id}"
        )
        return run_id


# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------

def _log_confusion_matrix(cm: list | None, name: str) -> None:
    if cm is None:
        return
    try:
        tmp = Path("mlflow_tmp")
        tmp.mkdir(exist_ok=True)
        path = tmp / f"{name}.json"
        labels = ["No Failure", "Failure"]
        path.write_text(json.dumps({
            "confusion_matrix": cm,
            "labels": labels,
        }, indent=2))
        mlflow.log_artifact(str(path), artifact_path="evaluation")
        path.unlink()
        tmp.rmdir() if not any(tmp.iterdir()) else None
    except Exception as e:
        logger.warning(f"Could not log confusion matrix: {e}")


# -----------------------------------------------------------------------
# Query helpers
# -----------------------------------------------------------------------

def get_best_run(experiment_name: str, metric: str = "f1") -> dict | None:
    """
    Return the run with the highest value of `metric` in the given experiment.

    Usage:
        best = get_best_run(EXPERIMENT_MODEL1, metric="auc_roc")
        print(best["run_id"], best["metrics"])
    """
    setup_mlflow()
    exp = mlflow.get_experiment_by_name(experiment_name)
    if exp is None:
        logger.warning(f"Experiment '{experiment_name}' not found.")
        return None

    runs = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        order_by=[f"metrics.{metric} DESC"],
        max_results=1,
    )
    if runs.empty:
        return None

    row = runs.iloc[0]
    return {
        "run_id":    row["run_id"],
        "metric":    metric,
        "value":     row.get(f"metrics.{metric}"),
        "params":    {k.replace("params.", ""): v for k, v in row.items() if k.startswith("params.")},
        "metrics":   {k.replace("metrics.", ""): v for k, v in row.items() if k.startswith("metrics.")},
    }


def list_runs(experiment_name: str) -> None:
    """Print a summary table of all runs in an experiment."""
    setup_mlflow()
    exp = mlflow.get_experiment_by_name(experiment_name)
    if exp is None:
        print(f"No experiment named '{experiment_name}'")
        return

    runs = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        order_by=["metrics.f1 DESC"],
    )
    if runs.empty:
        print("No runs found.")
        return

    cols = ["run_id", "tags.algorithm", "tags.failure_mode",
            "metrics.f1", "metrics.auc_roc", "metrics.recall", "params.threshold"]
    available = [c for c in cols if c in runs.columns]
    print(f"\n{'='*60}")
    print(f"Experiment: {experiment_name}  ({len(runs)} runs)")
    print('='*60)
    print(runs[available].to_string(index=False))
