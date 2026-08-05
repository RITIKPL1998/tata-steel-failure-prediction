"""
Evaluation utilities — mirrors the metrics used in the notebooks.
"""

import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from loguru import logger


def evaluate_binary(
    y_true,
    y_pred,
    y_proba=None,
    label: str = "Model",
) -> dict:
    """Return a dict of standard binary classification metrics."""
    metrics = {
        "label":     label,
        "f1":        round(f1_score(y_true, y_pred, zero_division=0), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_true, y_pred, zero_division=0), 4),
    }
    if y_proba is not None:
        metrics["auc_roc"] = round(roc_auc_score(y_true, y_proba), 4)

    cm = confusion_matrix(y_true, y_pred)
    metrics["confusion_matrix"] = cm.tolist()

    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
    metrics.update({"TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)})

    logger.info(
        f"[{label}] F1={metrics['f1']}  Recall={metrics['recall']}  "
        f"Precision={metrics['precision']}"
        + (f"  AUC={metrics['auc_roc']}" if "auc_roc" in metrics else "")
    )
    return metrics


def find_optimal_threshold(y_true, y_proba, metric: str = "f1") -> float:
    """
    Find the decision threshold that maximises F1 on a precision-recall curve.
    Replicates the threshold tuning done in notebooks 03 and 04.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    f1_scores = (
        2 * precisions * recalls / (precisions + recalls + 1e-9)
    )
    best_idx = int(np.argmax(f1_scores[:-1]))   # last element has no threshold
    best_threshold = float(thresholds[best_idx])
    logger.info(
        f"Optimal threshold: {best_threshold:.4f}  "
        f"(F1={f1_scores[best_idx]:.4f}  "
        f"P={precisions[best_idx]:.4f}  R={recalls[best_idx]:.4f})"
    )
    return round(best_threshold, 4)


def print_report(y_true, y_pred, label: str = "Model") -> None:
    print(f"\n{'='*50}")
    print(f"Classification Report — {label}")
    print('='*50)
    print(classification_report(y_true, y_pred, target_names=["No Failure", "Failure"]))
