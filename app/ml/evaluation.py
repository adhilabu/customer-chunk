"""
evaluate_classification — Compute all binary classification metrics.

Captured metrics match the Algos.ai platform specification.
"""
from typing import Dict, Any, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


def evaluate_classification(
    y_true,
    y_pred,
    y_prob: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Compute all classification metrics used by the platform.

    Args:
        y_true: Ground-truth labels (0/1).
        y_pred: Predicted labels (0/1).
        y_prob: Optional probability estimates for the positive class.

    Returns:
        dict with keys matching the platform log format:
            accuracy, precision, recall, f1, confusion_matrix,
            classification_report, false_positives, false_negatives
    """
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)

    # Confusion matrix: [[TN, FP], [FN, TP]]
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)

    metrics: Dict[str, Any] = {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
    }

    if y_prob is not None:
        from sklearn.metrics import roc_auc_score, average_precision_score
        try:
            metrics["roc_auc"] = roc_auc_score(y_true, y_prob)
            metrics["avg_precision"] = average_precision_score(y_true, y_prob)
        except Exception:
            pass

    return metrics
