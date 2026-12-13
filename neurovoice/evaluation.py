"""
evaluation.py — Classifier evaluation on held-out synthetic data.

Computes comprehensive classification metrics from the synthetic test set.
All results are clearly labelled as synthetic-data evaluation;
they do not establish real EEG imagined-speech decoding accuracy.
"""

import time
import numpy as np
from typing import Dict, Any, List, Optional
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from neurovoice import CLASSES


def evaluate_classifier(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Compute rigorous multiclass evaluation metrics on held-out test data.

    Parameters
    ----------
    y_true : np.ndarray
        True integer class indices.
    y_pred : np.ndarray
        Predicted integer class indices.
    class_names : list[str], optional
        List of class label strings. Defaults to CLASSES.

    Returns
    -------
    dict with:
        accuracy, balanced_accuracy, precision_macro, recall_macro,
        f1_macro, f1_weighted, confusion_matrix, per_class,
        n_samples, class_names, evaluation_timestamp, disclaimer
    """
    if class_names is None:
        class_names = CLASSES

    labels = list(range(len(class_names)))

    acc          = float(accuracy_score(y_true, y_pred))
    balanced_acc = float(balanced_accuracy_score(y_true, y_pred))
    prec_macro   = float(precision_score(y_true, y_pred, average="macro", zero_division=0, labels=labels))
    rec_macro    = float(recall_score(y_true, y_pred, average="macro", zero_division=0, labels=labels))
    f1_macro     = float(f1_score(y_true, y_pred, average="macro", zero_division=0, labels=labels))
    f1_weighted  = float(f1_score(y_true, y_pred, average="weighted", zero_division=0, labels=labels))
    cm           = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    report = classification_report(
        y_true, y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    per_class = {}
    for cn in class_names:
        if cn in report:
            per_class[cn] = {
                "precision": round(report[cn]["precision"], 4),
                "recall":    round(report[cn]["recall"],    4),
                "f1":        round(report[cn]["f1-score"],  4),
                "support":   int(report[cn]["support"]),
            }

    return {
        "accuracy":              round(acc, 4),
        "balanced_accuracy":     round(balanced_acc, 4),
        "precision_macro":       round(prec_macro, 4),
        "recall_macro":          round(rec_macro, 4),
        "f1_macro":              round(f1_macro, 4),
        "f1_weighted":           round(f1_weighted, 4),
        "confusion_matrix":      cm,
        "per_class":             per_class,
        "n_samples":             int(len(y_true)),
        "class_names":           class_names,
        "evaluation_timestamp":  time.time(),
        "disclaimer": (
            "SYNTHETIC-DATA EVALUATION — These metrics reflect classification performance "
            "on mathematically simulated signals. They do not demonstrate real-world "
            "imagined-speech decoding or clinical efficacy."
        ),
    }
