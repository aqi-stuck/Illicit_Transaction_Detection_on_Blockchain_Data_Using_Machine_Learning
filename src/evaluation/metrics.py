"""
Evaluation helpers for the illicit-transaction classifier.

The labelled data is highly imbalanced: about 9.8% of labelled transactions are
illicit. Accuracy is therefore a poor headline number, because a model that
always predicts "licit" already scores about 90% accuracy while catching no
illicit transactions at all.

Instead, the functions here report metrics for the illicit class:

* precision, recall and F1 at a chosen decision threshold
* PR-AUC (average precision), which summarises the precision-recall trade-off
* ROC-AUC, kept for comparison with the published Elliptic results

Both curve-based metrics are computed from probabilities, so they do not depend
on the threshold. The threshold only affects precision, recall and F1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

LICIT_LABEL = 0
ILLICIT_LABEL = 1


def _as_vectors(y_true, y_score):
    """Return y_true and y_score as matching one-dimensional arrays."""
    y_true = np.asarray(y_true).ravel()
    y_score = np.asarray(y_score, dtype=float).ravel()

    if y_true.shape != y_score.shape:
        raise ValueError(
            f"y_true and y_score must have the same length, "
            f"got {y_true.shape[0]} and {y_score.shape[0]}"
        )
    if y_true.size == 0:
        raise ValueError("Cannot evaluate an empty set of predictions")
    return y_true, y_score


def illicit_class_metrics(y_true, y_score, threshold: float = 0.5) -> dict[str, float]:
    """Return illicit-class metrics for predicted probabilities (or scores).

    Parameters
    ----------
    y_true:
        Binary labels, 0 = licit and 1 = illicit.
    y_score:
        Model output for the illicit class, normally ``predict_proba(...)[:, 1]``.
    threshold:
        Score at or above which a transaction is predicted illicit. The default
        is 0.5; Week 5 tunes it on the validation split.

    Returns
    -------
    dict[str, float]
        Precision, recall, F1, PR-AUC, ROC-AUC and supporting counts.

    Notes
    -----
    PR-AUC and ROC-AUC are undefined when only one class is present, which can
    happen in single time steps. Those two values are returned as ``nan`` in
    that case instead of raising an error, so per-step analysis can continue.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be between 0 and 1, got {threshold}")

    y_true, y_score = _as_vectors(y_true, y_score)

    unknown_labels = set(np.unique(y_true)) - {LICIT_LABEL, ILLICIT_LABEL}
    if unknown_labels:
        raise ValueError(f"y_true must contain only 0 and 1, found {sorted(unknown_labels)}")

    y_pred = (y_score >= threshold).astype(int)
    both_classes_present = len(np.unique(y_true)) == 2

    if both_classes_present:
        pr_auc = float(average_precision_score(y_true, y_score))
        roc_auc = float(roc_auc_score(y_true, y_score))
    else:
        pr_auc = float("nan")
        roc_auc = float("nan")

    return {
        "threshold": float(threshold),
        "precision_illicit": float(
            precision_score(y_true, y_pred, pos_label=ILLICIT_LABEL, zero_division=0)
        ),
        "recall_illicit": float(
            recall_score(y_true, y_pred, pos_label=ILLICIT_LABEL, zero_division=0)
        ),
        "f1_illicit": float(
            f1_score(y_true, y_pred, pos_label=ILLICIT_LABEL, zero_division=0)
        ),
        "pr_auc_illicit": pr_auc,
        "roc_auc": roc_auc,
        "illicit_support": int((y_true == ILLICIT_LABEL).sum()),
        "predicted_illicit": int((y_pred == ILLICIT_LABEL).sum()),
    }


def confusion_counts(y_true, y_score, threshold: float = 0.5) -> pd.DataFrame:
    """Return the confusion matrix as a labelled table.

    Rows are the true class and columns are the predicted class. Reading the
    illicit row tells you how many illicit transactions were missed (false
    negatives) or caught (true positives).
    """
    y_true, y_score = _as_vectors(y_true, y_score)
    y_pred = (y_score >= threshold).astype(int)

    counts = confusion_matrix(y_true, y_pred, labels=[LICIT_LABEL, ILLICIT_LABEL])
    return pd.DataFrame(
        counts,
        index=pd.Index(["actual_licit", "actual_illicit"], name="actual"),
        columns=pd.Index(["predicted_licit", "predicted_illicit"], name="predicted"),
    )
