"""
Final evaluation of frozen models on the test window (steps 35-49).

Everything about a model is decided earlier: features, hyperparameters, the
imbalance treatment and the decision threshold all come from train/validation.
This module only applies those frozen choices to the test rows, so nothing here
can tune a model against the answers.

The test window is later in time than training, which is the point of the
temporal split: the numbers show how the model behaves on future transactions,
not on a random sample of the same period.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from src.evaluation.metrics import illicit_class_metrics


def _binary_counts(y_true, y_score, threshold: float) -> tuple[int, int, int, int]:
    """Return (true positives, false positives, false negatives, true negatives)."""
    labels = np.asarray(y_true).ravel().astype(int)
    predictions = (np.asarray(y_score, dtype=float).ravel() >= threshold).astype(int)

    if labels.shape != predictions.shape:
        raise ValueError(
            f"y_true and y_score must have the same length, "
            f"got {labels.shape[0]} and {predictions.shape[0]}"
        )

    true_positives = int(np.sum((labels == 1) & (predictions == 1)))
    false_positives = int(np.sum((labels == 0) & (predictions == 1)))
    false_negatives = int(np.sum((labels == 1) & (predictions == 0)))
    true_negatives = int(np.sum((labels == 0) & (predictions == 0)))

    return true_positives, false_positives, false_negatives, true_negatives


def _f1_from_counts(true_positives: int, false_positives: int, false_negatives: int) -> float:
    denominator = 2 * true_positives + false_positives + false_negatives
    if denominator == 0:
        return float("nan")
    return 2 * true_positives / denominator


def evaluate_frozen_models(
    y_true,
    predictions: Mapping[str, Mapping[str, Any]],
) -> pd.DataFrame:
    """Score each frozen model on the test rows.

    Parameters
    ----------
    y_true:
        Test labels (0 = licit, 1 = illicit).
    predictions:
        Mapping of model name to a dict with ``y_score`` (test probabilities for
        the illicit class) and ``threshold`` (the value chosen on validation).
        No threshold is searched here on purpose.

    Returns
    -------
    pandas.DataFrame
        Indexed by model name, with the threshold, illicit-class metrics and the
        underlying confusion counts.
    """
    if not predictions:
        raise ValueError("Provide at least one prediction set")

    rows = {}
    for model_name, entry in predictions.items():
        if "threshold" not in entry:
            raise KeyError(f"Model {model_name!r} is missing its frozen 'threshold'")

        y_score = entry["y_score"]
        threshold = float(entry["threshold"])
        metrics = illicit_class_metrics(y_true, y_score, threshold=threshold)
        true_positives, false_positives, false_negatives, _ = _binary_counts(
            y_true, y_score, threshold
        )

        rows[model_name] = {
            "threshold": threshold,
            "precision_illicit": metrics["precision_illicit"],
            "recall_illicit": metrics["recall_illicit"],
            "f1_illicit": metrics["f1_illicit"],
            "pr_auc_illicit": metrics["pr_auc_illicit"],
            "roc_auc": metrics["roc_auc"],
            "illicit_support": metrics["illicit_support"],
            "predicted_illicit": metrics["predicted_illicit"],
            "true_positives": true_positives,
            "false_positives": false_positives,
            "false_negatives": false_negatives,
        }

    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "model"
    return table


def per_step_metrics(
    y_true,
    y_score,
    time_steps,
    *,
    threshold: float,
) -> pd.DataFrame:
    """Score one model separately in each time step.

    Elliptic's illicit rate shifts over time, so an overall test score can hide
    a bad stretch. Grouping by step shows where performance moves, for example
    the dip around step 43.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be between 0 and 1, got {threshold}")

    labels = np.asarray(y_true).ravel().astype(int)
    scores = np.asarray(y_score, dtype=float).ravel()
    steps = np.asarray(time_steps).ravel()

    if not (len(labels) == len(scores) == len(steps)):
        raise ValueError(
            "y_true, y_score and time_steps must have the same length, "
            f"got {len(labels)}, {len(scores)} and {len(steps)}"
        )

    frame = pd.DataFrame({"label": labels, "score": scores, "time_step": steps})

    rows = []
    for step, group in frame.groupby("time_step", sort=True):
        true_positives, false_positives, false_negatives, _ = _binary_counts(
            group["label"], group["score"], threshold
        )
        illicit_rows = int(group["label"].sum())
        predicted_illicit = true_positives + false_positives

        precision = (
            true_positives / predicted_illicit if predicted_illicit > 0 else float("nan")
        )
        recall = true_positives / illicit_rows if illicit_rows > 0 else float("nan")

        rows.append(
            {
                "time_step": int(step),
                "rows": len(group),
                "illicit_rows": illicit_rows,
                "predicted_illicit": predicted_illicit,
                "true_positives": true_positives,
                "false_positives": false_positives,
                "false_negatives": false_negatives,
                "precision_illicit": precision,
                "recall_illicit": recall,
                "f1_illicit": _f1_from_counts(true_positives, false_positives, false_negatives),
            }
        )

    return pd.DataFrame(rows).set_index("time_step")
