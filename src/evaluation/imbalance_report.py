"""
One-page summary of the imbalance experiments.

Week 5 trains the same XGBoost configuration three times, changing only how the
minority class is handled: no treatment, class weights, and SMOTE. This module
collects those runs into a single table so the effect of each technique can be
read side by side.

The table reports two operating points per model:

* the default 0.5 threshold, which is what the first comparison used;
* the tuned threshold that maximises validation F1 (Week 5, item 2).

PR-AUC and ROC-AUC are included once per model because they do not depend on
the threshold. Everything is computed on validation predictions only.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from src.evaluation.metrics import illicit_class_metrics
from src.evaluation.threshold import best_threshold


def build_imbalance_summary(
    y_true,
    experiments: Mapping[str, Mapping[str, Any]],
    *,
    default_threshold: float = 0.5,
) -> pd.DataFrame:
    """Return one row per imbalance treatment.

    Parameters
    ----------
    y_true:
        Validation labels (0 = licit, 1 = illicit).
    experiments:
        Mapping of treatment name to a dict holding ``y_score`` (validation
        probabilities for the illicit class) plus optional bookkeeping:
        ``model``, ``training_rows``, ``train_illicit_share`` and
        ``scale_pos_weight``.
    default_threshold:
        The fixed threshold to report first, 0.5 by default.

    Returns
    -------
    pandas.DataFrame
        Indexed by treatment, with threshold-free metrics, the metrics at the
        default threshold, the tuned F1 threshold and the resulting gain.
    """
    if not experiments:
        raise ValueError("Provide at least one imbalance experiment")

    default_label = f"{default_threshold:g}"
    rows = {}

    for treatment, experiment in experiments.items():
        y_score = experiment["y_score"]

        at_default = illicit_class_metrics(y_true, y_score, threshold=default_threshold)
        tuned = best_threshold(y_true, y_score, metric="f1_illicit")
        at_tuned = illicit_class_metrics(y_true, y_score, threshold=tuned)

        rows[treatment] = {
            "model": experiment.get("model", "xgboost"),
            "training_rows": experiment.get("training_rows", np.nan),
            "train_illicit_share": experiment.get("train_illicit_share", np.nan),
            "scale_pos_weight": experiment.get("scale_pos_weight", np.nan),
            "pr_auc_illicit": at_default["pr_auc_illicit"],
            "roc_auc": at_default["roc_auc"],
            f"precision@{default_label}": at_default["precision_illicit"],
            f"recall@{default_label}": at_default["recall_illicit"],
            f"f1@{default_label}": at_default["f1_illicit"],
            "best_f1_threshold": tuned,
            "precision@tuned": at_tuned["precision_illicit"],
            "recall@tuned": at_tuned["recall_illicit"],
            "f1@tuned": at_tuned["f1_illicit"],
            "f1_gain_from_tuning": at_tuned["f1_illicit"] - at_default["f1_illicit"],
        }

    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "treatment"
    return table


def best_treatment_per_metric(
    summary: pd.DataFrame,
    metrics: list[str] | None = None,
) -> pd.Series:
    """Return the treatment with the highest value for each metric column.

    This is a convenience for the notebook/report: instead of scanning a wide
    table, print which treatment wins on which metric.
    """
    if metrics is None:
        metrics = [
            "pr_auc_illicit",
            "f1@tuned",
            "f1_gain_from_tuning",
        ]

    missing = [metric for metric in metrics if metric not in summary.columns]
    if missing:
        raise KeyError(f"Unknown metric column(s): {missing}")

    return pd.Series(
        {metric: summary[metric].idxmax() for metric in metrics},
        name="best_treatment",
    )
