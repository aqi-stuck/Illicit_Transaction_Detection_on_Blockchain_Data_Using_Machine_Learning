"""Tests for the frozen-model test evaluation."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.final_evaluation import evaluate_frozen_models, per_step_metrics

Y_TRUE = [0, 0, 1, 1]
Y_SCORE = [0.10, 0.60, 0.55, 0.90]


def test_evaluation_uses_the_supplied_threshold():
    table = evaluate_frozen_models(
        Y_TRUE,
        {"low": {"y_score": Y_SCORE, "threshold": 0.4}},
    )

    # At 0.4: predictions are [0, 1, 1, 1] -> 2 TP, 1 FP, 0 FN.
    assert table.loc["low", "true_positives"] == 2
    assert table.loc["low", "false_positives"] == 1
    assert table.loc["low", "false_negatives"] == 0
    assert table.loc["low", "precision_illicit"] == pytest.approx(2 / 3)
    assert table.loc["low", "recall_illicit"] == pytest.approx(1.0)


def test_counts_reconcile_with_support_and_predictions():
    table = evaluate_frozen_models(
        Y_TRUE,
        {"model": {"y_score": Y_SCORE, "threshold": 0.4}},
    )
    row = table.loc["model"]

    assert row["illicit_support"] == row["true_positives"] + row["false_negatives"]
    assert row["predicted_illicit"] == row["true_positives"] + row["false_positives"]


def test_missing_threshold_is_rejected():
    with pytest.raises(KeyError, match="threshold"):
        evaluate_frozen_models(Y_TRUE, {"model": {"y_score": Y_SCORE}})


def test_empty_predictions_are_rejected():
    with pytest.raises(ValueError, match="at least one"):
        evaluate_frozen_models(Y_TRUE, {})


def test_per_step_metrics_group_by_step():
    # Interleave the steps so each step holds one licit and one illicit row.
    table = per_step_metrics(
        Y_TRUE,
        Y_SCORE,
        [35, 36, 35, 36],
        threshold=0.4,
    )

    assert list(table.index) == [35, 36]
    assert table.loc[35, "rows"] == 2
    assert table.loc[35, "illicit_rows"] == 1
    assert table.loc[36, "true_positives"] == 1
    # Overall rows are preserved by the grouping.
    assert table["rows"].sum() == len(Y_TRUE)


def test_per_step_metrics_gives_nan_when_nothing_is_defined():
    # Step 35 contains only licit rows and no positive predictions, so
    # precision, recall and F1 are all undefined there.
    table = per_step_metrics(
        [0, 0, 1, 1],
        [0.10, 0.20, 0.55, 0.90],
        [35, 35, 36, 36],
        threshold=0.4,
    )

    assert table.loc[35, "illicit_rows"] == 0
    assert table.loc[35, "predicted_illicit"] == 0
    assert np.isnan(table.loc[35, "precision_illicit"])
    assert np.isnan(table.loc[35, "recall_illicit"])
    assert np.isnan(table.loc[35, "f1_illicit"])


def test_per_step_metrics_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        per_step_metrics(Y_TRUE, Y_SCORE, [35, 35], threshold=0.4)


def test_per_step_metrics_rejects_invalid_threshold():
    with pytest.raises(ValueError, match="between 0 and 1"):
        per_step_metrics(Y_TRUE, Y_SCORE, [35, 35, 36, 36], threshold=1.5)
