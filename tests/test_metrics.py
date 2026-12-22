"""
Tests for the illicit-class evaluation helpers.

Each expected value below is worked out by hand so the test documents the
definition rather than just copying whatever scikit-learn returns.
"""

import math

import numpy as np
import pytest

from src.evaluation.metrics import (
    confusion_counts,
    illicit_class_metrics,
    plot_confusion_matrix,
    plot_precision_recall_curve,
)

# Four labelled transactions: two licit (0) and two illicit (1).
Y_TRUE = [0, 0, 1, 1]
# Model scores for the illicit class.
Y_SCORE = [0.10, 0.40, 0.35, 0.80]


def test_metrics_at_default_threshold():
    """At 0.5 only the 0.80 score is flagged illicit."""
    metrics = illicit_class_metrics(Y_TRUE, Y_SCORE, threshold=0.5)

    # One predicted illicit, and it really is illicit.
    assert metrics["precision_illicit"] == pytest.approx(1.0)
    # One of the two illicit transactions was caught.
    assert metrics["recall_illicit"] == pytest.approx(0.5)
    # F1 = 2 * (1.0 * 0.5) / (1.0 + 0.5)
    assert metrics["f1_illicit"] == pytest.approx(2 * 1.0 * 0.5 / 1.5)
    assert metrics["illicit_support"] == 2
    assert metrics["predicted_illicit"] == 1


def test_metrics_ignore_threshold_for_curve_areas():
    """PR-AUC and ROC-AUC depend on ranking, not on the chosen threshold."""
    low = illicit_class_metrics(Y_TRUE, Y_SCORE, threshold=0.2)
    high = illicit_class_metrics(Y_TRUE, Y_SCORE, threshold=0.9)

    assert low["pr_auc_illicit"] == pytest.approx(high["pr_auc_illicit"])
    assert low["roc_auc"] == pytest.approx(high["roc_auc"])


def test_curve_areas_match_hand_calculation():
    """Average precision 5/6, ROC-AUC 3/4 for this four-row example."""
    metrics = illicit_class_metrics(Y_TRUE, Y_SCORE)

    assert metrics["pr_auc_illicit"] == pytest.approx(5 / 6)
    assert metrics["roc_auc"] == pytest.approx(0.75)


def test_lower_threshold_raises_recall():
    """Dropping the threshold to 0.3 flags both illicit transactions."""
    metrics = illicit_class_metrics(Y_TRUE, Y_SCORE, threshold=0.3)

    assert metrics["recall_illicit"] == pytest.approx(1.0)
    # Three flagged: two true illicit plus one licit (0.40).
    assert metrics["precision_illicit"] == pytest.approx(2 / 3)
    assert metrics["predicted_illicit"] == 3


def test_single_class_returns_nan_for_curve_areas():
    """A step with no illicit rows cannot produce a meaningful curve area."""
    metrics = illicit_class_metrics([0, 0, 0], [0.1, 0.2, 0.3])

    assert math.isnan(metrics["pr_auc_illicit"])
    assert math.isnan(metrics["roc_auc"])
    assert metrics["recall_illicit"] == 0.0


def test_confusion_counts_labels_rows_and_columns():
    table = confusion_counts(Y_TRUE, Y_SCORE, threshold=0.5)

    assert list(table.index) == ["actual_licit", "actual_illicit"]
    assert list(table.columns) == ["predicted_licit", "predicted_illicit"]
    # Two licit rows correctly predicted licit; of the two illicit rows, one
    # was caught and one was missed.
    assert table.loc["actual_licit", "predicted_licit"] == 2
    assert table.loc["actual_illicit", "predicted_illicit"] == 1
    assert table.loc["actual_illicit", "predicted_licit"] == 1


def test_rejects_invalid_threshold():
    with pytest.raises(ValueError, match="between 0 and 1"):
        illicit_class_metrics(Y_TRUE, Y_SCORE, threshold=1.5)


def test_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        illicit_class_metrics([0, 1, 0], [0.1, 0.2])


def test_rejects_non_binary_labels():
    with pytest.raises(ValueError, match="only 0 and 1"):
        illicit_class_metrics(np.array([0, 1, 2]), np.array([0.1, 0.5, 0.9]))


def test_plot_confusion_matrix_writes_png(tmp_path):
    output = tmp_path / "figures" / "confusion.png"

    path = plot_confusion_matrix(
        Y_TRUE, Y_SCORE, output, model_name="test_model", threshold=0.5
    )

    assert path == output
    assert path.is_file()
    assert path.stat().st_size > 0


def test_plot_precision_recall_curve_writes_png(tmp_path):
    output = tmp_path / "figures" / "pr_curve.png"

    path = plot_precision_recall_curve(
        Y_TRUE, Y_SCORE, output, model_name="test_model"
    )

    assert path == output
    assert path.is_file()
    assert path.stat().st_size > 0


def test_plot_precision_recall_curve_handles_single_class(tmp_path):
    # A step with no illicit rows must not crash the plot; AP is reported as NaN.
    path = plot_precision_recall_curve(
        [0, 0, 0], [0.1, 0.2, 0.3], tmp_path / "single.png", model_name="single"
    )

    assert path.is_file()
