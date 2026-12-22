"""Tests for validation threshold tuning."""

import pandas as pd
import pytest

from src.evaluation.threshold import best_threshold, plot_threshold_curves, sweep_thresholds

# Two licit (0) and two illicit (1) rows, with scores for the illicit class.
Y_TRUE = [0, 0, 1, 1]
Y_SCORE = [0.10, 0.40, 0.35, 0.80]


def test_sweep_returns_one_row_per_threshold():
    thresholds = [0.2, 0.5, 0.8]

    table = sweep_thresholds(Y_TRUE, Y_SCORE, thresholds=thresholds)

    assert list(table.index) == thresholds
    assert {"precision_illicit", "recall_illicit", "f1_illicit"}.issubset(table.columns)


def test_lower_threshold_does_not_reduce_recall():
    table = sweep_thresholds(Y_TRUE, Y_SCORE, thresholds=[0.2, 0.5, 0.8])

    recalls = table["recall_illicit"].tolist()
    assert recalls[0] >= recalls[1] >= recalls[2]


def test_best_threshold_maximises_the_requested_metric():
    # At 0.3 both illicit rows are caught and only one false alarm is raised,
    # so F1 is 2*(2/3)*1/((2/3)+1) = 0.8, higher than at 0.5 or 0.8.
    threshold = best_threshold(Y_TRUE, Y_SCORE, thresholds=[0.3, 0.5, 0.8])

    assert threshold == pytest.approx(0.3)


def test_best_threshold_rejects_unknown_metric():
    with pytest.raises(KeyError, match="Unknown metric"):
        best_threshold(Y_TRUE, Y_SCORE, metric="accuracy", thresholds=[0.5])


def test_plot_threshold_curves_writes_png(tmp_path):
    table = sweep_thresholds(Y_TRUE, Y_SCORE, thresholds=[0.2, 0.5, 0.8])
    output = tmp_path / "figures" / "thresholds.png"

    path = plot_threshold_curves(table, output, model_name="test_model")

    assert path == output
    assert path.is_file()
    assert path.stat().st_size > 0


def test_plot_threshold_curves_requires_f1_column(tmp_path):
    table = pd.DataFrame({"precision_illicit": [0.5]}, index=pd.Index([0.5], name="threshold"))

    with pytest.raises(KeyError, match="f1_illicit"):
        plot_threshold_curves(table, tmp_path / "missing.png")
