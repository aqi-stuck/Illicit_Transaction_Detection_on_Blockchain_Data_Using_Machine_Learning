"""Tests for plotting and pooling previously calculated time-step metrics."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.temporal_performance import plot_temporal_performance, summarize_window


def example_table():
    return pd.DataFrame(
        {
            "rows": [10, 10, 10],
            "illicit_rows": [4, 2, 1],
            "true_positives": [3, 0, 0],
            "false_positives": [1, 1, 0],
            "false_negatives": [1, 2, 1],
            "precision_illicit": [0.75, 0.0, np.nan],
            "recall_illicit": [0.75, 0.0, 0.0],
            "f1_illicit": [0.75, 0.0, 0.0],
        },
        index=pd.Index([42, 43, 44], name="time_step"),
    )


def test_window_summary_pools_counts_instead_of_averaging_scores():
    result = summarize_window(example_table(), 42, 43)
    assert result["rows"] == 20
    assert result["illicit_rows"] == 6
    assert result["true_positives"] == 3
    assert result["false_positives"] == 2
    assert result["false_negatives"] == 3
    assert result["precision_illicit"] == pytest.approx(3 / 5)
    assert result["recall_illicit"] == pytest.approx(3 / 6)
    assert result["f1_illicit"] == pytest.approx(6 / 11)


def test_plot_writes_png_without_changing_undefined_precision(tmp_path):
    table = example_table()
    path = plot_temporal_performance(
        table, tmp_path / "plots" / "performance.png", model_name="tree", threshold=0.55
    )
    assert path.is_file() and path.stat().st_size > 0
    assert np.isnan(table.loc[44, "precision_illicit"])


def test_bad_support_and_missing_columns_are_rejected(tmp_path):
    table = example_table()
    table.loc[43, "false_negatives"] = 1
    with pytest.raises(ValueError, match="illicit support"):
        summarize_window(table, 42, 44)
    with pytest.raises(ValueError, match="missing columns"):
        plot_temporal_performance(
            example_table().drop(columns="f1_illicit"),
            tmp_path / "bad.png",
            model_name="tree",
            threshold=0.55,
        )


def test_empty_window_and_invalid_threshold_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="No time steps"):
        summarize_window(example_table(), 45, 49)
    with pytest.raises(ValueError, match="threshold"):
        plot_temporal_performance(
            example_table(), tmp_path / "bad.png", model_name="tree", threshold=1.1
        )
