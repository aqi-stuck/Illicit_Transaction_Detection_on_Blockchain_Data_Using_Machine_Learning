"""Tests for the consolidated imbalance summary table."""

import pandas as pd
import pytest

from src.evaluation.imbalance_report import build_imbalance_summary, best_treatment_per_metric

# Two licit and two illicit rows per model, with the illicit score in column 2.
Y_TRUE = [0, 0, 1, 1]


def _experiments():
    return {
        "none": {
            "y_score": [0.10, 0.40, 0.35, 0.80],
            "model": "xgboost",
            "training_rows": 100,
            "train_illicit_share": 0.11,
            "scale_pos_weight": 1.0,
        },
        "class_weight": {
            "y_score": [0.20, 0.55, 0.60, 0.90],
            "model": "xgboost",
            "training_rows": 100,
            "train_illicit_share": 0.11,
            "scale_pos_weight": 8.0,
        },
    }


def test_summary_has_one_row_per_treatment():
    summary = build_imbalance_summary(Y_TRUE, _experiments())

    assert list(summary.index) == ["none", "class_weight"]
    assert summary.index.name == "treatment"
    assert len(summary) == 2


def test_summary_contains_both_operating_points():
    summary = build_imbalance_summary(Y_TRUE, _experiments())

    expected = {
        "precision@0.5",
        "recall@0.5",
        "f1@0.5",
        "precision@tuned",
        "recall@tuned",
        "f1@tuned",
        "best_f1_threshold",
        "f1_gain_from_tuning",
        "pr_auc_illicit",
        "roc_auc",
    }
    assert expected.issubset(summary.columns)


def test_tuning_never_lowers_f1_on_the_sweep():
    summary = build_imbalance_summary(Y_TRUE, _experiments())

    # The sweep includes 0.5, so the tuned threshold cannot be worse than it.
    assert (summary["f1@tuned"] >= summary["f1@0.5"] - 1e-12).all()
    assert (summary["f1_gain_from_tuning"] >= -1e-12).all()


def test_metadata_is_carried_through():
    summary = build_imbalance_summary(Y_TRUE, _experiments())

    assert summary.loc["class_weight", "scale_pos_weight"] == pytest.approx(8.0)
    assert summary.loc["none", "training_rows"] == 100
    assert summary.loc["none", "train_illicit_share"] == pytest.approx(0.11)


def test_empty_experiments_are_rejected():
    with pytest.raises(ValueError, match="at least one"):
        build_imbalance_summary(Y_TRUE, {})


def test_best_treatment_per_metric_returns_a_winner_per_column():
    summary = build_imbalance_summary(Y_TRUE, _experiments())

    winners = best_treatment_per_metric(summary, metrics=["pr_auc_illicit", "f1@tuned"])

    assert list(winners.index) == ["pr_auc_illicit", "f1@tuned"]
    for metric in winners.index:
        assert winners[metric] == summary[metric].idxmax()


def test_best_treatment_per_metric_rejects_unknown_column():
    summary = build_imbalance_summary(Y_TRUE, _experiments())

    with pytest.raises(KeyError, match="Unknown metric"):
        best_treatment_per_metric(summary, metrics=["accuracy"])
