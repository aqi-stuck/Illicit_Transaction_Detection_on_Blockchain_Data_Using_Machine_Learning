"""Tests for the MLflow-backed validation comparison table."""

import pytest

from src.evaluation.comparison import load_validation_metrics
from src.utils.mlflow_utils import log_metrics, mlflow_run


def _log_validation_run(tracking_uri, experiment_name, run_name, *, pr_auc, model, feature_set=None):
    params = {"model": model}
    if feature_set is not None:
        params["feature_set"] = feature_set

    with mlflow_run(
        run_name,
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        params=params,
    ):
        log_metrics(
            {
                "validation_precision_illicit": 0.90,
                "validation_recall_illicit": 0.80,
                "validation_f1_illicit": 0.85,
                "validation_pr_auc_illicit": pr_auc,
                "validation_roc_auc": 0.95,
            }
        )


def _isolated_store(tmp_path):
    return str(tmp_path / "mlruns"), "comparison_test"


def test_table_is_sorted_by_pr_auc(tmp_path):
    tracking_uri, experiment = _isolated_store(tmp_path)
    _log_validation_run(tracking_uri, experiment, "run_a", pr_auc=0.80, model="model_a")
    _log_validation_run(tracking_uri, experiment, "run_b", pr_auc=0.90, model="model_b")

    table = load_validation_metrics(tracking_uri=tracking_uri, experiment_name=experiment)

    assert len(table) == 2
    assert table.iloc[0]["run_name"] == "run_b"
    assert table.iloc[0]["pr_auc_illicit"] == pytest.approx(0.90)
    assert table.iloc[0]["model"] == "model_b"


def test_run_names_filter_keeps_only_requested_runs(tmp_path):
    tracking_uri, experiment = _isolated_store(tmp_path)
    _log_validation_run(tracking_uri, experiment, "run_a", pr_auc=0.80, model="model_a")
    _log_validation_run(tracking_uri, experiment, "run_b", pr_auc=0.90, model="model_b")

    table = load_validation_metrics(
        tracking_uri=tracking_uri,
        experiment_name=experiment,
        run_names=["run_a"],
    )

    assert list(table["run_name"]) == ["run_a"]


def test_missing_run_name_raises(tmp_path):
    tracking_uri, experiment = _isolated_store(tmp_path)
    _log_validation_run(tracking_uri, experiment, "run_a", pr_auc=0.80, model="model_a")

    with pytest.raises(ValueError, match="Missing MLflow runs"):
        load_validation_metrics(
            tracking_uri=tracking_uri,
            experiment_name=experiment,
            run_names=["does_not_exist"],
        )


def test_feature_set_defaults_to_all_when_absent(tmp_path):
    tracking_uri, experiment = _isolated_store(tmp_path)
    _log_validation_run(tracking_uri, experiment, "run_a", pr_auc=0.80, model="model_a")

    table = load_validation_metrics(tracking_uri=tracking_uri, experiment_name=experiment)

    assert table.iloc[0]["feature_set"] == "all"


def test_explicit_feature_set_is_kept(tmp_path):
    tracking_uri, experiment = _isolated_store(tmp_path)
    _log_validation_run(
        tracking_uri,
        experiment,
        "run_local",
        pr_auc=0.80,
        model="xgboost",
        feature_set="local",
    )

    table = load_validation_metrics(tracking_uri=tracking_uri, experiment_name=experiment)

    assert table.iloc[0]["feature_set"] == "local"
