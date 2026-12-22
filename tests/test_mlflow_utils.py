import math

import mlflow

from src.utils.mlflow_utils import (
    configure_mlflow,
    log_metrics,
    mlflow_run,
)


def test_mlflow_configures_local_experiment(tmp_path):
    tracking_dir = tmp_path / "mlruns"
    configure_mlflow(str(tracking_dir), "test_experiment")

    assert mlflow.get_tracking_uri() == tracking_dir.as_uri()
    experiment = mlflow.get_experiment_by_name("test_experiment")
    assert experiment is not None


def test_mlflow_run_logs_params_and_tags(tmp_path):
    with mlflow_run(
        "baseline_test",
        params={"model": "logistic", "C": 1.0},
        tags={"dataset": "elliptic", "split": "temporal"},
        experiment_name="test_logging",
        tracking_uri=str(tmp_path / "mlruns"),
    ) as run:
        log_metrics({"precision_illicit": 0.75, "f1_illicit": 0.61})
        assert run.info.run_id


def test_log_metrics_rejects_non_finite(tmp_path):
    configure_mlflow(str(tmp_path / "mlruns"), "test_nonfinite")

    with mlflow.start_run():
        try:
            log_metrics({"bad_metric": math.nan})
        except ValueError:
            pass
        else:
            raise AssertionError("Non-finite metric should raise ValueError")
