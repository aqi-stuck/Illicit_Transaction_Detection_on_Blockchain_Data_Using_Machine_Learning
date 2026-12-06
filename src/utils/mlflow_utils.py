"""
MLflow helpers for consistent experiment and run logging.

Tracking configuration defaults to a local file store (``mlruns``) so runs work
without a separate MLflow server. Set MLFLOW_TRACKING_URI and
MLFLOW_EXPERIMENT_NAME in configs/mlflow.env or process environment for a
remote or shared tracking server.
"""

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping

from pathlib import PureWindowsPath

import mlflow


def configure_mlflow(
    tracking_uri: str | None = None,
    experiment_name: str | None = None,
) -> str:
    """Configure MLflow tracking and return the active experiment name."""
    tracking_uri = tracking_uri or "mlruns"
    experiment_name = experiment_name or "illicit_transaction_detection"

    tracking_path = Path(tracking_uri)
    if tracking_path.is_absolute():
        tracking_uri = tracking_path.resolve().as_uri()
    elif ":" in tracking_uri and not "://" in tracking_uri:
        tracking_uri = Path(tracking_uri).resolve().as_uri()

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    return experiment_name


@contextmanager
def mlflow_run(
    run_name: str,
    *,
    params: Mapping[str, Any] | None = None,
    tags: Mapping[str, str] | None = None,
    experiment_name: str | None = None,
    tracking_uri: str | None = None,
) -> Iterator[Any]:
    """Start an MLflow run and optionally log parameters and tags."""
    configure_mlflow(tracking_uri=tracking_uri, experiment_name=experiment_name)

    with mlflow.start_run(run_name=run_name) as run:
        if params:
            mlflow.log_params(dict(params))
        if tags:
            mlflow.set_tags(dict(tags))
        yield run


def log_metrics(metrics: Mapping[str, float]) -> None:
    """Log metric values; reject non-finite values before MLflow sees them."""
    clean = {}
    for name, value in metrics.items():
        numeric = float(value)
        if numeric != numeric or numeric in (float("inf"), float("-inf")):
            raise ValueError(f"Metric {name!r} must be finite, got {value!r}")
        clean[name] = numeric
    mlflow.log_metrics(clean)


def log_artifact(path: str | Path) -> None:
    """Log an existing file as an artifact."""
    artifact = Path(path)
    if not artifact.is_file():
        raise FileNotFoundError(f"Artifact does not exist: {artifact}")
    mlflow.log_artifact(str(artifact))
