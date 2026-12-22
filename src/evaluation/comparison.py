"""
Build a validation comparison table from logged MLflow runs.

Every Week 3/4 model logs the same five validation metrics to MLflow. Reading
them back from one place keeps the comparison table consistent with the
experiment tracker, instead of copying numbers by hand into the notebook.
"""

from __future__ import annotations

import mlflow
import pandas as pd

from src.utils.mlflow_utils import configure_mlflow

RUN_NAME_COLUMN = "tags.mlflow.runName"

# MLflow metric name -> human-friendly column name.
VALIDATION_METRICS = {
    "validation_precision_illicit": "precision_illicit",
    "validation_recall_illicit": "recall_illicit",
    "validation_f1_illicit": "f1_illicit",
    "validation_pr_auc_illicit": "pr_auc_illicit",
    "validation_roc_auc": "roc_auc",
}


def load_validation_metrics(
    *,
    tracking_uri: str | None = None,
    experiment_name: str | None = None,
    run_names: list[str] | None = None,
) -> pd.DataFrame:
    """Return one row per run with its validation metrics.

    Parameters
    ----------
    tracking_uri:
        MLflow store to read. Defaults to the local ``mlruns`` directory.
    experiment_name:
        Experiment to query. Defaults to the project experiment.
    run_names:
        Optional allow-list of run names. If a run was executed several times,
        only its most recent execution is kept.

    Returns
    -------
    pandas.DataFrame
        Columns ``run_name``, ``model``, ``feature_set``, the five validation
        metrics, sorted by PR-AUC (best first).
    """
    configure_mlflow(tracking_uri=tracking_uri, experiment_name=experiment_name)
    runs = mlflow.search_runs()

    if runs.empty:
        raise ValueError("No MLflow runs found; execute the model notebooks first")

    if run_names is not None:
        runs = runs[runs[RUN_NAME_COLUMN].isin(run_names)]
        missing = sorted(set(run_names) - set(runs[RUN_NAME_COLUMN]))
        if missing:
            raise ValueError(f"Missing MLflow runs: {missing}")

    # A notebook can be re-executed, which logs the same run name again. Keep the
    # newest execution so the table does not list duplicates.
    if "start_time" in runs.columns:
        runs = runs.sort_values("start_time").drop_duplicates(RUN_NAME_COLUMN, keep="last")

    table = pd.DataFrame({"run_name": runs[RUN_NAME_COLUMN].to_numpy()})
    table["model"] = _column_or_default(runs, "params.model", "unknown")
    table["feature_set"] = _column_or_default(runs, "params.feature_set", "all")

    for metric_name, column_name in VALIDATION_METRICS.items():
        source_column = f"metrics.{metric_name}"
        if source_column in runs.columns:
            table[column_name] = runs[source_column].to_numpy()
        else:
            table[column_name] = float("nan")

    return table.sort_values("pr_auc_illicit", ascending=False).reset_index(drop=True)


def _column_or_default(runs: pd.DataFrame, column: str, default: str) -> list:
    """Return a column as a list, filling NaN or absent values with a default."""
    if column not in runs.columns:
        return [default] * len(runs)
    return runs[column].fillna(default).to_numpy()
