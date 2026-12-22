"""
Time-aware hyperparameter search for the boosting models.

Random k-fold cross-validation would mix later time steps into earlier folds, so
a model could "see the future". This search keeps time order intact: every
candidate is trained on the training steps and scored on the later validation
steps (32-34), exactly like the rest of the project.

The search is intentionally small. It is meant to show the procedure and pick a
sensible configuration, not to brute-force the whole parameter space.
"""

from __future__ import annotations

from itertools import product

import pandas as pd

from src.evaluation.metrics import illicit_class_metrics
from src.models.boosting import train_xgboost
from xgboost import XGBClassifier


def expand_grid(param_grid: dict[str, list]) -> list[dict]:
    """Turn ``{"a": [1, 2], "b": [3]}`` into the full cartesian product."""
    keys = list(param_grid)
    return [dict(zip(keys, values)) for values in product(*(param_grid[key] for key in keys))]


def tune_xgboost(
    X_train,
    y_train,
    X_val,
    y_val,
    *,
    param_grid: dict[str, list],
    fixed_params: dict | None = None,
    early_stopping_rounds: int = 30,
    threshold: float = 0.5,
    random_state: int = 42,
    n_jobs: int = -1,
) -> tuple[pd.DataFrame, dict, XGBClassifier]:
    """Grid-search XGBoost with the validation steps as the only selector.

    Parameters
    ----------
    X_train, y_train:
        Training matrix and labels (steps 1-31, optionally SMOTE-resampled).
    X_val, y_val:
        Later validation rows (steps 32-34). Never shuffled with training.
    param_grid:
        Parameters to vary, for example ``{"max_depth": [4, 6]}``.
    fixed_params:
        Parameters held constant for every candidate.
    early_stopping_rounds:
        Rounds without a validation PR-AUC improvement before a run stops.

    Returns
    -------
    (results, best_params, best_model)
        ``results`` is sorted by validation PR-AUC. ``best_model`` is the already
        fitted winner, so the caller does not need to retrain it.
    """
    fixed_params = fixed_params or {}
    results = []
    best_model = None
    best_params: dict = {}
    best_pr_auc = float("-inf")

    for candidate in expand_grid(param_grid):
        model = train_xgboost(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            early_stopping_rounds=early_stopping_rounds,
            random_state=random_state,
            n_jobs=n_jobs,
            **fixed_params,
            **candidate,
        )
        probability = model.predict_proba(X_val)[:, 1]
        metrics = illicit_class_metrics(y_val, probability, threshold=threshold)

        results.append(
            {
                **candidate,
                "best_iteration": int(model.best_iteration),
                "precision_illicit": metrics["precision_illicit"],
                "recall_illicit": metrics["recall_illicit"],
                "f1_illicit": metrics["f1_illicit"],
                "pr_auc_illicit": metrics["pr_auc_illicit"],
                "roc_auc": metrics["roc_auc"],
            }
        )

        if metrics["pr_auc_illicit"] > best_pr_auc:
            best_pr_auc = metrics["pr_auc_illicit"]
            best_params = dict(candidate)
            best_model = model

    results_table = (
        pd.DataFrame(results)
        .sort_values("pr_auc_illicit", ascending=False)
        .reset_index(drop=True)
    )
    return results_table, best_params, best_model
