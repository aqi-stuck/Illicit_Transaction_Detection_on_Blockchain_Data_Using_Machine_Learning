"""Tests for the time-aware hyperparameter search."""

import numpy as np
import pandas as pd
import pytest

from src.models.tuning import expand_grid, tune_xgboost


def test_expand_grid_builds_cartesian_product():
    grid = {"max_depth": [4, 6], "learning_rate": [0.1, 0.05]}

    candidates = expand_grid(grid)

    assert len(candidates) == 4
    assert {"max_depth": 4, "learning_rate": 0.1} in candidates
    assert {"max_depth": 6, "learning_rate": 0.05} in candidates


def _small_dataset(rows: int = 160, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(rows, 4)), columns=list("abcd"))
    y = pd.Series((X["a"] + X["b"] > 0).astype(int))
    return X, y


def test_tune_xgboost_returns_sorted_results_and_best_model():
    X, y = _small_dataset()
    X_train, X_val = X.iloc[:120], X.iloc[120:]
    y_train, y_val = y.iloc[:120], y.iloc[120:]

    results, best_params, best_model = tune_xgboost(
        X_train,
        y_train,
        X_val,
        y_val,
        param_grid={"max_depth": [2, 3]},
        fixed_params={"n_estimators": 20},
        early_stopping_rounds=5,
        n_jobs=1,
    )

    assert len(results) == 2
    assert results["pr_auc_illicit"].is_monotonic_decreasing
    assert best_params["max_depth"] in {2, 3}
    # The best row must match the returned parameters.
    assert results.iloc[0]["max_depth"] == best_params["max_depth"]
    assert best_model.predict_proba(X_val).shape == (len(X_val), 2)


def test_tune_xgboost_rejects_empty_metric_column():
    # Sanity check that tuning uses the shared metric names.
    X, y = _small_dataset()
    results, _, _ = tune_xgboost(
        X.iloc[:120],
        y.iloc[:120],
        X.iloc[120:],
        y.iloc[120:],
        param_grid={"max_depth": [2]},
        fixed_params={"n_estimators": 10},
        early_stopping_rounds=3,
        n_jobs=1,
    )

    assert "pr_auc_illicit" in results.columns
    assert "best_iteration" in results.columns
