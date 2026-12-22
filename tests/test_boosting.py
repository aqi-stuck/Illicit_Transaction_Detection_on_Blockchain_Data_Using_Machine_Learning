"""Tests for the Week 4 boosting estimators."""

import numpy as np
import pandas as pd
import pytest

from src.models.boosting import train_lightgbm, train_xgboost


def _small_binary_data(rows: int = 120, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(rows, 4)), columns=list("abcd"))
    y = pd.Series((X["a"] + X["b"] > 0).astype(int))
    return X, y


def test_xgboost_fits_binary_training_data():
    X, y = _small_binary_data()

    model = train_xgboost(X, y, n_estimators=10, n_jobs=1)

    assert model.classes_.tolist() == [0, 1]
    assert model.n_features_in_ == 4
    assert model.predict_proba(X).shape == (len(X), 2)


def test_xgboost_is_unweighted_by_default():
    X, y = _small_binary_data()

    model = train_xgboost(X, y, n_estimators=5, n_jobs=1)

    assert model.scale_pos_weight == pytest.approx(1.0)


def test_xgboost_early_stopping_requires_eval_set():
    X, y = _small_binary_data()

    with pytest.raises(ValueError, match="requires eval_set"):
        train_xgboost(X, y, early_stopping_rounds=5, n_jobs=1)


def test_xgboost_records_best_iteration_with_early_stopping():
    X, y = _small_binary_data()
    X_train, X_val = X.iloc[:90], X.iloc[90:]
    y_train, y_val = y.iloc[:90], y.iloc[90:]

    model = train_xgboost(
        X_train,
        y_train,
        n_estimators=50,
        eval_set=[(X_val, y_val)],
        early_stopping_rounds=5,
        n_jobs=1,
    )

    assert 0 <= model.best_iteration < 50
    assert model.predict_proba(X_val).shape == (len(X_val), 2)


def test_lightgbm_fits_binary_training_data():
    X, y = _small_binary_data()

    model = train_lightgbm(X, y, n_estimators=10, n_jobs=1)

    assert model.classes_.tolist() == [0, 1]
    assert model.n_features_in_ == 4
    assert model.predict_proba(X).shape == (len(X), 2)


def test_lightgbm_is_unweighted_by_default():
    X, y = _small_binary_data()

    model = train_lightgbm(X, y, n_estimators=5, n_jobs=1)

    assert model.get_params()["scale_pos_weight"] == pytest.approx(1.0)


def test_lightgbm_early_stopping_requires_eval_set():
    X, y = _small_binary_data()

    with pytest.raises(ValueError, match="requires eval_set"):
        train_lightgbm(X, y, early_stopping_rounds=5, n_jobs=1)


def test_lightgbm_records_best_iteration_with_early_stopping():
    X, y = _small_binary_data()
    X_train, X_val = X.iloc[:90], X.iloc[90:]
    y_train, y_val = y.iloc[:90], y.iloc[90:]

    model = train_lightgbm(
        X_train,
        y_train,
        n_estimators=50,
        eval_set=[(X_val, y_val)],
        early_stopping_rounds=5,
        n_jobs=1,
    )

    assert 0 <= model.best_iteration_ < 50
    assert model.predict_proba(X_val).shape == (len(X_val), 2)
