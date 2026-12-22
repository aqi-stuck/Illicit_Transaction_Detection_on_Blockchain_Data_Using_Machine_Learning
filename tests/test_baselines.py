import numpy as np
import pandas as pd

from src.models.baselines import train_logistic_regression, train_random_forest


def test_logistic_regression_baseline_fits_binary_training_data():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(80, 4)), columns=list("abcd"))
    y = pd.Series((X["a"] + X["b"] > 0).astype(int))

    model = train_logistic_regression(X, y)

    assert model.classes_.tolist() == [0, 1]
    assert model.n_features_in_ == 4
    assert model.n_iter_.max() <= 1000
    assert model.predict_proba(X).shape == (80, 2)


def test_logistic_regression_baseline_is_unweighted_by_default():
    X = pd.DataFrame({"x": [-2.0, -1.0, 1.0, 2.0]})
    y = pd.Series([0, 0, 1, 1])

    model = train_logistic_regression(X, y)

    assert model.class_weight is None


def test_random_forest_baseline_fits_binary_training_data():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(80, 4)), columns=list("abcd"))
    y = pd.Series((X["a"] + X["b"] > 0).astype(int))

    model = train_random_forest(X, y, n_estimators=10, n_jobs=1)

    assert model.classes_.tolist() == [0, 1]
    assert model.n_features_in_ == 4
    assert len(model.estimators_) == 10
    assert model.predict_proba(X).shape == (80, 2)


def test_random_forest_baseline_is_unweighted_by_default():
    X = pd.DataFrame({"x": [-2.0, -1.0, 1.0, 2.0]})
    y = pd.Series([0, 0, 1, 1])

    model = train_random_forest(X, y, n_estimators=5, n_jobs=1)

    assert model.class_weight is None
