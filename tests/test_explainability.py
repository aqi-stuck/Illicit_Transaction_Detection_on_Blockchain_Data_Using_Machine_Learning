"""Checks for Tree SHAP on the fitted XGBoost classifier."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from src.evaluation.explainability import (
    explain_xgboost,
    feature_importance,
    save_shap_plots,
)
from src.models.boosting import train_xgboost


@pytest.fixture(scope="module")
def fitted_tree():
    features, labels = make_classification(n_samples=200, n_features=5, random_state=2)
    features = pd.DataFrame(features, columns=list("abcde"))
    model = train_xgboost(
        features.iloc[:140],
        labels[:140],
        n_estimators=100,
        learning_rate=0.2,
        max_depth=3,
        eval_set=[(features.iloc[140:], labels[140:])],
        early_stopping_rounds=4,
        n_jobs=1,
    )
    return model, features.iloc[140:150]


def test_shap_explains_early_stopped_prediction(fitted_tree):
    model, features = fitted_tree
    assert model.best_iteration + 1 < model.get_booster().num_boosted_rounds()
    explanation = explain_xgboost(model, features)
    margins = model.predict(features, output_margin=True)
    np.testing.assert_allclose(
        explanation.base_values + explanation.values.sum(axis=1),
        margins,
        rtol=1e-5,
        atol=1e-4,
    )


def test_importance_is_sorted_and_covers_features(fitted_tree):
    model, features = fitted_tree
    importance = feature_importance(explain_xgboost(model, features))
    assert set(importance["feature"]) == set(features.columns)
    assert importance["mean_abs_shap"].is_monotonic_decreasing
    assert (importance["mean_abs_shap"] >= 0).all()


def test_reordered_or_empty_features_are_rejected(fitted_tree):
    model, features = fitted_tree
    with pytest.raises(ValueError, match="names and order"):
        explain_xgboost(model, features[features.columns[::-1]])
    with pytest.raises(ValueError, match="non-empty"):
        explain_xgboost(model, features.iloc[:0])


def test_three_plots_are_written(fitted_tree, tmp_path):
    model, features = fitted_tree
    explanation = explain_xgboost(model, features)
    paths = save_shap_plots(explanation, features, tmp_path, max_display=3)
    assert set(paths) == {"bar", "beeswarm", "waterfall"}
    assert all(path.is_file() and path.stat().st_size > 0 for path in paths.values())
