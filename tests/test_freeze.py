"""Tests for saving and using the frozen inference bundle."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from src.models.boosting import train_xgboost
from src.models.freeze import (
    load_frozen_bundle,
    make_frozen_bundle,
    predict_frozen,
    save_frozen_bundle,
)


@pytest.fixture
def fitted_bundle():
    values, labels = make_classification(
        n_samples=80, n_features=3, n_informative=2, n_redundant=0, random_state=4
    )
    features = pd.DataFrame(values, columns=["feat_1", "feat_2", "feat_3"])
    model = train_xgboost(features, labels, n_estimators=8, n_jobs=1)
    return make_frozen_bundle(
        model,
        feature_names=list(features.columns),
        threshold=0.55,
        metadata={"model": "xgboost", "test_evaluated": False},
    ), features.iloc[:5]


def test_bundle_round_trip_and_prediction(fitted_bundle, tmp_path):
    bundle, features = fitted_bundle
    path = save_frozen_bundle(bundle, tmp_path / "model.joblib")
    loaded = load_frozen_bundle(path)
    predictions = predict_frozen(loaded, features)
    assert path.is_file()
    assert list(predictions.columns) == ["illicit_probability", "predicted_label"]
    assert len(predictions) == len(features)
    assert set(predictions["predicted_label"].unique()).issubset({0, 1})


def test_feature_order_is_required(fitted_bundle):
    bundle, features = fitted_bundle
    with pytest.raises(ValueError, match="names and order"):
        predict_frozen(bundle, features[features.columns[::-1]])


def test_bundle_rejects_invalid_threshold(fitted_bundle):
    bundle, _ = fitted_bundle
    with pytest.raises(ValueError, match="between 0 and 1"):
        make_frozen_bundle(
            bundle["model"], feature_names=bundle["feature_names"], threshold=1.2
        )


def test_model_feature_count_is_checked(fitted_bundle):
    bundle, _ = fitted_bundle
    with pytest.raises(ValueError, match="feature_names length"):
        make_frozen_bundle(
            bundle["model"], feature_names=["wrong"], threshold=0.5
        )
