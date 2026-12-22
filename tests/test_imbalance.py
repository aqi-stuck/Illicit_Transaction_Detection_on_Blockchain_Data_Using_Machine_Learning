"""Tests for the Week 5 imbalance treatments."""

import numpy as np
import pandas as pd
import pytest

from src.features.imbalance import apply_smote, positive_class_weight


def test_positive_class_weight_is_negative_to_positive_ratio():
    # Three licit rows for every illicit row -> scale_pos_weight 3.0.
    assert positive_class_weight([0, 0, 0, 1]) == pytest.approx(3.0)


def test_positive_class_weight_is_one_when_balanced():
    assert positive_class_weight([0, 0, 1, 1]) == pytest.approx(1.0)


def test_positive_class_weight_requires_an_illicit_row():
    with pytest.raises(ValueError, match="without any illicit rows"):
        positive_class_weight([0, 0, 0])


def _small_training_frame(rows: int = 60, positives: int = 12):
    rng = np.random.default_rng(42)
    X = pd.DataFrame(
        rng.normal(size=(rows, 3)),
        columns=["feat_1", "feat_2", "feat_3"],
    )
    y = pd.Series([1] * positives + [0] * (rows - positives), name="label_int")
    return X, y


def test_apply_smote_balances_the_training_classes():
    X, y = _small_training_frame()

    X_resampled, y_resampled = apply_smote(X, y, k_neighbors=2)

    assert isinstance(X_resampled, pd.DataFrame)
    assert isinstance(y_resampled, pd.Series)
    assert y_resampled.value_counts().to_dict() == {0: 48, 1: 48}
    assert X_resampled.shape[1] == X.shape[1]


def test_apply_smote_preserves_column_and_target_names():
    X, y = _small_training_frame()

    X_resampled, y_resampled = apply_smote(X, y, k_neighbors=2)

    assert list(X_resampled.columns) == list(X.columns)
    assert y_resampled.name == "label_int"


def test_apply_smote_requires_a_dataframe():
    X, y = _small_training_frame()

    with pytest.raises(TypeError, match="pandas DataFrame"):
        apply_smote(X.to_numpy(), y, k_neighbors=2)
