"""Tests for the Week 4 feature sets."""

import pandas as pd

from src.features.build_features import (
    get_aggregated_features,
    get_all_features,
    get_feature_sets,
    get_local_features,
)


def _fake_transactions(n_rows: int = 3) -> pd.DataFrame:
    data = {f"feat_{i}": range(i, i + n_rows) for i in range(1, 166)}
    data["time_step"] = [1, 2, 3]
    data["label_int"] = [0, 1, 0]
    return pd.DataFrame(data)


def test_local_features_are_the_first_94():
    df = _fake_transactions()

    local = get_local_features(df)

    assert local.shape[1] == 94
    assert local.columns[0] == "feat_1"
    assert local.columns[-1] == "feat_94"


def test_aggregated_features_are_the_remaining_71():
    df = _fake_transactions()

    aggregated = get_aggregated_features(df)

    assert aggregated.shape[1] == 71
    assert aggregated.columns[0] == "feat_95"
    assert aggregated.columns[-1] == "feat_165"


def test_all_features_combines_local_and_aggregated():
    df = _fake_transactions()

    all_features = get_all_features(df)

    assert all_features.shape[1] == 165
    assert list(all_features.columns) == [f"feat_{i}" for i in range(1, 166)]
    # Non-feature columns are not included.
    assert "time_step" not in all_features.columns
    assert "label_int" not in all_features.columns


def test_feature_sets_returns_the_two_comparison_sets():
    df = _fake_transactions()

    feature_sets = get_feature_sets(df)

    assert set(feature_sets) == {"local", "local_plus_aggregated"}
    assert feature_sets["local"].shape[1] == 94
    assert feature_sets["local_plus_aggregated"].shape[1] == 165
    # The full set is exactly local followed by the aggregates.
    assert list(feature_sets["local_plus_aggregated"].columns) == list(
        get_local_features(df).columns
    ) + list(get_aggregated_features(df).columns)
