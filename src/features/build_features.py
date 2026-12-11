"""
src/features/build_features.py
--------------------------------
Week 4: feature experiments - local only vs local + aggregated.

The Elliptic dataset gives every transaction 94 local features (feat_1..feat_94)
and 71 aggregated features (feat_95..feat_165) that summarise its neighbourhood.
The Week 4 experiment trains the same model twice - once on local features only
and once on all 165 - to see whether the neighbourhood information helps.

Scaling is fit on training data only (Week 3).
"""

from __future__ import annotations

LOCAL_FEATURES = [f"feat_{i}" for i in range(1, 95)]
AGGREGATED_FEATURES = [f"feat_{i}" for i in range(95, 166)]
ALL_FEATURES = LOCAL_FEATURES + AGGREGATED_FEATURES


def get_local_features(df):
    """Return feat_1 ... feat_94 (local transaction features)."""
    return df[LOCAL_FEATURES]


def get_aggregated_features(df):
    """Return feat_95 ... feat_165 (aggregated neighbourhood features)."""
    return df[AGGREGATED_FEATURES]


def get_all_features(df):
    """Return feat_1 ... feat_165 (local + aggregated neighbourhood features)."""
    return df[ALL_FEATURES]


def get_feature_sets(df):
    """Return the two named feature sets compared in the Week 4 experiment.

    Keys
    ----
    "local":
        The 94 per-transaction features.
    "local_plus_aggregated":
        All 165 features, i.e. local plus neighbourhood aggregates.
    """
    return {
        "local": get_local_features(df),
        "local_plus_aggregated": get_all_features(df),
    }
