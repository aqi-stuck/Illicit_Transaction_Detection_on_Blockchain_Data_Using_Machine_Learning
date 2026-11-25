"""
src/features/build_features.py
--------------------------------
Week 4: Feature experiments — local only vs local + aggregated.
Scaling is fit on training data only (Week 3).
"""
# TODO: implement in Week 3–4


def get_local_features(df):
    """Return feat_1 … feat_94 (local transaction features)."""
    return df[[f"feat_{i}" for i in range(1, 95)]]


def get_all_features(df):
    """Return feat_1 … feat_165 (local + aggregated neighbourhood features)."""
    return df[[f"feat_{i}" for i in range(1, 166)]]
