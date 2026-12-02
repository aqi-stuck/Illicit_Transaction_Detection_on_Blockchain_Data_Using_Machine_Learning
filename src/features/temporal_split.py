"""
src/features/temporal_split.py
--------------------------------
Week 2: Temporal train / val / test split.

  train : time steps  1–31
  val   : time steps 32–34  (the last 3 training-period steps)
  test  : time steps 35–49

The splits are non-overlapping.  In supervised experiments, fit scaling,
imbalanced-data treatments, hyperparameters, and thresholds using train/val
only; evaluate test once after model selection is complete.
"""

TRAIN_STEPS = list(range(1, 32))
VAL_STEPS = list(range(32, 35))
TEST_STEPS = list(range(35, 50))


def temporal_split(df):
    """Return non-overlapping (train_df, val_df, test_df) temporal splits."""
    if "time_step" not in df.columns:
        raise KeyError("temporal_split requires a 'time_step' column")

    train = df[df["time_step"].isin(TRAIN_STEPS)].copy()
    val = df[df["time_step"].isin(VAL_STEPS)].copy()
    test = df[df["time_step"].isin(TEST_STEPS)].copy()

    train_steps = set(train["time_step"].dropna().unique())
    val_steps = set(val["time_step"].dropna().unique())
    test_steps = set(test["time_step"].dropna().unique())

    if train_steps & val_steps:
        raise AssertionError("Train and validation time steps overlap")
    if train_steps & test_steps:
        raise AssertionError("Train and test time steps overlap")
    if val_steps & test_steps:
        raise AssertionError("Validation and test time steps overlap")

    return train, val, test
