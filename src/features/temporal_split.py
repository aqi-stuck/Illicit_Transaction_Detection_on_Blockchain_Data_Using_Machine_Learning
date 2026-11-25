"""
src/features/temporal_split.py
--------------------------------
Week 2: Temporal train / val / test split.
  train : time steps  1–34
  val   : time steps 32–34  (last 3 training steps held out)
  test  : time steps 35–49
"""
# TODO: implement in Week 2

TRAIN_STEPS = list(range(1, 35))
VAL_STEPS   = list(range(32, 35))   # overlap with train end
TEST_STEPS  = list(range(35, 50))


def temporal_split(df):
    """Return (train_df, val_df, test_df) using time_step column."""
    train = df[df["time_step"].isin(TRAIN_STEPS)].copy()
    val   = df[df["time_step"].isin(VAL_STEPS)].copy()
    test  = df[df["time_step"].isin(TEST_STEPS)].copy()
    return train, val, test
