import pandas as pd

from src.features.temporal_split import (
    TEST_STEPS,
    TRAIN_STEPS,
    VAL_STEPS,
    temporal_split,
)


def test_temporal_split_is_disjoint_and_covers_1_to_49():
    df = pd.DataFrame({
        "time_step": list(range(1, 50)),
        "transaction": [f"tx-{step}" for step in range(1, 50)],
    })

    train, val, test = temporal_split(df)

    assert TRAIN_STEPS == list(range(1, 32))
    assert VAL_STEPS == [32, 33, 34]
    assert TEST_STEPS == list(range(35, 50))

    train_steps = set(train["time_step"])
    val_steps = set(val["time_step"])
    test_steps = set(test["time_step"])

    assert train_steps.isdisjoint(val_steps)
    assert train_steps.isdisjoint(test_steps)
    assert val_steps.isdisjoint(test_steps)
    assert train_steps | val_steps | test_steps == set(range(1, 50))


def test_temporal_split_requires_time_step_column():
    try:
        temporal_split(pd.DataFrame({"txId": [1, 2]}))
    except KeyError as exc:
        assert "time_step" in str(exc)
    else:
        raise AssertionError("Missing time_step should raise KeyError")
