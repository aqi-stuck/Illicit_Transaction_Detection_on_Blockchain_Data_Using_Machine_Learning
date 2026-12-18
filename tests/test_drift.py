"""Tests for PSI/KS drift scores and the Prometheus drift gauge."""

import json

import numpy as np
import pandas as pd
import pytest

from src.monitoring import drift


def test_psi_is_zero_for_identical_samples():
    values = np.linspace(-3, 3, 200)
    assert drift.psi(values, values) == pytest.approx(0.0, abs=1e-12)


def test_psi_grows_when_distribution_shifts():
    rng = np.random.default_rng(7)
    reference = rng.normal(0, 1, 1000)
    slight_shift = rng.normal(0.2, 1, 1000)
    large_shift = rng.normal(4, 1, 1000)

    assert drift.psi(reference, slight_shift) < drift.psi(reference, large_shift)
    assert drift.psi(reference, large_shift) > 0.25


def test_psi_handles_constant_and_binary_features():
    reference = np.full(100, 2.0)
    assert drift.psi(reference, reference) == pytest.approx(0.0, abs=1e-12)
    assert drift.psi(reference, np.full(100, 3.0)) > 0.25

    binary_reference = np.array([0.0] * 50 + [1.0] * 50)
    binary_current = np.array([0.0] * 90 + [1.0] * 10)
    assert drift.psi(binary_reference, binary_reference) == pytest.approx(0.0, abs=1e-12)
    assert drift.psi(binary_reference, binary_current) > 0.25


def test_psi_rejects_empty_or_non_finite_samples():
    with pytest.raises(ValueError, match="finite value"):
        drift.psi([1.0, 2.0], [float("nan")])
    with pytest.raises(ValueError, match="finite value"):
        drift.psi([], [1.0, 2.0])


def test_ks_statistic_is_zero_for_identical_and_one_for_disjoint():
    values = np.linspace(0, 1, 50)
    assert drift.ks_statistic(values, values) == pytest.approx(0.0)
    assert drift.ks_statistic(values, values + 10) == pytest.approx(1.0)
    assert 0.0 < drift.ks_statistic(values, values[:25] + 0.5) <= 1.0


def test_build_save_load_roundtrip(tmp_path):
    frame = pd.DataFrame(
        {
            "feat_a": np.linspace(-2, 2, 300),
            "feat_b": np.array([0.0, 1.0] * 150),
        }
    )
    reference = drift.build_drift_reference(
        frame,
        bins=5,
        metadata={"source": "unit-test"},
    )
    assert reference["feature_names"] == ["feat_a", "feat_b"]
    for name in reference["feature_names"]:
        expected = reference["features"][name]["expected"]
        assert sum(expected) == pytest.approx(1.0)
        assert all(probability >= 0 for probability in expected)

    path = drift.save_drift_reference(reference, tmp_path / "reference.json")
    loaded = drift.load_drift_reference(path)
    assert loaded["feature_names"] == reference["feature_names"]
    assert loaded["features"] == reference["features"]


def test_load_reference_rejects_missing_or_inconsistent_feature(tmp_path):
    bad = {"feature_names": ["feat_a"], "features": {}}
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(KeyError, match="feat_a"):
        drift.load_drift_reference(path)

    inconsistent = {
        "feature_names": ["feat_a"],
        "features": {"feat_a": {"edges": [0.0, 1.0, 2.0], "expected": [1.0]}},
    }
    path.write_text(json.dumps(inconsistent), encoding="utf-8")
    with pytest.raises(ValueError, match="inconsistent"):
        drift.load_drift_reference(path)


def make_reference():
    rng = np.random.default_rng(11)
    frame = pd.DataFrame(
        {
            "feat_a": rng.normal(0, 1, 400),
            "feat_b": np.full(400, 1.0),
        }
    )
    return drift.build_drift_reference(frame, bins=8)


def test_monitor_waits_for_window_then_updates_gauge():
    monitor = drift.FeatureDriftMonitor(
        make_reference(),
        window_size=5,
        update_every=2,
    )
    row = {"feat_a": 0.0, "feat_b": 1.0}

    for _ in range(4):
        assert monitor.observe(row) is None
    assert drift.DRIFT_WINDOW_SIZE._value.get() == 4

    score = monitor.observe(row)
    assert score is not None
    assert score == pytest.approx(max(monitor.last_scores.values()))
    assert drift.DRIFT_PSI._value.get() == pytest.approx(score)
    assert drift.DRIFT_WINDOW_SIZE._value.get() == 5

    # The next update is only due after update_every more observations.
    assert monitor.observe({"feat_a": 5.0, "feat_b": 2.0}) is None
    second_score = monitor.observe({"feat_a": 5.0, "feat_b": 2.0})
    assert second_score is not None
    assert second_score != pytest.approx(score)
    assert monitor.last_scores["feat_b"] > 1.0
    assert drift.DRIFT_PSI._value.get() == pytest.approx(second_score)


def test_monitor_rejects_bad_features():
    monitor = drift.FeatureDriftMonitor(make_reference(), window_size=2, update_every=1)
    with pytest.raises(KeyError, match="missing drift features"):
        monitor.observe({"feat_a": 1.0})
    with pytest.raises(ValueError, match="finite"):
        monitor.observe({"feat_a": float("inf"), "feat_b": 1.0})
