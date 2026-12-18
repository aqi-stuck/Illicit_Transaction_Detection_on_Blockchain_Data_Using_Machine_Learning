"""Tests for rolling precision/recall monitoring and its Prometheus gauges."""

import pytest

from src.monitoring.performance import (
    ROLLING_PRECISION,
    ROLLING_RECALL,
    ROLLING_WINDOW_SIZE,
    RollingPerformanceMonitor,
)


def test_new_monitor_starts_at_zero():
    monitor = RollingPerformanceMonitor(window_size=3)
    snapshot = monitor.snapshot()
    assert snapshot == {
        "precision": 0.0,
        "recall": 0.0,
        "window_size": 0,
        "true_positives": 0,
        "false_positives": 0,
        "false_negatives": 0,
    }
    assert ROLLING_PRECISION._value.get() == 0.0
    assert ROLLING_RECALL._value.get() == 0.0
    assert ROLLING_WINDOW_SIZE._value.get() == 0


def test_precision_and_recall_follow_confusion_counts():
    monitor = RollingPerformanceMonitor(window_size=10)

    first = monitor.observe(true_label=1, predicted_label=1)
    assert first["precision"] == 1.0
    assert first["recall"] == 1.0

    monitor.observe(true_label=1, predicted_label=1)
    monitor.observe(true_label=0, predicted_label=1)  # false positive
    third = monitor.observe(true_label=1, predicted_label=0)  # false negative

    assert third["true_positives"] == 2
    assert third["false_positives"] == 1
    assert third["false_negatives"] == 1
    assert third["precision"] == pytest.approx(2 / 3)
    assert third["recall"] == pytest.approx(2 / 3)
    assert ROLLING_PRECISION._value.get() == pytest.approx(2 / 3)
    assert ROLLING_RECALL._value.get() == pytest.approx(2 / 3)
    assert ROLLING_WINDOW_SIZE._value.get() == 4


def test_window_slides_and_removes_old_outcomes():
    monitor = RollingPerformanceMonitor(window_size=3)
    monitor.observe(1, 1)
    monitor.observe(0, 1)
    monitor.observe(1, 0)
    full = monitor.snapshot()
    assert full["window_size"] == 3
    assert full["precision"] == pytest.approx(0.5)
    assert full["recall"] == pytest.approx(0.5)

    # Evicts the old true positive; the window is now all wrong/negative.
    after_negative = monitor.observe(0, 0)
    assert after_negative["window_size"] == 3
    assert after_negative["true_positives"] == 0
    assert after_negative["precision"] == 0.0
    assert after_negative["recall"] == 0.0

    # Evicts the old false positive; one true positive returns to the window.
    after_positive = monitor.observe(1, 1)
    assert after_positive["true_positives"] == 1
    assert after_positive["false_positives"] == 0
    assert after_positive["false_negatives"] == 1
    assert after_positive["precision"] == 1.0
    assert after_positive["recall"] == 0.5


def test_zero_denominators_report_zero():
    monitor = RollingPerformanceMonitor(window_size=2)
    first = monitor.observe(0, 0)
    assert first["precision"] == 0.0
    assert first["recall"] == 0.0

    second = monitor.observe(0, 1)  # no actual illicit rows yet
    assert second["precision"] == 0.0
    assert second["recall"] == 0.0
    assert second["window_size"] == 2


def test_invalid_labels_are_rejected():
    monitor = RollingPerformanceMonitor(window_size=2)
    for bad_value in (-1, 2, True, False, "1"):
        with pytest.raises(ValueError, match="must be 0 or 1"):
            monitor.observe(bad_value, 0)
        with pytest.raises(ValueError, match="must be 0 or 1"):
            monitor.observe(0, bad_value)

    with pytest.raises(ValueError, match="window_size"):
        RollingPerformanceMonitor(window_size=0)


def test_reset_clears_window_and_gauges():
    monitor = RollingPerformanceMonitor(window_size=2)
    monitor.observe(1, 1)
    monitor.reset()
    assert monitor.snapshot()["window_size"] == 0
    assert ROLLING_PRECISION._value.get() == 0.0
    assert ROLLING_RECALL._value.get() == 0.0
    assert ROLLING_WINDOW_SIZE._value.get() == 0
