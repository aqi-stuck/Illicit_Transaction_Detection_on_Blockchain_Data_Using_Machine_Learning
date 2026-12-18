"""Rolling precision and recall monitoring from delayed ground-truth labels.

A prediction is made without knowing whether the transaction was really
illicit. Later, the replay script (or a labelling pipeline) reports the true
outcome to the API. This module keeps a rolling window of those
``(true_label, predicted_label)`` pairs and exposes the illicit-class precision
and recall as Prometheus gauges.

Precision and recall are only published once labelled outcomes arrive; missing
outcomes never block inference.
"""

from __future__ import annotations

from collections import deque

from prometheus_client import Gauge

# ── Prometheus gauges ────────────────────────────────────────────────────────
ROLLING_PRECISION = Gauge(
    "illicit_rolling_precision",
    "Illicit-class precision over the latest labelled outcomes",
)
ROLLING_RECALL = Gauge(
    "illicit_rolling_recall",
    "Illicit-class recall over the latest labelled outcomes",
)
ROLLING_WINDOW_SIZE = Gauge(
    "illicit_rolling_window_size",
    "Number of labelled outcomes in the latest precision/recall window",
)

VALID_LABELS = (0, 1)  # 0 = licit, 1 = illicit


def _validated_label(value, name: str) -> int:
    """Return an integer 0/1 label or raise a clear ValueError."""
    if isinstance(value, bool) or value not in VALID_LABELS:
        raise ValueError(f"{name} must be 0 or 1, got {value!r}")
    return int(value)


def _confusion_parts(true_label: int, predicted_label: int) -> tuple[int, int, int]:
    """Return (TP, FP, FN) contributed by one outcome for the illicit class."""
    true_positive = int(true_label == 1 and predicted_label == 1)
    false_positive = int(true_label == 0 and predicted_label == 1)
    false_negative = int(true_label == 1 and predicted_label == 0)
    return true_positive, false_positive, false_negative


def _safe_ratio(numerator: int, denominator: int) -> float:
    """Return numerator / denominator, or 0.0 when undefined."""
    if denominator == 0:
        return 0.0
    return float(numerator) / float(denominator)


class RollingPerformanceMonitor:
    """Track illicit-class precision and recall over recent labelled outcomes.

    The monitor keeps the latest ``window_size`` outcomes. When an old outcome
    leaves the window, its confusion-matrix contribution is subtracted, so each
    new outcome updates the gauges in constant time.

    Precision or recall is reported as 0.0 when its denominator is zero (no
    predicted positives for precision, or no actual positives for recall).
    With a small window this can happen briefly even though the metric is
    technically undefined; treat 0.0 there as "no evidence yet".
    """

    def __init__(self, *, window_size: int = 500):
        if window_size < 1:
            raise ValueError("window_size must be at least 1")
        self.window_size = int(window_size)

        self._outcomes: deque[tuple[int, int]] = deque()
        self._true_positives = 0
        self._false_positives = 0
        self._false_negatives = 0
        self.last_precision = 0.0
        self.last_recall = 0.0
        self._publish()

    def observe(self, true_label: int, predicted_label: int) -> dict[str, float]:
        """Record one delayed outcome and return the updated summary."""
        true_label = _validated_label(true_label, "true_label")
        predicted_label = _validated_label(predicted_label, "predicted_label")

        if len(self._outcomes) == self.window_size:
            old_tp, old_fp, old_fn = _confusion_parts(*self._outcomes.popleft())
            self._true_positives -= old_tp
            self._false_positives -= old_fp
            self._false_negatives -= old_fn

        self._outcomes.append((true_label, predicted_label))
        new_tp, new_fp, new_fn = _confusion_parts(true_label, predicted_label)
        self._true_positives += new_tp
        self._false_positives += new_fp
        self._false_negatives += new_fn

        predicted_illicit = self._true_positives + self._false_positives
        actual_illicit = self._true_positives + self._false_negatives
        self.last_precision = _safe_ratio(self._true_positives, predicted_illicit)
        self.last_recall = _safe_ratio(self._true_positives, actual_illicit)
        self._publish()
        return self.snapshot()

    def snapshot(self) -> dict[str, float]:
        """Return current gauges plus the raw confusion counts."""
        return {
            "precision": self.last_precision,
            "recall": self.last_recall,
            "window_size": len(self._outcomes),
            "true_positives": self._true_positives,
            "false_positives": self._false_positives,
            "false_negatives": self._false_negatives,
        }

    def reset(self) -> None:
        """Clear the window and return the gauges to their starting values."""
        self._outcomes.clear()
        self._true_positives = 0
        self._false_positives = 0
        self._false_negatives = 0
        self.last_precision = 0.0
        self.last_recall = 0.0
        self._publish()

    def _publish(self) -> None:
        """Write the current values to the process-wide Prometheus gauges."""
        ROLLING_PRECISION.set(self.last_precision)
        ROLLING_RECALL.set(self.last_recall)
        ROLLING_WINDOW_SIZE.set(len(self._outcomes))
