"""Feature-drift monitoring with a Population Stability Index (PSI) gauge.

PSI compares the distribution of recent requests with the distribution seen
during training. A small score means the inputs still look familiar; a large
score means the model is being asked about a different population.

The score is exposed to Prometheus as ``illicit_drift_psi``. The gauge holds
the *worst* per-feature PSI in the current rolling window, because a single
badly shifted feature is enough to invalidate the model's assumptions.

A two-sample Kolmogorov-Smirnov statistic is also provided for offline
analysis. It is not wired into the app because that would require keeping raw
training samples in memory.
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
from prometheus_client import Gauge

# ── Prometheus gauges ────────────────────────────────────────────────────────
DRIFT_PSI = Gauge(
    "illicit_drift_psi",
    "Worst per-feature PSI between recent requests and the training reference",
)
DRIFT_WINDOW_SIZE = Gauge(
    "illicit_drift_window_size",
    "Number of recent transactions used for the latest drift score",
)

# PSI is undefined for empty bins, so replace zeros with a small probability.
PSI_EPSILON = 1e-6
DEFAULT_BINS = 10


# ── small helpers ────────────────────────────────────────────────────────────
def _as_sample(values: Iterable[float]) -> np.ndarray:
    """Return a finite 1-D float array, rejecting empty or invalid samples."""
    sample = np.asarray(list(values), dtype=float)
    sample = sample[np.isfinite(sample)]
    if sample.size == 0:
        raise ValueError("drift scores need at least one finite value")
    return sample


def _stored_edges(reference: np.ndarray, bins: int) -> np.ndarray:
    """Choose compact bin edges that describe the reference distribution.

    Features with few distinct values (common in the Elliptic dataset) get one
    bin per value. Continuous features get quantile bins so every reference bin
    contains roughly the same number of transactions.
    """
    unique_values = np.unique(reference)
    if unique_values.size == 1:
        # A constant reference feature needs a narrow bin around the value so
        # deviations in either direction produce drift instead of being hidden.
        value = float(unique_values[0])
        delta = max(abs(value) * 1e-6, 1e-6)
        return np.array([value - delta, value, value + delta])
    if unique_values.size <= bins:
        return unique_values
    quantiles = np.quantile(reference, np.linspace(0.0, 1.0, bins + 1))
    return np.unique(quantiles)


def _bin_edges(stored: np.ndarray) -> np.ndarray:
    """Add open-ended outer bins so unseen extreme values still count."""
    stored = np.asarray(stored, dtype=float)
    if stored.size == 0:
        raise ValueError("bin edges must not be empty")
    return np.concatenate(([-np.inf], stored, [np.inf]))


def _fit_bins(reference: np.ndarray, bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Return stored edges and reference bin proportions."""
    if bins < 1:
        raise ValueError("bins must be at least 1")
    stored = _stored_edges(reference, bins)
    edges = _bin_edges(stored)
    counts, _ = np.histogram(reference, bins=edges)
    total = counts.sum()
    if total == 0:
        raise ValueError("could not place reference values into bins")
    return stored, counts / total


def _psi_from_bins(
    current: np.ndarray,
    stored_edges: Iterable[float],
    expected: Iterable[float],
    *,
    epsilon: float = PSI_EPSILON,
) -> float:
    """Compute PSI for one feature using pre-computed reference bins."""
    current = _as_sample(current)
    expected = np.asarray(list(expected), dtype=float)
    edges = _bin_edges(np.asarray(list(stored_edges), dtype=float))
    if expected.size != edges.size - 1:
        raise ValueError("expected proportions do not match the bin edges")

    counts, _ = np.histogram(current, bins=edges)
    total = counts.sum()
    if total == 0:
        raise ValueError("could not place current values into bins")

    actual = counts / total
    expected = np.clip(expected, epsilon, None)
    actual = np.clip(actual, epsilon, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


# ── public scores ────────────────────────────────────────────────────────────
def psi(
    reference: Iterable[float],
    current: Iterable[float],
    *,
    bins: int = DEFAULT_BINS,
) -> float:
    """Population Stability Index between a reference and a current sample.

    Rules of thumb: below 0.10 is stable, 0.10-0.25 is worth watching, and
    above 0.25 indicates a meaningful shift.
    """
    reference = _as_sample(reference)
    stored, expected = _fit_bins(reference, bins)
    return _psi_from_bins(current, stored, expected)


def ks_statistic(reference: Iterable[float], current: Iterable[float]) -> float:
    """Two-sample Kolmogorov-Smirnov statistic (0 = identical, 1 = disjoint)."""
    reference = np.sort(_as_sample(reference))
    current = np.sort(_as_sample(current))
    grid = np.unique(np.concatenate([reference, current]))
    reference_cdf = np.searchsorted(reference, grid, side="right") / reference.size
    current_cdf = np.searchsorted(current, grid, side="right") / current.size
    return float(np.max(np.abs(reference_cdf - current_cdf)))


# ── reference summary: build, save, load ─────────────────────────────────────
def build_drift_reference(
    features,
    *,
    bins: int = DEFAULT_BINS,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarise a reference feature table as bin edges and proportions.

    ``features`` is a pandas DataFrame with one column per model feature.
    Only the compact summary is stored; raw training rows are not needed at
    inference time.
    """
    if not hasattr(features, "columns"):
        raise TypeError("features must be a pandas DataFrame")

    feature_names = list(features.columns)
    if not feature_names:
        raise ValueError("features must contain at least one column")

    summaries = {}
    for name in feature_names:
        values = _as_sample(features[name].to_numpy())
        stored, expected = _fit_bins(values, bins)
        summaries[name] = {
            "edges": [float(value) for value in stored],
            "expected": [float(value) for value in expected],
        }

    return {
        "version": 1,
        "bins": int(bins),
        "feature_names": feature_names,
        "features": summaries,
        "metadata": dict(metadata or {}),
    }


def save_drift_reference(reference: Mapping[str, Any], output_path) -> Path:
    """Write the drift summary as JSON next to the model artefacts."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(reference, indent=2), encoding="utf-8")
    return path


def load_drift_reference(path) -> dict[str, Any]:
    """Load and lightly validate a drift summary written by this module."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {"feature_names", "features"}
    missing = required - set(payload)
    if missing:
        raise KeyError(f"drift reference is missing: {sorted(missing)}")

    feature_names = list(payload["feature_names"])
    if not feature_names:
        raise ValueError("drift reference has no feature names")
    for name in feature_names:
        summary = payload["features"].get(name)
        if summary is None:
            raise KeyError(f"drift reference is missing feature {name!r}")
        if len(summary["expected"]) != len(_bin_edges(summary["edges"])) - 1:
            raise ValueError(f"drift bins are inconsistent for feature {name!r}")
    return payload


# ── rolling monitor used by the API ──────────────────────────────────────────
class FeatureDriftMonitor:
    """Keep a rolling window of requests and update the PSI gauge.

    The first score is produced once ``window_size`` transactions have arrived.
    After that, scores are refreshed every ``update_every`` transactions so a
    busy service does not recompute 165 features on every request.
    """

    def __init__(
        self,
        reference: Mapping[str, Any],
        *,
        window_size: int = 500,
        update_every: int = 100,
    ):
        if window_size < 2:
            raise ValueError("window_size must be at least 2")
        if update_every < 1:
            raise ValueError("update_every must be at least 1")
        if update_every > window_size:
            raise ValueError("update_every must not exceed window_size")

        self.feature_names = list(reference["feature_names"])
        self.summaries = reference["features"]
        self.window_size = int(window_size)
        self.update_every = int(update_every)

        self._window: deque[np.ndarray] = deque(maxlen=self.window_size)
        self._since_update = 0
        self.last_scores: dict[str, float] = {}

        # A new monitor starts from a clean, clearly uninformative state.
        DRIFT_PSI.set(0.0)
        DRIFT_WINDOW_SIZE.set(0)

    def observe(self, feature_values: Mapping[str, float]) -> float | None:
        """Add one transaction and return a fresh PSI score when due."""
        missing = [name for name in self.feature_names if name not in feature_values]
        if missing:
            raise KeyError(f"missing drift features: {missing[:5]}")

        row = np.array(
            [float(feature_values[name]) for name in self.feature_names],
            dtype=float,
        )
        if not np.isfinite(row).all():
            raise ValueError("drift features must all be finite")

        self._window.append(row)
        self._since_update += 1
        DRIFT_WINDOW_SIZE.set(len(self._window))

        if len(self._window) < self.window_size:
            return None
        if self._since_update < self.update_every:
            return None

        self._since_update = 0
        return self.update()

    def update(self) -> float:
        """Recompute every feature's PSI and publish the worst score."""
        if not self._window:
            return 0.0

        matrix = np.asarray(self._window)
        scores = {}
        for index, name in enumerate(self.feature_names):
            summary = self.summaries[name]
            scores[name] = _psi_from_bins(
                matrix[:, index],
                summary["edges"],
                summary["expected"],
            )

        self.last_scores = scores
        worst_score = max(scores.values())
        DRIFT_PSI.set(worst_score)
        DRIFT_WINDOW_SIZE.set(len(self._window))
        return worst_score
