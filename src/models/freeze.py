"""Freeze the selected tabular model for later inference.

The selected XGBoost model uses raw tree features, so scaling is intentionally
not applied. The bundle still stores ``scaler=None`` explicitly, preventing a
future API from silently inventing a different preprocessing step.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


def make_frozen_bundle(
    model,
    *,
    feature_names: list[str],
    threshold: float,
    scaler: Any = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a serialisable model, preprocessing and threshold bundle."""
    if not feature_names:
        raise ValueError("feature_names must not be empty")
    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    if hasattr(model, "n_features_in_") and model.n_features_in_ != len(feature_names):
        raise ValueError("feature_names length does not match the fitted model")
    return {
        "model": model,
        "scaler": scaler,
        "threshold": float(threshold),
        "feature_names": list(feature_names),
        "metadata": dict(metadata or {}),
    }


def save_frozen_bundle(bundle: dict[str, Any], output_path) -> Path:
    """Validate and save a bundle with joblib."""
    required = {"model", "scaler", "threshold", "feature_names", "metadata"}
    missing = required - set(bundle)
    if missing:
        raise KeyError(f"Frozen bundle is missing: {sorted(missing)}")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load_frozen_bundle(path) -> dict[str, Any]:
    """Load a frozen bundle and validate its public inference fields."""
    bundle = joblib.load(path)
    required = {"model", "scaler", "threshold", "feature_names", "metadata"}
    missing = required - set(bundle)
    if missing:
        raise KeyError(f"Frozen bundle is missing: {sorted(missing)}")
    if not 0.0 <= float(bundle["threshold"]) <= 1.0:
        raise ValueError("Frozen threshold must be between 0 and 1")
    return bundle


def predict_frozen(bundle: dict[str, Any], features: pd.DataFrame) -> pd.DataFrame:
    """Apply the frozen preprocessing/model/threshold to named feature rows."""
    names = bundle["feature_names"]
    if not isinstance(features, pd.DataFrame):
        raise TypeError("features must be a pandas DataFrame")
    if list(features.columns) != names:
        raise ValueError("Features must have the frozen names and order")
    transformed = features
    scaler = bundle["scaler"]
    if scaler is not None:
        transformed = scaler.transform(features)
    probability = np.asarray(bundle["model"].predict_proba(transformed))[:, 1]
    threshold = float(bundle["threshold"])
    return pd.DataFrame(
        {
            "illicit_probability": probability,
            "predicted_label": (probability >= threshold).astype(int),
        },
        index=features.index,
    )
