"""Load the frozen joblib bundle and return one prediction."""

from pathlib import Path
from typing import Any

import pandas as pd

from src.models.freeze import load_frozen_bundle, predict_frozen


class FrozenPredictor:
    """Small inference wrapper around the frozen model bundle."""

    def __init__(self, bundle_path: str | Path):
        self.bundle_path = Path(bundle_path)
        self.bundle: dict[str, Any] | None = None

    def load(self) -> None:
        """Load once. Joblib artifacts must be trusted; loading can execute code."""
        if self.bundle is None:
            if not self.bundle_path.is_file():
                raise FileNotFoundError(f"Frozen model not found: {self.bundle_path}")
            self.bundle = load_frozen_bundle(self.bundle_path)

    @property
    def is_ready(self) -> bool:
        return self.bundle is not None

    @property
    def feature_names(self) -> list[str]:
        self.load()
        return self.bundle["feature_names"]

    @property
    def threshold(self) -> float:
        self.load()
        return float(self.bundle["threshold"])

    @property
    def model_name(self) -> str:
        self.load()
        metadata = self.bundle.get("metadata", {})
        return str(metadata.get("model", type(self.bundle["model"]).__name__))

    def predict(self, feature_values: dict[str, float]) -> dict[str, Any]:
        """Validate feature keys, preserve frozen order and classify the row."""
        self.load()
        expected = self.bundle["feature_names"]
        received = set(feature_values)
        missing = sorted(set(expected) - received)
        extra = sorted(received - set(expected))
        if missing or extra:
            details = []
            if missing:
                details.append(f"missing features: {missing[:5]}")
            if extra:
                details.append(f"unknown features: {extra[:5]}")
            raise ValueError("; ".join(details))

        row = pd.DataFrame([[feature_values[name] for name in expected]], columns=expected)
        result = predict_frozen(self.bundle, row).iloc[0]
        return {
            "predicted_label": int(result["predicted_label"]),
            "illicit_probability": float(result["illicit_probability"]),
            "threshold": self.threshold,
            "model_name": self.model_name,
        }
