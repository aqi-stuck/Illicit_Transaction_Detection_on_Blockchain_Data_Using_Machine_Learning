"""Pydantic request and response schemas for the inference API."""

import math

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PredictionRequest(BaseModel):
    """Named raw Elliptic feature values; order is resolved from the bundle."""

    model_config = ConfigDict(extra="forbid")

    features: dict[str, float] = Field(
        ...,
        description="Map of the frozen model's feature names to numeric values.",
    )

    @field_validator("features")
    @classmethod
    def validate_features(cls, values: dict[str, float]) -> dict[str, float]:
        if not values:
            raise ValueError("features must not be empty")
        for name, value in values.items():
            if not math.isfinite(value):
                raise ValueError(f"feature {name!r} must be finite")
            if abs(value) > 1e12:
                raise ValueError(f"feature {name!r} exceeds the supported magnitude")
        return values


class PredictionResponse(BaseModel):
    """Frozen model result for one transaction."""

    predicted_label: int = Field(..., ge=0, le=1)
    illicit_probability: float = Field(..., ge=0.0, le=1.0)
    threshold: float = Field(..., ge=0.0, le=1.0)
    model_name: str


class HealthResponse(BaseModel):
    """Service and model readiness."""

    status: str
    model_loaded: bool


class FeedbackRequest(BaseModel):
    """Delayed ground-truth outcome reported after a prediction."""

    model_config = ConfigDict(extra="forbid")

    true_label: int = Field(..., ge=0, le=1)
    predicted_label: int = Field(..., ge=0, le=1)


class FeedbackResponse(BaseModel):
    """Rolling illicit-class performance after recording one outcome."""

    precision: float = Field(..., ge=0.0, le=1.0)
    recall: float = Field(..., ge=0.0, le=1.0)
    window_size: int = Field(..., ge=0)
