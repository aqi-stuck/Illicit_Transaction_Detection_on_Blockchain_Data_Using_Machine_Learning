"""FastAPI application for frozen Elliptic transaction inference."""

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from app.observability import SENTRY_ENABLED
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from app.predictor import FrozenPredictor
from app.schemas import (
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
)
from src.monitoring.drift import FeatureDriftMonitor, load_drift_reference
from src.monitoring.performance import RollingPerformanceMonitor

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(
    os.getenv("FROZEN_MODEL_PATH", str(REPO_ROOT / "models" / "xgboost_smote_frozen.joblib"))
)
DRIFT_REFERENCE_PATH = Path(
    os.getenv("DRIFT_REFERENCE_PATH", str(REPO_ROOT / "configs" / "drift_reference.json"))
)
FEEDBACK_WINDOW_SIZE = int(os.getenv("FEEDBACK_WINDOW_SIZE", "500"))
if FEEDBACK_WINDOW_SIZE < 1:
    raise ValueError("FEEDBACK_WINDOW_SIZE must be at least 1")
predictor = FrozenPredictor(MODEL_PATH)
performance_monitor = RollingPerformanceMonitor(window_size=FEEDBACK_WINDOW_SIZE)

# Drift monitoring is optional: predictions must keep working if the summary
# is missing, for example in a stripped-down test environment.
try:
    drift_monitor: FeatureDriftMonitor | None = FeatureDriftMonitor(
        load_drift_reference(DRIFT_REFERENCE_PATH)
    )
except (FileNotFoundError, KeyError, ValueError):
    drift_monitor = None

PREDICTIONS = Counter(
    "illicit_predictions_total",
    "Completed transaction predictions",
    labelnames=("predicted_label",),
)
PREDICTION_LATENCY = Histogram(
    "illicit_prediction_latency_seconds",
    "Prediction request latency in seconds",
)
RISK_SCORE = Histogram(
    "illicit_risk_score",
    "Distribution of predicted illicit probabilities",
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0),
)
PREDICTION_ERRORS = Counter(
    "illicit_prediction_errors_total",
    "Prediction errors after request validation",
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Fail fast if the required frozen bundle is unavailable or invalid."""
    predictor.load()
    yield


app = FastAPI(
    title="Elliptic Illicit Transaction Detector",
    version="1.0.0",
    description="Inference with the frozen validation-selected XGBoost + SMOTE model.",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness/readiness check; do not expose filesystem paths or model details."""
    try:
        predictor.load()
    except Exception:
        return HealthResponse(status="not_ready", model_loaded=False)
    return HealthResponse(status="ok", model_loaded=True)


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest) -> PredictionResponse:
    """Return frozen-threshold decision and illicit probability."""
    started = time.perf_counter()
    try:
        result = predictor.predict(payload.features)
    except ValueError as exc:
        PREDICTION_ERRORS.inc()
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        PREDICTION_ERRORS.inc()
        raise HTTPException(status_code=503, detail="Prediction model unavailable") from exc
    finally:
        PREDICTION_LATENCY.observe(time.perf_counter() - started)

    PREDICTIONS.labels(predicted_label=str(result["predicted_label"])).inc()
    RISK_SCORE.observe(result["illicit_probability"])

    # Monitoring is best-effort and must never break an otherwise valid prediction.
    if drift_monitor is not None:
        try:
            drift_monitor.observe(payload.features)
        except (KeyError, ValueError):
            pass

    return PredictionResponse(**result)


@app.post("/feedback", response_model=FeedbackResponse)
def feedback(payload: FeedbackRequest) -> FeedbackResponse:
    """Record a delayed true label and return rolling precision/recall.

    Labels are reported after prediction and are only used for monitoring;
    they never change the frozen model or past decisions.
    """
    snapshot = performance_monitor.observe(
        true_label=payload.true_label,
        predicted_label=payload.predicted_label,
    )
    return FeedbackResponse(
        precision=snapshot["precision"],
        recall=snapshot["recall"],
        window_size=int(snapshot["window_size"]),
    )


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    """Expose Prometheus counters, histograms and gauges."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
