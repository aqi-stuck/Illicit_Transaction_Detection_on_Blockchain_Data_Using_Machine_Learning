"""FastAPI tests: valid requests, validation errors, extremes and metrics."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families
from sklearn.datasets import make_classification

from app import main
from app.predictor import FrozenPredictor
from src.models.boosting import train_xgboost
from src.models.freeze import make_frozen_bundle, save_frozen_bundle
from src.monitoring.performance import RollingPerformanceMonitor


@pytest.fixture
def client(tmp_path, monkeypatch):
    values, labels = make_classification(
        n_samples=100,
        n_features=3,
        n_informative=2,
        n_redundant=0,
        random_state=12,
    )
    features = pd.DataFrame(values, columns=["feat_1", "feat_2", "feat_3"])
    model = train_xgboost(features, labels, n_estimators=8, n_jobs=1)
    bundle = make_frozen_bundle(
        model,
        feature_names=list(features.columns),
        threshold=0.55,
        metadata={"model": "test_xgboost"},
    )
    path = save_frozen_bundle(bundle, tmp_path / "test_model.joblib")
    monkeypatch.setattr(main, "predictor", FrozenPredictor(path))
    monkeypatch.setattr(main, "performance_monitor", RollingPerformanceMonitor(window_size=3))
    with TestClient(main.app) as test_client:
        yield test_client


def valid_payload():
    return {"features": {"feat_1": 0.1, "feat_2": -0.2, "feat_3": 0.3}}


def metric_value(metrics_text: str, metric_name: str) -> float:
    """Return one Prometheus sample value by name."""
    for family in text_string_to_metric_families(metrics_text):
        for sample in family.samples:
            if sample.name == metric_name:
                return float(sample.value)
    raise KeyError(metric_name)


def test_health_reports_model_ready(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_predict_returns_probability_and_label(client):
    response = client.post("/predict", json=valid_payload())
    assert response.status_code == 200
    result = response.json()
    assert result["predicted_label"] in (0, 1)
    assert 0 <= result["illicit_probability"] <= 1
    assert result["threshold"] == 0.55
    assert result["model_name"] == "test_xgboost"


def test_missing_feature_is_rejected(client):
    response = client.post(
        "/predict",
        json={"features": {"feat_1": 0.1, "feat_2": -0.2}},
    )
    assert response.status_code == 422
    assert "missing features" in response.json()["detail"]


def test_unknown_feature_is_rejected(client):
    payload = valid_payload()
    payload["features"]["feat_extra"] = 0.0
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert "unknown features" in response.json()["detail"]


def test_empty_or_non_numeric_features_are_rejected(client):
    assert client.post("/predict", json={"features": {}}).status_code == 422
    payload = valid_payload()
    payload["features"]["feat_1"] = "not-a-number"
    assert client.post("/predict", json=payload).status_code == 422


def test_extreme_feature_value_is_rejected(client):
    payload = valid_payload()
    payload["features"]["feat_1"] = 1e15
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert "magnitude" in str(response.json()["detail"])


def test_non_finite_feature_value_is_rejected():
    from app.schemas import PredictionRequest

    with pytest.raises(ValueError, match="finite"):
        PredictionRequest(features={"feat_1": float("inf")})


def test_extra_top_level_fields_are_rejected(client):
    payload = valid_payload()
    payload["address"] = "0xnot-a-model-feature"
    assert client.post("/predict", json=payload).status_code == 422


def test_metrics_expose_prediction_and_latency(client):
    client.post("/predict", json=valid_payload())
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "illicit_predictions_total" in response.text
    assert "illicit_prediction_latency_seconds" in response.text
    assert "illicit_risk_score" in response.text
    assert "illicit_prediction_errors_total" in response.text
    assert "illicit_drift_psi" in response.text
    assert "illicit_drift_window_size" in response.text
    assert "illicit_rolling_precision" in response.text
    assert "illicit_rolling_recall" in response.text
    assert "illicit_rolling_window_size" in response.text


def test_feedback_updates_rolling_precision_and_recall(client):
    first = client.post("/feedback", json={"true_label": 1, "predicted_label": 1})
    assert first.status_code == 200
    assert first.json() == {
        "precision": 1.0,
        "recall": 1.0,
        "window_size": 1,
    }

    client.post("/feedback", json={"true_label": 0, "predicted_label": 1})
    third = client.post("/feedback", json={"true_label": 1, "predicted_label": 0})
    assert third.status_code == 200
    assert third.json() == {
        "precision": pytest.approx(0.5),
        "recall": pytest.approx(0.5),
        "window_size": 3,
    }

    # The first outcome leaves the 3-row window after this fourth report.
    fourth = client.post("/feedback", json={"true_label": 0, "predicted_label": 0})
    assert fourth.json()["precision"] == 0.0
    assert fourth.json()["recall"] == 0.0
    assert fourth.json()["window_size"] == 3

    metrics_text = client.get("/metrics").text
    assert "illicit_rolling_precision 0.0" in metrics_text
    assert "illicit_rolling_recall 0.0" in metrics_text
    assert "illicit_rolling_window_size 3.0" in metrics_text


def test_feedback_rejects_invalid_labels_and_extra_fields(client):
    assert client.post(
        "/feedback",
        json={"true_label": 2, "predicted_label": 0},
    ).status_code == 422
    assert client.post(
        "/feedback",
        json={"true_label": 1},
    ).status_code == 422
    assert client.post(
        "/feedback",
        json={"true_label": 1, "predicted_label": 0, "notes": "extra"},
    ).status_code == 422


def test_prediction_error_counter_counts_predictor_value_error(client, monkeypatch):
    before = metric_value(
        client.get("/metrics").text, "illicit_prediction_errors_total"
    )

    def reject_features(features):
        raise ValueError("missing features: ['feat_x']")

    monkeypatch.setattr(main.predictor, "predict", reject_features)
    response = client.post("/predict", json=valid_payload())
    assert response.status_code == 422
    assert "missing features" in response.json()["detail"]

    after = metric_value(
        client.get("/metrics").text, "illicit_prediction_errors_total"
    )
    assert after == before + 1


def test_prediction_error_counter_counts_unexpected_model_failure(
    client, monkeypatch
):
    before = metric_value(
        client.get("/metrics").text, "illicit_prediction_errors_total"
    )

    def fail_prediction(features):
        raise RuntimeError("model backend crashed")

    monkeypatch.setattr(main.predictor, "predict", fail_prediction)
    response = client.post("/predict", json=valid_payload())
    assert response.status_code == 503
    assert response.json()["detail"] == "Prediction model unavailable"

    after = metric_value(
        client.get("/metrics").text, "illicit_prediction_errors_total"
    )
    assert after == before + 1


def test_successful_prediction_does_not_increment_error_counter(client):
    before = metric_value(
        client.get("/metrics").text, "illicit_prediction_errors_total"
    )
    response = client.post("/predict", json=valid_payload())
    assert response.status_code == 200
    after = metric_value(
        client.get("/metrics").text, "illicit_prediction_errors_total"
    )
    assert after == before


def test_schema_validation_error_is_not_counted_as_prediction_error(client):
    # Pydantic rejects malformed input before predict() runs, so this is a
    # client error rather than a prediction-pipeline error.
    before = metric_value(
        client.get("/metrics").text, "illicit_prediction_errors_total"
    )
    response = client.post("/predict", json={"features": {}})
    assert response.status_code == 422
    after = metric_value(
        client.get("/metrics").text, "illicit_prediction_errors_total"
    )
    assert after == before
