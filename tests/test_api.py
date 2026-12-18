"""FastAPI tests: valid requests, validation errors, extremes and metrics."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import make_classification

from app import main
from app.predictor import FrozenPredictor
from src.models.boosting import train_xgboost
from src.models.freeze import make_frozen_bundle, save_frozen_bundle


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
    with TestClient(main.app) as test_client:
        yield test_client


def valid_payload():
    return {"features": {"feat_1": 0.1, "feat_2": -0.2, "feat_3": 0.3}}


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
