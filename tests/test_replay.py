"""Tests for chronological API replay without requiring a running service."""

import json
from pathlib import Path

import pandas as pd
import pytest

from scripts import replay
from src.data.load_data import FEATURE_COLS
from src.features.build_features import ALL_FEATURES


def make_feature_rows():
    rows = [
        [100, 36, *([0.1] * len(ALL_FEATURES))],
        [101, 35, *([0.2] * len(ALL_FEATURES))],
        [102, 49, *([0.3] * len(ALL_FEATURES))],
        [103, 34, *([0.4] * len(ALL_FEATURES))],
        [104, 35, *([0.5] * len(ALL_FEATURES))],
    ]
    return pd.DataFrame(rows, columns=FEATURE_COLS)


def make_classes():
    return pd.DataFrame(
        {
            "txId": [100, 101, 102, 103, 104],
            "class": ["1", "2", "unknown", "1", "1"],
        }
    )


def test_prepare_test_rows_filters_unknown_and_sorts_by_step_then_id():
    rows = replay.prepare_test_rows(make_feature_rows(), make_classes())
    assert rows["time_step"].tolist() == [35, 35, 36]
    assert rows["txId"].tolist() == [101, 104, 100]
    assert rows["label_int"].tolist() == [0, 1, 1]
    assert list(rows[ALL_FEATURES].columns) == ALL_FEATURES


def test_replay_sends_only_features_and_preserves_local_labels(monkeypatch):
    rows = replay.prepare_test_rows(make_feature_rows(), make_classes())
    sent_predictions = []
    sent_feedback = []

    def fake_send(api_url, feature_values, *, timeout):
        sent_predictions.append((api_url, feature_values, timeout))
        return {
            "predicted_label": 1,
            "illicit_probability": 0.8,
            "threshold": 0.55,
            "model_name": "test-model",
        }

    def fake_feedback(feedback_url, true_label, predicted_label, *, timeout):
        sent_feedback.append((feedback_url, true_label, predicted_label, timeout))
        return {"precision": 0.5, "recall": 0.5, "window_size": len(sent_feedback)}

    monkeypatch.setattr(replay, "send_prediction", fake_send)
    monkeypatch.setattr(replay, "send_feedback", fake_feedback)
    progress = []
    results = replay.replay_rows(
        rows,
        api_url="http://test/predict",
        feedback_url="http://test/feedback",
        limit=2,
        timeout=3,
        progress=lambda position, total, step: progress.append((position, total, step)),
    )

    assert len(results) == 2
    assert results["txId"].tolist() == ["101", "104"]
    assert results["true_label"].tolist() == [0, 1]
    assert results["time_step"].tolist() == [35, 35]
    assert set(results["predicted_label"]) == {1}
    assert len(sent_predictions) == 2
    assert sent_predictions[0][0] == "http://test/predict"
    assert set(sent_predictions[0][1]) == set(ALL_FEATURES)
    assert "true_label" not in sent_predictions[0][1]
    assert sent_predictions[0][2] == 3
    assert sent_feedback == [
        ("http://test/feedback", 0, 1, 3),
        ("http://test/feedback", 1, 1, 3),
    ]
    assert progress == [(1, 2, 35), (2, 2, 35)]


def test_replay_without_feedback_url_does_not_send_outcomes(monkeypatch):
    rows = replay.prepare_test_rows(make_feature_rows(), make_classes())

    def fake_send(api_url, feature_values, *, timeout):
        return {
            "predicted_label": 0,
            "illicit_probability": 0.1,
            "threshold": 0.55,
            "model_name": "test-model",
        }

    def fail_feedback(*args, **kwargs):
        raise AssertionError("feedback should not be sent without feedback_url")

    monkeypatch.setattr(replay, "send_prediction", fake_send)
    monkeypatch.setattr(replay, "send_feedback", fail_feedback)
    results = replay.replay_rows(rows, limit=2)
    assert len(results) == 2


def test_feedback_url_for_swaps_predict_path_and_rejects_other_paths():
    assert (
        replay.feedback_url_for("http://127.0.0.1:8000/predict")
        == "http://127.0.0.1:8000/feedback"
    )
    with pytest.raises(ValueError, match="must end with /predict"):
        replay.feedback_url_for("http://127.0.0.1:8000/health")


def test_replay_rejects_bad_delay_timeout_limit_and_order(monkeypatch):
    rows = replay.prepare_test_rows(make_feature_rows(), make_classes())
    with pytest.raises(ValueError, match="non-negative"):
        replay.replay_rows(rows, delay_seconds=-1)
    with pytest.raises(ValueError, match="timeout must be positive"):
        replay.replay_rows(rows, timeout=0)
    with pytest.raises(ValueError, match="limit must be positive"):
        replay.replay_rows(rows, limit=0)
    with pytest.raises(ValueError, match="sorted by time_step"):
        replay.replay_rows(rows.iloc[::-1])


def test_replay_rejects_empty_data():
    with pytest.raises(ValueError, match="no rows"):
        replay.replay_rows(pd.DataFrame(columns=["time_step"]))


def test_progress_reports_first_hundredth_and_final_rows(capsys):
    replay._progress(1, 250, 35)
    replay._progress(100, 250, 36)
    replay._progress(200, 250, 39)
    replay._progress(250, 250, 42)

    assert capsys.readouterr().out.splitlines() == [
        "Replayed 1/250 transactions (step 35)",
        "Replayed 100/250 transactions (step 36)",
        "Replayed 200/250 transactions (step 39)",
        "Replayed 250/250 transactions (step 42)",
    ]


def test_send_prediction_posts_feature_map_and_parses_response(monkeypatch):
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(
                {
                    "predicted_label": 0,
                    "illicit_probability": 0.1,
                    "threshold": 0.55,
                    "model_name": "xgb",
                }
            ).encode()

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data)
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(replay, "urlopen", fake_urlopen)
    result = replay.send_prediction(
        "http://localhost:8000/predict",
        {"feat_1": 1.25},
        timeout=4,
    )
    assert captured == {
        "url": "http://localhost:8000/predict",
        "body": {"features": {"feat_1": 1.25}},
        "timeout": 4,
    }
    assert result["predicted_label"] == 0
