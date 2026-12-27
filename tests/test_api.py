"""Tests for the AI Fake Review Detector API and model."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from backend.app.data import DATASET, FAKE_REVIEWS, GENUINE_REVIEWS
from backend.app.main import app
from backend.app.model import holdout_accuracy, predict_review

client = TestClient(app)

FAKE_SAMPLE = "Best product ever!!! Amazing amazing amazing, must buy now, five stars!"
GENUINE_SAMPLE = (
    "Battery lasted about six hours of video calls, less than the advertised eight, "
    "but the screen is bright and clear."
)


def test_dataset_balanced_and_nonempty():
    assert len(DATASET) == 96
    assert len(FAKE_REVIEWS) == 48
    assert len(GENUINE_REVIEWS) == 48


def test_model_flags_obvious_fake():
    result = predict_review(FAKE_SAMPLE)
    assert result["label"] == "fake"
    assert result["fake_probability"] > 0.5


def test_model_flags_genuine_review():
    result = predict_review(GENUINE_SAMPLE)
    assert result["label"] == "genuine"
    assert result["fake_probability"] < 0.5


def test_holdout_accuracy_is_reasonable():
    assert holdout_accuracy() >= 0.80


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_info_reports_dataset():
    info = client.get("/info").json()
    assert info["dataset_size"] == 96
    assert "Logistic Regression" in info["model"]


def test_predict_fake_endpoint():
    res = client.post("/predict", json={"text": FAKE_SAMPLE})
    assert res.status_code == 200
    assert res.json()["label"] == "fake"


def test_predict_genuine_endpoint():
    res = client.post("/predict", json={"text": GENUINE_SAMPLE})
    assert res.status_code == 200
    assert res.json()["label"] == "genuine"


def test_predict_rejects_empty_text():
    res = client.post("/predict", json={"text": "x"})
    assert res.status_code == 422


def test_examples_endpoint():
    data = client.get("/examples").json()
    assert len(data["fake"]) == 3
    assert len(data["genuine"]) == 3


def test_frontend_serves():
    res = client.get("/")
    assert res.status_code == 200
    assert "Fake Review Detector" in res.text


def test_predict_probability_in_range():
    result = predict_review("The shoes fit well but the laces are short.")
    assert 0.0 <= result["fake_probability"] <= 1.0
    assert 0.0 <= result["confidence"] <= 1.0
