"""End-to-end test of GET /recommendations/{ticker}/explanation.

Uses the real saved production model (models/xgboost_ranker.json) and
stubs only the database reads, so no PostgreSQL instance is needed.
"""

import datetime as dt

import numpy as np
import pytest
from fastapi.testclient import TestClient

import src.services.recommendation_service as service
from src.api.main import app
from src.features.columns import FEATURE_COLUMNS


def fake_feature_row(ticker, seed):
    rng = np.random.default_rng(seed)
    row = {name: float(rng.normal(0, 0.05)) for name in FEATURE_COLUMNS}
    row.update({"sma_20": 150.0, "sma_50": 145.0, "sma_200": 130.0, "volume_sma_20": 5e7})
    row.update({"ticker": ticker, "date": dt.date(2026, 11, 30)})
    return row


@pytest.fixture
def client(monkeypatch):
    rows = {"NVDA": fake_feature_row("NVDA", 1), "KO": fake_feature_row("KO", 2)}

    monkeypatch.setattr(
        service,
        "get_latest_recommendation",
        lambda ticker: {
            "recommendation": "BUY",
            "rank": 3,
            "model_version": "xgboost_ranker_v1",
        }
        if ticker.upper() in rows
        else None,
    )
    monkeypatch.setattr(
        service, "get_latest_feature_row", lambda ticker: rows.get(ticker.upper())
    )
    return TestClient(app)


def test_contributions_reconstruct_score(client):
    """SHAP additivity over all 40 features: base + sum == model score."""
    result = service.explain_recommendation("NVDA", top_k=40)
    contributions = [f["contribution"] for f in result["top_features"]]
    assert len(contributions) == 40
    assert result["base_score"] + sum(contributions) == pytest.approx(
        result["ranking_score"], abs=1e-4
    )


def test_explanation_endpoint(client):
    response = client.get("/recommendations/NVDA/explanation", params={"top_k": 5})
    assert response.status_code == 200
    body = response.json()
    assert len(body["top_features"]) == 5
    magnitudes = [abs(f["contribution"]) for f in body["top_features"]]
    assert magnitudes == sorted(magnitudes, reverse=True)


def test_explanations_differ_between_tickers(client):
    """Per-prediction explanations must not be identical for every ticker."""
    nvda = client.get("/recommendations/NVDA/explanation", params={"top_k": 20}).json()
    ko = client.get("/recommendations/KO/explanation", params={"top_k": 20}).json()

    nvda_c = {f["feature_name"]: f["contribution"] for f in nvda["top_features"]}
    ko_c = {f["feature_name"]: f["contribution"] for f in ko["top_features"]}
    assert nvda_c != ko_c


def test_unknown_ticker_returns_404(client):
    assert client.get("/recommendations/XXXX/explanation").status_code == 404
