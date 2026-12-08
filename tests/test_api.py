import pandas as pd
from fastapi.testclient import TestClient

from api import main as api


client = TestClient(api.app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_series_and_forecast_endpoints(monkeypatch):
    series_response = client.get("/series")
    assert series_response.status_code == 200
    payload = series_response.json()
    assert payload["count"] == 3500
    series = payload["series"]
    assert series

    model = object()
    history = pd.DataFrame(
        {
            "unique_id": [series[0]],
            "ds": [pd.Timestamp("2016-06-19")],
            "y": [2.0],
        }
    )
    forecast = pd.DataFrame(
        {
            "unique_id": [series[0]] * 7,
            "ds": pd.date_range("2016-06-20", periods=7, freq="D"),
            "y_hat": [1.0] * 7,
        }
    )
    monkeypatch.setattr(api, "REALTIME", False)
    monkeypatch.setattr(api, "load_series_history", lambda _: history)
    monkeypatch.setattr(api, "load_final_model", lambda: model)
    monkeypatch.setattr(
        api,
        "predict_future_demand",
        lambda *_args, **_kwargs: (forecast, [{}] * 7),
    )

    response = client.get("/forecast", params={"unique_id": series[0], "horizon": 7})
    assert response.status_code == 200
    payload = response.json()
    assert payload["horizon"] == 7
    assert len(payload["forecast"]) == 7


def test_predict_endpoint_uses_final_model_and_returns_explanations(monkeypatch):
    unique_id = "FOODS_1_001_CA_1"
    model = object()
    history = pd.DataFrame(
        {
            "unique_id": [unique_id],
            "ds": [pd.Timestamp("2016-06-19")],
            "y": [2.0],
        }
    )
    forecast = pd.DataFrame(
        {
            "unique_id": [unique_id] * 7,
            "ds": pd.date_range("2016-06-20", periods=7, freq="D"),
            "y_hat": [1.0] * 7,
        }
    )
    explanations = [
        {
            "summary": "Model attribution, not causal.",
            "top_factors": [
                {
                    "feature": "lag_28",
                    "value": 2.0,
                    "contribution": 0.1,
                    "impact_percent": 10.5,
                    "direction": "increases",
                }
            ],
        }
        for _ in range(7)
    ]

    monkeypatch.setattr(api, "REALTIME", False)
    monkeypatch.setattr(api, "load_series_history", lambda _: history)
    monkeypatch.setattr(api, "load_final_model", lambda: model)

    def fake_predict(loaded_model, loaded_history, selected_id, horizon):
        assert loaded_model is model
        assert loaded_history is history
        assert selected_id == unique_id
        assert horizon == 7
        return forecast, explanations

    monkeypatch.setattr(api, "predict_future_demand", fake_predict)
    response = client.post(
        "/predict",
        json={"unique_id": unique_id, "horizon": 7},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["unique_id"] == unique_id
    assert len(payload["history"]) == 1
    assert len(payload["forecast"]) == len(payload["explanations"]) == 7
    assert payload["explanations"][0]["top_factors"][0]["feature"] == "lag_28"


def test_predict_endpoint_rejects_series_outside_final_model_catalog():
    response = client.post(
        "/predict",
        json={"unique_id": "UNKNOWN", "horizon": 7},
    )
    assert response.status_code == 404


def test_unknown_series_returns_404():
    response = client.get("/forecast", params={"unique_id": "UNKNOWN", "horizon": 7})
    assert response.status_code == 404


def test_metrics_endpoint():
    response = client.get("/metrics", params={"model": "lightgbm"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["average"]["mae"] >= 0
    assert len(payload["folds"]) == 3


def test_predict_endpoint_realigns_history_to_today(monkeypatch):
    unique_id = "FOODS_1_001_CA_1"
    history = pd.DataFrame(
        {
            "unique_id": unique_id,
            "ds": pd.date_range(end="2016-06-19", periods=80, freq="D"),
            "y": 1.0,
        }
    )
    seen = {}

    def fake_predict(_model, hist, _uid, horizon=28, **_kw):
        seen["last"] = hist["ds"].max()
        start = hist["ds"].max() + pd.Timedelta(days=1)
        fc = pd.DataFrame(
            {
                "unique_id": unique_id,
                "ds": pd.date_range(start, periods=horizon, freq="D"),
                "y_hat": 1.0,
            }
        )
        return fc, [{}] * horizon

    monkeypatch.setattr(api, "REALTIME", True)
    monkeypatch.setattr(api, "load_series_history", lambda _: history)
    monkeypatch.setattr(api, "load_final_model", lambda: object())
    monkeypatch.setattr(api, "predict_future_demand", fake_predict)

    response = client.post("/predict", json={"unique_id": unique_id, "horizon": 7})
    assert response.status_code == 200
    first = pd.Timestamp(response.json()["forecast"][0]["ds"])
    assert first == pd.Timestamp.now().normalize()