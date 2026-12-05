import numpy as np
import pandas as pd
import pytest

from src.models.lightgbm_model import train_lightgbm
from src.models.prediction import predict_future_demand


def make_history(days=100):
    dates = pd.date_range("2024-01-01", periods=days, freq="D")
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": series,
                    "ds": dates,
                    "y": (np.arange(days) % 7 + offset).astype(float),
                    "sell_price": 1.0,
                    "item_id": series,
                }
            )
            for series, offset in (("series_a", 0), ("series_b", 3))
        ],
        ignore_index=True,
    )


def test_prediction_flow_returns_forecast_and_explanations_for_requested_horizon():
    history = make_history()
    model, _ = train_lightgbm(history)

    forecast, explanations = predict_future_demand(
        model, history, "series_a", horizon=7
    )

    assert len(forecast) == 7
    assert forecast["ds"].min() == pd.Timestamp("2024-04-10")
    assert forecast["ds"].max() == pd.Timestamp("2024-04-16")
    assert forecast["y_hat"].ge(0).all()
    assert len(explanations) == 7
    assert all("not causal" in explanation["summary"] for explanation in explanations)


def test_prediction_flow_rejects_missing_series_and_unsupported_horizon():
    history = make_history()
    model, _ = train_lightgbm(history)

    with pytest.raises(ValueError, match="horizon must be 7 or 28"):
        predict_future_demand(model, history, "series_a", horizon=14)
    with pytest.raises(ValueError, match="Series is not present"):
        predict_future_demand(model, history, "unknown_series")


def test_prediction_flow_requires_recent_contiguous_history():
    history = make_history()
    model, _ = train_lightgbm(history)
    series = history[history["unique_id"] == "series_a"]
    series = series.drop(series.index[-30])

    with pytest.raises(ValueError, match="contiguous days of history"):
        predict_future_demand(model, series, "series_a")
