import numpy as np
import pandas as pd
import pytest

from src.evaluation.saved_forecast import (
    align_forecasts_on_common_series,
    evaluate_saved_forecast,
)


def test_alignment_compares_candidates_on_common_series_and_dates():
    dates = pd.date_range("2024-01-01", periods=2, freq="D")
    first = pd.DataFrame(
        {
            "unique_id": ["series_a", "series_b"] * 2,
            "ds": list(dates) * 2,
            "y_hat": [1.0, 2.0, 3.0, 4.0],
        }
    )
    second = pd.DataFrame(
        {
            "unique_id": ["series_b", "series_c"] * 2,
            "ds": list(dates) * 2,
            "y_hat": [5.0, 6.0, 7.0, 8.0],
        }
    )

    aligned = align_forecasts_on_common_series(
        [("first.csv", first), ("second.csv", second)]
    )

    assert [set(frame["unique_id"]) for _, frame in aligned] == [
        {"series_b"},
        {"series_b"},
    ]
    assert all(len(frame) == 2 for _, frame in aligned)


def test_alignment_rejects_candidates_with_different_dates():
    first = pd.DataFrame(
        {"unique_id": ["series_a"], "ds": ["2024-01-01"], "y_hat": [1.0]}
    )
    second = pd.DataFrame(
        {"unique_id": ["series_a"], "ds": ["2024-01-02"], "y_hat": [1.0]}
    )

    with pytest.raises(ValueError, match="Forecast dates do not match"):
        align_forecasts_on_common_series([("first.csv", first), ("second.csv", second)])


def test_saved_forecast_compares_every_series_with_seasonal_naive():
    dates = pd.date_range("2024-01-01", periods=21, freq="D")
    history = pd.DataFrame(
        {
            "unique_id": ["series_a"] * 21 + ["series_b"] * 21,
            "ds": list(dates) * 2,
            "y": list(np.tile(np.arange(1, 8), 3))
            + list(np.tile(np.arange(2, 9), 3)),
        }
    )
    cutoff = dates[-7] - pd.Timedelta(days=1)
    holdout = history[history["ds"] > cutoff]
    forecast = holdout[["unique_id", "ds", "y"]].rename(columns={"y": "y_hat"})

    summary = evaluate_saved_forecast(history, forecast, "sample.csv")

    assert summary["model"].tolist() == ["sample.csv", "seasonal_naive"]
    assert summary["series_count"].eq(2).all()
    assert summary["horizon"].eq(7).all()
    assert summary["mae"].eq(0).all()


def test_saved_forecast_rejects_missing_actuals():
    data = pd.DataFrame(
        {
            "unique_id": ["series_a"] * 7,
            "ds": pd.date_range("2024-01-01", periods=7, freq="D"),
            "y": range(1, 8),
        }
    )
    forecast = pd.DataFrame(
        {
            "unique_id": ["series_a"],
            "ds": [pd.Timestamp("2024-01-08")],
            "y_hat": [1.0],
        }
    )

    with pytest.raises(ValueError, match="Actual sales are missing"):
        evaluate_saved_forecast(data, forecast, "missing.csv")
