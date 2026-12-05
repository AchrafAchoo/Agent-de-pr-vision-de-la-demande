import numpy as np
import pandas as pd

from src.features.calendar_feats import add_calendar_features
from src.features.future import make_future_rows
from src.features.lags import add_lag_features
from src.features.price import add_price_features


def test_vectorized_rolling_features_keep_expected_values():
    history = pd.DataFrame(
        {
            "unique_id": ["series_a"] * 6,
            "ds": pd.date_range("2024-01-01", periods=6, freq="D"),
            "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )

    features = add_lag_features(history, horizon=2, lags=(0,), windows=(2,))

    np.testing.assert_allclose(
        features["roll_mean_2"].iloc[2:].to_numpy(), [1.0, 1.5, 2.5, 3.5]
    )
    assert features["roll_std_2"].iloc[:3].isna().all()
    np.testing.assert_allclose(
        features["roll_std_2"].iloc[3:].to_numpy(), [np.sqrt(0.5)] * 3
    )


def test_price_ratio_uses_only_current_and_past_prices():
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    first = pd.DataFrame(
        {"unique_id": "series_a", "ds": dates, "sell_price": [1.0, 1.0, 10.0]}
    )
    second = first.copy()
    second.loc[2, "sell_price"] = 100.0

    first_features = add_price_features(first)
    second_features = add_price_features(second)

    np.testing.assert_array_equal(
        first_features.loc[:1, "price_ratio"],
        second_features.loc[:1, "price_ratio"],
    )


def test_future_rows_use_forecast_time_covariate_assumptions():
    history = pd.DataFrame(
        {
            "unique_id": ["series_a"] * 2,
            "ds": pd.date_range("2024-01-01", periods=2, freq="D"),
            "y": [2.0, 3.0],
            "sell_price": [1.0, 2.0],
            "promo": [0, 0],
            "event_name_1": ["event", "event"],
            "snap_CA": [1, 1],
        }
    )

    future = make_future_rows(
        history, pd.date_range("2024-01-03", periods=2, freq="D")
    )
    features = add_calendar_features(future.copy())

    assert future["sell_price"].eq(2.0).all()
    assert future["event_name_1"].eq("nan").all()
    assert features["has_event"].eq(0).all()
    assert future["snap_CA"].eq(0).all()
    assert future["y"].isna().all()
