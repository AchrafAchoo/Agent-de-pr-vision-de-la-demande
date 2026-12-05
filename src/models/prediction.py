"""Future demand prediction for a trained LightGBM model."""

from numbers import Integral

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.explain.lightgbm import explain_lightgbm
from src.features.build import build_features
from src.features.future import make_future_rows

TRAINING_HORIZON = 28
SUPPORTED_HORIZONS = (7, 28)
HISTORY_DAYS_REQUIRED = 55


def predict_future_demand(
    model: lgb.LGBMRegressor,
    history: pd.DataFrame,
    unique_id: str,
    horizon: int = 28,
    top_n: int = 3,
) -> tuple[pd.DataFrame, list[dict]]:
    """Forecast one known series using demo assumptions for unavailable M5 inputs.

    Future calendar fields are derived from dates. The latest known price is
    carried forward; unknown events and SNAP flags are treated as absent.
    """
    if isinstance(horizon, bool) or not isinstance(horizon, Integral) or horizon not in SUPPORTED_HORIZONS:
        raise ValueError("horizon must be 7 or 28 days.")

    required = {"unique_id", "ds", "y"}
    missing = required.difference(history.columns)
    if missing:
        raise ValueError(f"History is missing required columns: {sorted(missing)}.")

    series = history.loc[history["unique_id"].eq(unique_id)].copy()
    if series.empty:
        raise ValueError(f"Series is not present in the supplied training data: {unique_id}.")
    series["ds"] = pd.to_datetime(series["ds"], errors="raise")
    series["y"] = pd.to_numeric(series["y"], errors="raise")
    if series[["ds", "y"]].isna().any().any():
        raise ValueError("Historical dates and targets must not be null.")
    if series.duplicated(["unique_id", "ds"]).any():
        raise ValueError("History must have at most one observation per series and date.")

    series = series.sort_values("ds").reset_index(drop=True)
    recent = series["ds"].tail(HISTORY_DAYS_REQUIRED)
    expected_recent = pd.date_range(
        recent.iloc[0] if not recent.empty else pd.Timestamp.min,
        periods=HISTORY_DAYS_REQUIRED,
        freq="D",
    )
    if len(recent) < HISTORY_DAYS_REQUIRED or not recent.reset_index(drop=True).equals(
        pd.Series(expected_recent)
    ):
        raise ValueError(
            f"At least {HISTORY_DAYS_REQUIRED} contiguous days of history are required."
        )

    last_date = series["ds"].iloc[-1]
    future = make_future_rows(
        series,
        pd.date_range(
            last_date + pd.Timedelta(days=1),
            periods=TRAINING_HORIZON,
            freq="D",
        ),
    )

    combined = pd.concat([series, future], ignore_index=True).sort_values("ds")
    features = build_features(combined, horizon=TRAINING_HORIZON)
    feature_names = model.booster_.feature_name()
    missing_features = set(feature_names).difference(features.columns)
    if missing_features:
        raise ValueError(
            f"Prediction features are missing model columns: {sorted(missing_features)}."
        )

    prediction_rows = features.loc[features["ds"] > last_date]
    model_features = prediction_rows.loc[:, feature_names]
    predictions = np.asarray(model.predict(model_features), dtype=float)
    if not np.isfinite(predictions).all():
        raise ValueError("Model produced non-finite forecasts.")

    forecast = prediction_rows[["unique_id", "ds"]].copy().reset_index(drop=True)
    forecast["y_hat"] = np.maximum(predictions, 0)
    forecast = forecast.iloc[:horizon].reset_index(drop=True)
    explanations = explain_lightgbm(
        model, model_features.iloc[:horizon], top_n=top_n
    )
    return forecast, explanations
