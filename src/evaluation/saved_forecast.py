"""Evaluation helpers for forecasts saved by the training script."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.evaluation.metrics import (
    mae,
    mase,
    rmse,
    smape,
    wape,
    zero_demand_false_positive_rate,
)
from src.models.forecasters import seasonal_naive


def align_forecasts_on_common_series(
    forecasts: Sequence[tuple[str, pd.DataFrame]],
) -> list[tuple[str, pd.DataFrame]]:
    """Restrict candidate forecasts to the same series and dates."""
    if not forecasts:
        raise ValueError("At least one forecast is required.")

    common_ids = set(forecasts[0][1]["unique_id"].dropna().unique())
    dates = set(pd.to_datetime(forecasts[0][1]["ds"], errors="raise").unique())
    for name, forecast in forecasts[1:]:
        common_ids.intersection_update(forecast["unique_id"].dropna().unique())
        candidate_dates = set(pd.to_datetime(forecast["ds"], errors="raise").unique())
        if candidate_dates != dates:
            raise ValueError(
                f"Forecast dates do not match for fair comparison: {name}."
            )
    if not common_ids:
        raise ValueError("Candidate forecasts have no series in common.")

    return [
        (name, forecast.loc[forecast["unique_id"].isin(common_ids)].copy())
        for name, forecast in forecasts
    ]


def evaluate_saved_forecast(
    data: pd.DataFrame, forecast: pd.DataFrame, forecast_name: str
) -> pd.DataFrame:
    """Compare a saved holdout forecast with actuals and a seasonal-naive baseline."""
    required_forecast = {"unique_id", "ds", "y_hat"}
    missing = required_forecast.difference(forecast.columns)
    if missing:
        raise ValueError(f"Forecast is missing required columns: {sorted(missing)}.")
    if forecast.empty:
        raise ValueError("Forecast must contain at least one row.")
    if forecast.duplicated(["unique_id", "ds"]).any():
        raise ValueError("Forecast must have at most one row per series and date.")

    predictions = forecast[["unique_id", "ds", "y_hat"]].copy()
    predictions["ds"] = pd.to_datetime(predictions["ds"], errors="raise")
    predictions["y_hat"] = pd.to_numeric(predictions["y_hat"], errors="raise")
    if predictions[["unique_id", "ds", "y_hat"]].isna().any().any():
        raise ValueError("Forecast series, dates, and predictions must not be null.")
    if not np.isfinite(predictions["y_hat"].to_numpy(dtype=float)).all():
        raise ValueError("Forecast predictions must be finite.")
    if predictions["y_hat"].lt(0).any():
        raise ValueError("Forecast predictions must be non-negative.")

    dates = pd.DatetimeIndex(predictions["ds"].drop_duplicates().sort_values())
    if len(dates) < 1 or not dates.equals(
        pd.date_range(dates[0], periods=len(dates), freq="D")
    ):
        raise ValueError("Forecast dates must be a contiguous daily horizon.")
    per_series_counts = predictions.groupby("unique_id", observed=True).size()
    if not per_series_counts.eq(len(dates)).all():
        raise ValueError("Every forecast series must have a prediction for each date.")

    actual = data[["unique_id", "ds", "y"]].copy()
    actual["ds"] = pd.to_datetime(actual["ds"], errors="raise")
    evaluated = predictions.merge(
        actual, on=["unique_id", "ds"], how="left", validate="one_to_one"
    )
    if evaluated["y"].isna().any():
        missing_count = int(evaluated["y"].isna().sum())
        raise ValueError(
            f"Actual sales are missing for {missing_count} forecast rows."
        )

    cutoff = dates[0] - pd.Timedelta(days=1)
    history = actual.loc[actual["ds"] <= cutoff]
    naive = seasonal_naive(data, cutoff, len(dates))
    evaluated = evaluated.merge(
        naive, on=["unique_id", "ds"], how="left", validate="one_to_one"
    )
    if evaluated["y_hat_y"].isna().any():
        raise ValueError("Seasonal-naive baseline is missing forecast rows.")

    result_rows = []
    for model_name, prediction_column in (
        (forecast_name, "y_hat_x"),
        ("seasonal_naive", "y_hat_y"),
    ):
        scored = evaluated[["unique_id", "ds", "y", prediction_column]].rename(
            columns={prediction_column: "y_hat"}
        )
        result_rows.append(
            {
                "forecast_file": forecast_name,
                "model": model_name,
                "series_count": scored["unique_id"].nunique(),
                "horizon": len(dates),
                "cutoff": cutoff,
                "mae": mae(scored["y"], scored["y_hat"]),
                "rmse": rmse(scored["y"], scored["y_hat"]),
                "smape": smape(scored["y"], scored["y_hat"]),
                "wape": wape(scored["y"], scored["y_hat"]),
                "zero_demand_false_positive_rate_pct": zero_demand_false_positive_rate(
                    scored["y"], scored["y_hat"]
                ),
                "mase": mase(scored, history),
            }
        )
    return pd.DataFrame(result_rows)
