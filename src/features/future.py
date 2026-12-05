"""Build future covariate rows using the forecast-time assumptions."""

import pandas as pd


def apply_future_assumptions(
    history: pd.DataFrame, future: pd.DataFrame
) -> pd.DataFrame:
    """Apply forecast-time covariate assumptions to future rows."""
    if history.empty:
        raise ValueError("History is required to build future rows.")

    future = future.copy()
    future["y"] = float("nan")

    if "sell_price" in future.columns:
        price_history = history[["unique_id", "sell_price"]].copy()
        price_history["sell_price"] = pd.to_numeric(
            price_history["sell_price"], errors="raise"
        )
        price_history = price_history.dropna(subset=["sell_price"])
        if price_history.empty:
            raise ValueError("No historical sell prices are available for future rows.")
        latest_prices = (
            price_history
            .groupby("unique_id", observed=True, sort=False)
            .tail(1)
            .set_index("unique_id")["sell_price"]
        )
        average_prices = price_history.groupby(
            "unique_id", observed=True, sort=False
        )["sell_price"].mean()
        future["sell_price"] = future["unique_id"].map(latest_prices)
        if future["sell_price"].isna().any():
            raise ValueError("No historical sell price is available for a future series.")
        if "promo" in future.columns:
            future_average = future["unique_id"].map(average_prices)
            future["promo"] = (future["sell_price"] / future_average < 0.95).astype(int)

    for column in ("event_name_1", "event_type_1", "event_name_2", "event_type_2"):
        if column in future.columns:
            if isinstance(future[column].dtype, pd.CategoricalDtype):
                if "nan" not in future[column].cat.categories:
                    future[column] = future[column].cat.add_categories("nan")
            future[column] = "nan"
    for column in ("snap_CA", "snap_TX", "snap_WI"):
        if column in future.columns:
            future[column] = 0

    return future


def make_future_rows(history: pd.DataFrame, dates) -> pd.DataFrame:
    """Build future rows with carried prices and absent unknown events/SNAP."""
    if history.empty:
        raise ValueError("History is required to build future rows.")
    future_dates = pd.DatetimeIndex(pd.to_datetime(dates, errors="raise"))
    if (
        future_dates.empty
        or future_dates.has_duplicates
        or not future_dates.is_monotonic_increasing
    ):
        raise ValueError("Future dates must be a non-empty increasing sequence.")

    latest = history.iloc[-1]
    future = pd.DataFrame([latest.to_dict()] * len(future_dates))
    future["unique_id"] = latest["unique_id"]
    future["ds"] = future_dates
    return apply_future_assumptions(history, future)
