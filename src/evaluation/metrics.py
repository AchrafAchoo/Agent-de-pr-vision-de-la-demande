import numpy as np
import pandas as pd


def mae(y, yhat):
    return float(np.mean(np.abs(y - yhat)))


def rmse(y, yhat):
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def smape(y, yhat):
    denom = np.abs(y) + np.abs(yhat)
    out = np.where(denom == 0, 0.0, 2 * np.abs(y - yhat) / np.where(denom == 0, 1, denom))
    return float(np.mean(out) * 100)


def wape(y, yhat):
    """Return weighted absolute percentage error, or NaN when actual demand is zero."""
    actual = np.asarray(y, dtype=float)
    forecast = np.asarray(yhat, dtype=float)
    denominator = np.abs(actual).sum()
    if denominator == 0:
        return float("nan")
    return float(np.abs(actual - forecast).sum() / denominator * 100)


def zero_demand_false_positive_rate(y, yhat):
    """Return the percent of zero-demand observations with a positive forecast."""
    actual = np.asarray(y, dtype=float)
    forecast = np.asarray(yhat, dtype=float)
    zero_demand = actual == 0
    if not zero_demand.any():
        return float("nan")
    return float(np.mean(forecast[zero_demand] > 0) * 100)


def mase(actual: pd.DataFrame, history: pd.DataFrame, season: int = 7):
    """actual: unique_id, y, y_hat. history: unique_id, ds, y (train only).
    Error is scaled by the in-sample seasonal-naive error of each series."""
    scale = (
        history.sort_values(["unique_id", "ds"])
        .groupby("unique_id")["y"]
        .apply(lambda s: s.diff(season).abs().mean())
    )
    err = (actual["y"] - actual["y_hat"]).abs().groupby(actual["unique_id"]).mean()
    ratio = (err / scale).replace([np.inf, -np.inf], np.nan)
    return float(ratio.mean())