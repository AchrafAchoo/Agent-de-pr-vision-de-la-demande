"""LightGBM forecasting for the final holdout days of each series."""

from numbers import Integral

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features.build import build_features

# Single source of truth: also imported by src/models/forecasters.py
LGBM_PARAMS = dict(
    objective="poisson",
    n_estimators=100,
    learning_rate=0.05,
    num_leaves=31,
    random_state=42,
    n_jobs=4,
    verbosity=-1,
)

NON_FEATURES = {"unique_id", "ds", "y"}


def train_lightgbm(
    data: pd.DataFrame, horizon: int = 28
) -> tuple[lgb.LGBMRegressor, pd.DataFrame]:
    """Train on everything up to the cutoff date and forecast the final ``horizon`` days."""
    if isinstance(horizon, bool) or not isinstance(horizon, Integral) or horizon < 1:
        raise ValueError("horizon must be a positive integer.")

    required = {"unique_id", "ds", "y"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}.")
    if data.empty:
        raise ValueError("At least one observation is required.")

    observations = data.copy()
    observations["ds"] = pd.to_datetime(observations["ds"], errors="raise")
    observations["y"] = pd.to_numeric(observations["y"], errors="raise")
    if observations[["unique_id", "ds", "y"]].isna().any().any():
        raise ValueError("Series IDs, dates, and targets must not be null.")
    if not np.isfinite(observations["y"].to_numpy(dtype=float)).all():
        raise ValueError("Target values must be finite.")
    if observations["y"].lt(0).any():
        raise ValueError("Poisson regression requires non-negative targets.")
    if observations.duplicated(["unique_id", "ds"]).any():
        raise ValueError("Each series must have at most one observation per date.")

    observations = observations.sort_values(["unique_id", "ds"])
    features = build_features(observations, horizon=horizon)

    # Date-based split: same calendar window for every series
    cutoff = features["ds"].max() - pd.Timedelta(days=horizon)
    train_mask = features["ds"] <= cutoff
    forecast_rows = features.loc[~train_mask]
    if forecast_rows.empty or not train_mask.any():
        raise ValueError("Not enough history for the requested forecast horizon.")

    feature_columns = [c for c in features.columns if c not in NON_FEATURES]
    if not feature_columns:
        raise ValueError("No model features are available.")

    # Safety net: LightGBM rejects string columns
    obj_cols = features[feature_columns].select_dtypes("object").columns
    if len(obj_cols):
        features[obj_cols] = features[obj_cols].astype("category")
        forecast_rows = features.loc[~train_mask]

    model = lgb.LGBMRegressor(**LGBM_PARAMS)
    model.fit(features.loc[train_mask, feature_columns], features.loc[train_mask, "y"])

    predictions = model.predict(forecast_rows[feature_columns])
    forecast = forecast_rows[["unique_id", "ds"]].copy()
    forecast["y_hat"] = np.maximum(predictions, 0)
    return model, forecast.reset_index(drop=True)