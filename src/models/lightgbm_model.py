"""LightGBM forecasting and final-model fitting."""

from numbers import Integral

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features.build import build_features
from src.features.future import apply_future_assumptions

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


def _validate_horizon(horizon: int) -> None:
    if isinstance(horizon, bool) or not isinstance(horizon, Integral) or horizon < 1:
        raise ValueError("horizon must be a positive integer.")


def _prepare_observations(data: pd.DataFrame) -> pd.DataFrame:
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
    return observations


def _build_model_features(
    observations: pd.DataFrame, horizon: int
) -> tuple[pd.DataFrame, list[str]]:
    features = build_features(observations, horizon=horizon)
    feature_columns = [c for c in features.columns if c not in NON_FEATURES]
    if not feature_columns:
        raise ValueError("No model features are available.")

    obj_cols = features[feature_columns].select_dtypes("object").columns
    if len(obj_cols):
        features[obj_cols] = features[obj_cols].astype("category")
    return features, feature_columns


def _prepare_features(data: pd.DataFrame, horizon: int) -> tuple[pd.DataFrame, list[str]]:
    _validate_horizon(horizon)
    observations = _prepare_observations(data)
    return _build_model_features(observations, horizon)


def fit_lightgbm(data: pd.DataFrame, horizon: int = 28) -> lgb.LGBMRegressor:
    """Fit the deployment model on all supplied history."""
    features, feature_columns = _prepare_features(data, horizon)
    model = lgb.LGBMRegressor(**LGBM_PARAMS)
    model.fit(features[feature_columns], features["y"])
    return model


def train_lightgbm(
    data: pd.DataFrame, horizon: int = 28
) -> tuple[lgb.LGBMRegressor, pd.DataFrame]:
    """Fit before the final ``horizon`` days and forecast using known inputs only."""
    _validate_horizon(horizon)
    observations = _prepare_observations(data)
    cutoff = observations["ds"].max() - pd.Timedelta(days=horizon)
    holdout_mask = observations["ds"] > cutoff
    if not (~holdout_mask).any() or not holdout_mask.any():
        raise ValueError("Not enough history for the requested forecast horizon.")

    history_columns = ["unique_id"]
    if "sell_price" in observations.columns:
        history_columns.append("sell_price")
    history = observations.loc[~holdout_mask, history_columns]
    future = apply_future_assumptions(history, observations.loc[holdout_mask])
    future_covariates = (
        "y",
        "sell_price",
        "promo",
        "event_name_1",
        "event_type_1",
        "event_name_2",
        "event_type_2",
        "snap_CA",
        "snap_TX",
        "snap_WI",
    )
    for column in future_covariates:
        if column in future.columns:
            if (
                isinstance(observations[column].dtype, pd.CategoricalDtype)
                and "nan" in future[column].astype(object).unique()
                and "nan" not in observations[column].cat.categories
            ):
                observations[column] = observations[column].cat.add_categories("nan")
            observations.loc[holdout_mask, column] = future[column].to_numpy()

    features, feature_columns = _build_model_features(observations, horizon)
    train_mask = features["ds"].le(cutoff) & features["y"].notna()
    forecast_rows = features.loc[features["ds"] > cutoff]
    if forecast_rows.empty or not train_mask.any():
        raise ValueError("Not enough history for the requested forecast horizon.")

    model = lgb.LGBMRegressor(**LGBM_PARAMS)
    model.fit(features.loc[train_mask, feature_columns], features.loc[train_mask, "y"])

    predictions = model.predict(forecast_rows[feature_columns])
    forecast = forecast_rows[["unique_id", "ds"]].copy()
    forecast["y_hat"] = np.maximum(predictions, 0)
    return model, forecast.reset_index(drop=True)