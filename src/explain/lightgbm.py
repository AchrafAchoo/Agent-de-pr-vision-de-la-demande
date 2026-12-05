"""Feature attributions for LightGBM demand forecasts."""

from numbers import Integral

import lightgbm as lgb
import numpy as np
import pandas as pd


def explain_lightgbm(
    model: lgb.LGBMRegressor,
    features: pd.DataFrame,
    top_n: int = 3,
) -> list[dict]:
    """Return native TreeSHAP attributions for each row.

    The Poisson model's contributions are additive in log-demand space. Each
    contribution therefore corresponds to a multiplicative demand effect.
    """
    if isinstance(top_n, bool) or not isinstance(top_n, Integral) or top_n < 1:
        raise ValueError("top_n must be a positive integer.")
    if features.empty:
        raise ValueError("At least one feature row is required.")

    booster = model.booster_
    feature_names = booster.feature_name()
    missing = set(feature_names).difference(features.columns)
    if missing:
        raise ValueError(f"Missing model features: {sorted(missing)}.")

    model_features = features.loc[:, feature_names]
    contributions = np.asarray(model.predict(model_features, pred_contrib=True))
    predictions = np.asarray(model.predict(model_features), dtype=float)
    expected_shape = (len(features), len(feature_names) + 1)
    if contributions.shape != expected_shape:
        raise ValueError(
            f"Expected contribution shape {expected_shape}, got {contributions.shape}."
        )

    is_poisson = booster.params.get("objective") == "poisson"
    explanations = []
    for row_index, (values, prediction) in enumerate(
        zip(contributions, predictions, strict=True)
    ):
        feature_contributions = values[:-1]
        base_value = float(values[-1])
        baseline = float(np.exp(base_value)) if is_poisson else base_value
        top_indices = np.argsort(np.abs(feature_contributions))[::-1][:top_n]
        factors = []
        for index in top_indices:
            contribution = float(feature_contributions[index])
            if is_poisson:
                impact_percent = float(np.expm1(contribution) * 100)
            else:
                impact_percent = None
            value = model_features.iloc[row_index, index]
            if pd.isna(value):
                value = None
            elif isinstance(value, np.generic):
                value = value.item()
            factors.append(
                {
                    "feature": feature_names[index],
                    "value": value,
                    "contribution": contribution,
                    "impact_percent": impact_percent,
                    "direction": (
                        "increases"
                        if contribution > 0
                        else "decreases"
                        if contribution < 0
                        else "unchanged"
                    ),
                }
            )

        if is_poisson:
            factor_text = "; ".join(
                f"{factor['feature']}={factor['value']} "
                f"({factor['impact_percent']:+.1f}%)"
                for factor in factors
            )
        else:
            factor_text = "; ".join(
                f"{factor['feature']}={factor['value']} "
                f"(contribution {factor['contribution']:+.3f})"
                for factor in factors
            )
        if is_poisson:
            summary = (
                f"Expected demand: {prediction:.2f} "
                f"(feature-independent baseline: {baseline:.2f}). "
                f"Top model attributions (not causal): {factor_text}."
            )
        else:
            summary = (
                f"Model output: {prediction:.2f} "
                f"(feature-independent baseline: {baseline:.2f}). "
                f"Top model attributions (not causal): {factor_text}. "
                "Contributions are additive on the model output scale."
            )
        explanations.append(
            {
                "prediction": float(prediction),
                "baseline_prediction": baseline,
                "summary": summary,
                "top_factors": factors,
            }
        )
    return explanations
