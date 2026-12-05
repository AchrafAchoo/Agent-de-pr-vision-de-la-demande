import numpy as np
import pandas as pd
import pytest

from src.features.build import build_features
from src.explain.lightgbm import explain_lightgbm
from src.models.lightgbm_model import NON_FEATURES, train_lightgbm


def make_sample(days=70):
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


def test_poisson_explanations_reconstruct_predictions_and_name_top_factors():
    sample = make_sample()
    model, forecast = train_lightgbm(sample)
    features = build_features(sample)
    forecast_features = features.merge(
        forecast[["unique_id", "ds"]], on=["unique_id", "ds"], how="inner"
    )
    feature_columns = [
        column for column in forecast_features.columns if column not in NON_FEATURES
    ]

    explanations = explain_lightgbm(
        model, forecast_features[feature_columns].head(2), top_n=len(feature_columns)
    )

    assert len(explanations) == 2
    assert all(
        len(result["top_factors"]) == len(feature_columns)
        for result in explanations
    )
    assert all("not causal" in result["summary"] for result in explanations)
    for result in explanations:
        reconstructed = result["baseline_prediction"] * np.prod(
            [
                np.exp(factor["contribution"])
                for factor in result["top_factors"]
            ]
        )
        assert reconstructed == pytest.approx(result["prediction"], rel=1e-6)

    top_factors = explain_lightgbm(
        model, forecast_features[feature_columns].head(1), top_n=2
    )[0]["top_factors"]
    assert len(top_factors) == 2
    assert abs(top_factors[0]["contribution"]) >= abs(top_factors[1]["contribution"])
    with pytest.raises(ValueError, match="Missing model features"):
        explain_lightgbm(model, pd.DataFrame({"not_a_feature": [1]}))


@pytest.mark.parametrize("top_n", [0, -1, 1.5, True])
def test_explanations_reject_invalid_top_n(top_n):
    with pytest.raises(ValueError, match="top_n must be a positive integer"):
        explain_lightgbm(None, pd.DataFrame({"feature": [1]}), top_n=top_n)
