from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.loaders.m5 import load_m5
from src.features.build import build_features
from src.evaluation.backtest import run_backtest
from src.models.forecasters import seasonal_naive, make_lgbm_forecaster

HORIZON = 28

df = build_features(load_m5(states=["CA"], max_series=500), horizon=HORIZON)

summary, preds = run_backtest(
    df,
    {"seasonal_naive": seasonal_naive, "lightgbm": make_lgbm_forecaster()},
    horizon=HORIZON,
    n_folds=3,
)

print(summary.drop(columns="cutoff").round(3))
print(
    summary.groupby("model")[
        [
            "mae",
            "rmse",
            "smape",
            "wape",
            "zero_demand_false_positive_rate_pct",
            "mase",
        ]
    ]
    .mean()
    .round(3)
)

summary.to_csv("data/backtest_summary.csv", index=False)
preds.to_parquet("data/backtest_predictions.parquet")