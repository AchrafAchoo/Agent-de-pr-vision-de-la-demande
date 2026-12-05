import pandas as pd
from .metrics import (
    mae,
    mase,
    rmse,
    smape,
    wape,
    zero_demand_false_positive_rate,
)


def make_cutoffs(df, horizon=28, n_folds=3):
    last = df["ds"].max()
    return [last - pd.Timedelta(days=horizon * k) for k in range(n_folds, 0, -1)]


def run_backtest(df, forecasters: dict, horizon=28, n_folds=3):
    """Rolling-origin backtest. df = full dataframe (with features).
    Returns (summary per model/fold, all predictions)."""
    rows, all_preds = [], []
    for fold, cutoff in enumerate(make_cutoffs(df, horizon, n_folds), start=1):
        end = cutoff + pd.Timedelta(days=horizon)
        actual = df.loc[(df["ds"] > cutoff) & (df["ds"] <= end), ["unique_id", "ds", "y"]]
        history = df.loc[df["ds"] <= cutoff, ["unique_id", "ds", "y"]]

        for name, forecaster in forecasters.items():
            fc = forecaster(df, cutoff, horizon)
            m = actual.merge(fc, on=["unique_id", "ds"], how="left")
            if m["y_hat"].isna().any():
                print(f"[warn] {name} fold {fold}: {m['y_hat'].isna().sum()} missing predictions")
                m = m.dropna(subset=["y_hat"])
            m["y_hat"] = m["y_hat"].clip(lower=0)

            rows.append({
                "model": name, "fold": fold, "cutoff": cutoff,
                "mae": mae(m["y"], m["y_hat"]),
                "rmse": rmse(m["y"], m["y_hat"]),
                "smape": smape(m["y"], m["y_hat"]),
                "wape": wape(m["y"], m["y_hat"]),
                "zero_demand_false_positive_rate_pct": zero_demand_false_positive_rate(
                    m["y"], m["y_hat"]
                ),
                "mase": mase(m, history),
            })
            all_preds.append(m.assign(model=name, fold=fold))

    return pd.DataFrame(rows), pd.concat(all_preds, ignore_index=True)