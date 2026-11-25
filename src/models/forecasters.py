import lightgbm as lgb
import pandas as pd

NON_FEATURES = {"unique_id", "ds", "y"}


def seasonal_naive(df, cutoff, horizon, season=7):
    """Repeat the last `season` observed days over the horizon."""
    hist = df.loc[df["ds"] <= cutoff, ["unique_id", "ds", "y"]].sort_values(["unique_id", "ds"])
    last = hist.groupby("unique_id").tail(season).copy()
    last["j"] = last.groupby("unique_id").cumcount()

    future = pd.DataFrame({"h": range(1, horizon + 1)})
    future["j"] = (future["h"] - 1) % season
    future["ds"] = cutoff + pd.to_timedelta(future["h"], unit="D")

    out = last[["unique_id", "j", "y"]].merge(future, on="j")
    return out.rename(columns={"y": "y_hat"})[["unique_id", "ds", "y_hat"]]


def make_lgbm_forecaster(num_boost_round=300, params=None):
    base = {
        "objective": "poisson", "learning_rate": 0.05, "num_leaves": 63,
        "min_data_in_leaf": 50, "feature_fraction": 0.8, "verbose": -1,
    }
    base.update(params or {})

    def forecaster(df, cutoff, horizon):
        # Features must be built with lags >= horizon (build_features(horizon=28)),
        # otherwise the test rows would see the future.
        feats = [c for c in df.columns if c not in NON_FEATURES and df[c].dtype.name != "object"]
        end = cutoff + pd.Timedelta(days=horizon)
        train = df[(df["ds"] <= cutoff)].dropna(subset=["y"])
        test = df[(df["ds"] > cutoff) & (df["ds"] <= end)]

        model = lgb.train(base, lgb.Dataset(train[feats], train["y"]), num_boost_round)
        out = test[["unique_id", "ds"]].copy()
        out["y_hat"] = model.predict(test[feats])
        return out

    return forecaster