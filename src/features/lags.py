def add_lag_features(df, horizon=28, lags=(0, 7, 14), windows=(7, 28)):
    g = df.groupby("unique_id")["y"]
    for l in lags:
        df[f"lag_{horizon + l}"] = g.shift(horizon + l)
    shifted = g.shift(horizon)
    for w in windows:
        grouped = shifted.groupby(
            df["unique_id"], observed=True, sort=False
        )
        rolling_mean = grouped.rolling(w, min_periods=1)
        rolling_std = grouped.rolling(w, min_periods=2)
        df[f"roll_mean_{w}"] = rolling_mean.mean().reset_index(level=0, drop=True)
        df[f"roll_std_{w}"] = rolling_std.std().reset_index(level=0, drop=True)
    return df