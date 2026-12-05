def running_mean_by_series(values, unique_ids):
    grouped = values.groupby(unique_ids, observed=True, sort=False)
    cumulative_sum = grouped.cumsum()
    cumulative_count = (
        values.notna()
        .astype("int64")
        .groupby(unique_ids, observed=True, sort=False)
        .cumsum()
    )
    return cumulative_sum / cumulative_count


def add_price_features(df):
    g = df.groupby("unique_id")["sell_price"]
    mean_price = running_mean_by_series(df["sell_price"], df["unique_id"])
    df["price_ratio"] = df["sell_price"] / mean_price
    df["price_change_7d"] = df["sell_price"] / g.shift(7) - 1
    return df