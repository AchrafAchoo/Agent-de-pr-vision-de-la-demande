"""Score saved M5 LightGBM forecasts against actuals and seasonal naive."""

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.saved_forecast import (
    align_forecasts_on_common_series,
    evaluate_saved_forecast,
)
from src.loaders.m5 import load_m5


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate saved LightGBM holdout forecasts against M5 actuals."
    )
    parser.add_argument(
        "--forecast-pattern",
        default="m5_lightgbm_forecast*.csv",
        help="Glob pattern relative to data/ (default: all saved LightGBM forecasts).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "saved_forecast_comparison.csv",
        help="Path for the comparison summary CSV.",
    )
    parser.add_argument(
        "--scope",
        choices=("common", "each"),
        default="common",
        help=(
            "Compare candidates on their shared series (default), or score each "
            "forecast on its own series."
        ),
    )
    args = parser.parse_args()

    forecast_paths = sorted((ROOT / "data").glob(args.forecast_pattern))
    if not forecast_paths:
        parser.error(f"No forecast files match data/{args.forecast_pattern}.")

    forecasts = []
    max_series = 0
    for path in forecast_paths:
        forecast = pd.read_csv(path, usecols=["unique_id", "ds", "y_hat"])
        series_count = forecast["unique_id"].nunique()
        if series_count == 0:
            parser.error(f"Forecast file has no series: {path}.")
        forecasts.append((path, forecast))
        max_series = max(max_series, series_count)

    if args.scope == "common":
        try:
            forecasts = align_forecasts_on_common_series(
                [(path.name, forecast) for path, forecast in forecasts]
            )
        except ValueError as exc:
            parser.error(str(exc))

    data = load_m5(max_series=max_series, use_cache=False)
    results = [
        evaluate_saved_forecast(data, forecast, name)
        for name, forecast in forecasts
    ]
    for result in results:
        result["comparison_scope"] = args.scope
    summary = pd.concat(results, ignore_index=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False)
    display = summary.copy()
    metric_columns = [
        "mae",
        "rmse",
        "smape",
        "wape",
        "zero_demand_false_positive_rate_pct",
        "mase",
    ]
    display[metric_columns] = display[metric_columns].round(3)
    print(display.to_string(index=False))
    print(f"Saved comparison to {args.output}")


if __name__ == "__main__":
    main()
