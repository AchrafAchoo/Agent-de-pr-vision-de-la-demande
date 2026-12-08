"""Generate future forecasts for one series from a saved LightGBM model."""

import argparse
import json
from pathlib import Path
import sys

import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features.timeline import realign_history_to_today
from src.loaders.m5 import load_m5
from src.models.prediction import predict_future_demand


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Forecast 7 or 28 future days for one series."
    )
    parser.add_argument("--unique-id", required=True, help="M5 item/store series ID.")
    parser.add_argument(
        "--horizon",
        type=int,
        choices=(7, 28),
        default=28,
        help="Forecast horizon in days (default: 28).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=ROOT / "data" / "m5_lightgbm_final_model.joblib",
        help="Path to a final LightGBM model.",
    )
    parser.add_argument(
        "--max-series",
        type=int,
        default=500,
        help="Number of series used to load model history (default: 500).",
    )
    parser.add_argument(
        "--forecast-output",
        type=Path,
        default=ROOT / "data" / "m5_future_forecast.csv",
        help="Path for the forecast CSV.",
    )
    parser.add_argument(
        "--explanations-output",
        type=Path,
        default=ROOT / "data" / "m5_future_explanations.json",
        help="Path for the feature explanation JSON.",
    )
    parser.add_argument(
        "--no-realtime",
        action="store_true",
        help="Keep the original M5 dates (2016) instead of starting from today.",
    )
    args = parser.parse_args()
    if args.max_series < 1:
        parser.error("--max-series must be positive.")
    if not args.model.is_file():
        parser.error(f"Model file does not exist: {args.model}.")

    model = joblib.load(args.model)
    history = load_m5(max_series=args.max_series, use_cache=False)
    if not args.no_realtime:
        history = realign_history_to_today(history)
    forecast, explanations = predict_future_demand(
        model, history, args.unique_id, horizon=args.horizon
    )

    args.forecast_output.parent.mkdir(parents=True, exist_ok=True)
    args.explanations_output.parent.mkdir(parents=True, exist_ok=True)
    forecast.to_csv(args.forecast_output, index=False)
    with args.explanations_output.open("w", encoding="utf-8") as output:
        json.dump(explanations, output, ensure_ascii=False, indent=2, allow_nan=False)

    print(forecast.to_string(index=False))
    print(
        "Assumptions: generated calendar fields, last known price carried forward, "
        "unknown events and SNAP treated as absent."
    )
    print(f"Forecast: {args.forecast_output}")
    print(f"Explanations: {args.explanations_output}")


if __name__ == "__main__":
    main()