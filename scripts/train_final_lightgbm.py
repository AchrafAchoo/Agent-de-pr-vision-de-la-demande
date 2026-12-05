"""Fit and save a LightGBM model using all available dates in the loaded series."""

import argparse
from pathlib import Path
import sys

import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.loaders.m5 import load_m5
from src.models.lightgbm_model import fit_lightgbm


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit a final LightGBM model on all loaded M5 history."
    )
    parser.add_argument(
        "--max-series",
        type=int,
        default=500,
        help="Number of M5 series to load (default: 500).",
    )
    parser.add_argument(
        "--model-output",
        type=Path,
        default=ROOT / "data" / "m5_lightgbm_final_model.joblib",
        help="Path for the final model artifact.",
    )
    args = parser.parse_args()
    if args.max_series < 1:
        parser.error("--max-series must be positive.")

    data = load_m5(max_series=args.max_series, use_cache=False)
    model = fit_lightgbm(data)

    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model_output)

    print(
        f"Trained on {len(data):,} observations across "
        f"{data['unique_id'].nunique():,} series, "
        f"from {data['ds'].min():%Y-%m-%d} through {data['ds'].max():%Y-%m-%d}."
    )
    print(f"Final model: {args.model_output}")


if __name__ == "__main__":
    main()
