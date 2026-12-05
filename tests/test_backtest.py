import pandas as pd
import pytest

from src.evaluation.backtest import run_backtest


def test_backtest_reports_volume_error_and_zero_demand_false_positives():
    dates = pd.date_range("2024-01-01", periods=14, freq="D")
    frame = pd.DataFrame(
        {
            "unique_id": "series_a",
            "ds": dates,
            "y": [1, 2, 3, 4, 5, 6, 7, 0, 1, 1, 1, 1, 1, 1],
        }
    )

    def constant_forecaster(data, cutoff, horizon):
        future_dates = pd.date_range(cutoff + pd.Timedelta(days=1), periods=horizon)
        return pd.DataFrame(
            {"unique_id": "series_a", "ds": future_dates, "y_hat": 0.5}
        )

    summary, _ = run_backtest(
        frame, {"constant": constant_forecaster}, horizon=7, n_folds=1
    )

    assert summary.loc[0, "wape"] == pytest.approx(3.5 / 6 * 100)
    assert summary.loc[0, "zero_demand_false_positive_rate_pct"] == 100
