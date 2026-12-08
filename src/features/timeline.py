from __future__ import annotations

import pandas as pd


def today_timestamp(today=None) -> pd.Timestamp:
    """Return today's date (midnight) or the supplied date normalised."""
    return pd.Timestamp(today if today is not None else pd.Timestamp.now()).normalize()


def realign_history_to_today(history: pd.DataFrame, today=None) -> pd.DataFrame:
    """Shift ``history['ds']`` so the last observation is yesterday.

    The shift is a multiple of 7 days. Rows after the last date that shares
    yesterday's weekday are dropped (at most 6 days).
    """
    if history.empty:
        raise ValueError("History is required to realign the timeline.")

    history = history.copy()
    history["ds"] = pd.to_datetime(history["ds"], errors="raise")
    target_end = today_timestamp(today) - pd.Timedelta(days=1)

    last_date = history["ds"].max()
    if last_date >= target_end:
        # History already reaches the present: nothing to shift.
        return history

    back = (last_date.dayofweek - target_end.dayofweek) % 7
    kept_end = last_date - pd.Timedelta(days=back)
    history = history.loc[history["ds"] <= kept_end].copy()
    if history.empty:
        raise ValueError("History is too short to be realigned to today.")

    shift_days = (target_end - kept_end).days
    assert shift_days % 7 == 0
    history["ds"] = history["ds"] + pd.Timedelta(days=shift_days)
    return history