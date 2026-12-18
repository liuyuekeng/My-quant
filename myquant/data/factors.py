"""Shared definitions for the daily rolling factors.

Both the offline builder and the runtime AsOfView use these functions so
``amt60``/``amp60`` have one definition and one set of warm-up requirements.
"""
from __future__ import annotations

import pandas as pd

AMT_WINDOW = 60
AMP_WINDOW = 60
MIN_PERIODS = 20


def rolling_amt60(bars: pd.DataFrame) -> pd.Series:
    """60-day rolling mean of ``amount``, aligned to ``bars.index``."""
    if bars.empty:
        return pd.Series(dtype=float, index=bars.index)
    ordered = bars.sort_values(["code", "date"])
    out = (ordered.groupby("code")["amount"]
           .rolling(AMT_WINDOW, min_periods=MIN_PERIODS).mean()
           .reset_index(level=0, drop=True))
    return out.reindex(bars.index)


def rolling_amp60(bars: pd.DataFrame) -> pd.Series:
    """60-day rolling median of ``(high-low)/close``, aligned to ``bars.index``."""
    if bars.empty:
        return pd.Series(dtype=float, index=bars.index)
    ordered = bars.sort_values(["code", "date"])
    amp = (ordered["high"] - ordered["low"]) / ordered["close"]
    out = (amp.groupby(ordered["code"])
           .rolling(AMP_WINDOW, min_periods=MIN_PERIODS).median()
           .reset_index(level=0, drop=True))
    return out.reindex(bars.index)
