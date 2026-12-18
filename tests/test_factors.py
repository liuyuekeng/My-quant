"""Shared factor definitions and intraday path-length semantics."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from myquant.data.build import _intraday_path_lengths, build_factors_daily
from myquant.data.context import DataContext
from myquant.data.factors import rolling_amp60, rolling_amt60
from myquant.data.store import atomic_write


def _daily_frame(n: int = 30) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=n).strftime("%Y%m%d").astype(int)
    return pd.DataFrame({
        "code": ["X"] * n, "date": dates,
        "amount": np.arange(1, n + 1, dtype=float) * 1e6,
        "high": np.linspace(10.2, 11.0, n), "low": np.linspace(9.8, 10.6, n),
        "close": np.linspace(10.0, 10.8, n),
    })


def test_rolling_factors_share_warmup_and_runtime_uses_same_definition():
    df = _daily_frame()
    amt = rolling_amt60(df)
    amp = rolling_amp60(df)
    assert math.isnan(amt.iloc[18])
    assert not math.isnan(amt.iloc[19])
    assert not math.isnan(amp.iloc[19])
    assert DataContext._factor_from_bars(df, "amt60")["X"] == amt.iloc[-1]
    assert DataContext._factor_from_bars(df, "amp60")["X"] == amp.iloc[-1]


def test_intraday_path_length_excludes_overnight_gap():
    ts = pd.to_datetime([
        "2024-01-02 09:30", "2024-01-02 09:35", "2024-01-02 09:40",
        "2024-01-03 09:30", "2024-01-03 09:35",
    ])
    bars = pd.DataFrame({
        "code": ["X"] * 5, "date": [20240102] * 3 + [20240103] * 2,
        "ts": ts, "close": [10.0, 10.1, 10.2, 12.0, 12.1],
        "adj_close": [10.0, 10.1, 10.2, 12.0, 12.1],
    })
    out = _intraday_path_lengths(bars).set_index("date")["L_t"]
    expected_day1 = (abs(math.log(10.1 / 10.0)) + abs(math.log(10.2 / 10.1))) * 1e4
    expected_day2 = abs(math.log(12.1 / 12.0)) * 1e4
    assert out.loc[20240102] == pytest.approx(expected_day1)
    assert out.loc[20240103] == pytest.approx(expected_day2)
    # The 10.2 -> 12.0 overnight jump must not be included.
    assert out.loc[20240103] < abs(math.log(12.0 / 10.2)) * 1e4


def test_build_factors_daily_uses_active_root_and_excludes_overnight(data_root, monkeypatch):
    min5_dir = data_root / "curated" / "bars_min5"
    min5_dir.mkdir(parents=True, exist_ok=True)
    ts = pd.to_datetime([
        "2024-01-02 09:30", "2024-01-02 09:35", "2024-01-02 09:40",
        "2024-01-03 09:30", "2024-01-03 09:35",
    ])
    atomic_write(pd.DataFrame({
        "code": ["X"] * 5, "date": [20240102] * 3 + [20240103] * 2,
        "ts": ts, "close": [10.0, 10.1, 10.2, 12.0, 12.1],
        "adj_close": [10.0, 10.1, 10.2, 12.0, 12.1],
    }), min5_dir / "year=2024.parquet")
    monkeypatch.delenv("PA_DATA_ROOT", raising=False)
    monkeypatch.setenv("MYQUANT_DATA_ROOT", str(data_root))
    out = build_factors_daily().set_index("date")["L_t"]
    expected_day1 = (abs(math.log(10.1 / 10.0)) + abs(math.log(10.2 / 10.1))) * 1e4
    expected_day2 = abs(math.log(12.1 / 12.0)) * 1e4
    assert out.loc[20240102] == pytest.approx(expected_day1)
    assert out.loc[20240103] == pytest.approx(expected_day2)
    assert (data_root / "curated" / "factors_daily.parquet").exists()
