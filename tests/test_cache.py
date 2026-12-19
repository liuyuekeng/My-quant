"""Session-level daily bar cache: correctness, isolation, and lookback safety."""
from __future__ import annotations

import pandas as pd
import pytest

from myquant.data import DataContext, HistoryLimitError
from myquant.data.store import atomic_write

DATES = [20240102, 20240103, 20240104, 20240105]


def test_bar_cache_reuses_a_code_across_asof_views(data_root):
    ctx = DataContext.open(data_root, max_cached_codes=8)
    assert ctx.cache_info()["cached_codes"] == 0

    first = ctx.asof(20240103, lookback=2).bars("X")
    info = ctx.cache_info()
    assert first["date"].tolist() == [20240102, 20240103]
    assert info["misses"] == 1 and info["hits"] == 0
    assert info["cached_codes"] == 1

    second = ctx.asof(20240104, lookback=2).bars("X")
    info = ctx.cache_info()
    assert second["date"].tolist() == [20240103, 20240104]
    assert info["misses"] == 1 and info["hits"] == 1
    assert info["cached_codes"] == 1


def test_cache_returns_isolated_copies(data_root):
    ctx = DataContext.open(data_root)
    first = ctx.bars("X")
    original = float(first.iloc[0]["close"])
    first.loc[first.index[0], "close"] = 999.0

    again = ctx.bars("X")
    assert float(again.iloc[0]["close"]) == original


def test_cache_can_be_disabled(data_root):
    ctx = DataContext.open(data_root, max_cached_codes=0)
    assert ctx.bars("X")["date"].tolist() == DATES
    info = ctx.cache_info()
    assert info["cached_codes"] == 0 and info["hits"] == 0 and info["misses"] == 0


def test_clear_cache_drops_cached_frames(data_root):
    ctx = DataContext.open(data_root)
    ctx.bars("X")
    assert ctx.cache_info()["cached_codes"] == 1
    ctx.clear_cache()
    assert ctx.cache_info()["cached_codes"] == 0
    assert ctx.bars("X")["date"].tolist() == DATES


def test_cache_does_not_bypass_lookback(data_root):
    ctx = DataContext.open(data_root)
    view = ctx.asof(20240104, lookback=2)
    view.bars("X")                         # populate the full-history cache
    with pytest.raises(HistoryLimitError):
        view.bars(start=20240102)


def test_multi_code_bars_and_lru_eviction(data_root):
    path = data_root / "curated" / "bars_daily" / "year=2024.parquet"
    df = pd.read_parquet(path)
    other = df.copy()
    other["code"] = "Y"
    other["close"] = other["close"] + 1.0
    atomic_write(pd.concat([df, other], ignore_index=True), path)

    ctx = DataContext.open(data_root, max_cached_codes=1)
    both = ctx.bars(["X", "Y"])
    assert set(both["code"]) == {"X", "Y"}
    info = ctx.cache_info()
    assert info["misses"] == 2 and info["cached_codes"] == 1

    ctx.bars("X")                          # evicts Y and re-reads X
    info = ctx.cache_info()
    assert info["misses"] == 3 and info["hits"] == 0 and info["cached_codes"] == 1


def test_searchsorted_boundary_slices(data_root):
    ctx = DataContext.open(data_root)
    assert ctx.bars("X", start=20240103, end=20240103)["date"].tolist() == [20240103]
    assert ctx.bars("X", start=20240105, end=20240104).empty
    assert ctx.bars("X", start=20240102, end=20240106)["date"].tolist() == DATES
    assert ctx.bars("X", start=20240106).empty
