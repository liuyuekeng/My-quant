"""Reproduce the daily-bar cache speedup.

Run from the repository root::

    python -m benchmarks.read_cache

It creates temporary 800-trading-day data roots and reports:

* repeated AsOfView reads with the cache disabled vs enabled (one symbol);
* 100 symbols x 250 days x narrow 5-day windows, mask vs searchsorted slicing.

No repository data is touched.
"""
from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from myquant.data import DataContext
from myquant.data.store import atomic_write


def _write_root(root: Path, n: int = 800) -> None:
    dates = pd.bdate_range("2020-01-02", periods=n)
    ints = dates.strftime("%Y%m%d").astype(int).tolist()
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "curated" / "bars_daily").mkdir(parents=True, exist_ok=True)
    atomic_write(pd.DataFrame({"date": ints}), root / "meta" / "calendar.parquet")
    atomic_write(pd.DataFrame({
        "code": ["X"], "symbol": ["Example ETF"], "price_tick": [0.001],
        "list_day": [20200101], "limit_pct": [0.1],
    }), root / "meta" / "instruments.parquet")
    closes = [10.0 + i * 0.001 for i in range(n)]
    atomic_write(pd.DataFrame({
        "code": ["X"] * n, "date": ints, "ts": dates,
        "open": closes, "high": [c * 1.01 for c in closes],
        "low": [c * 0.99 for c in closes], "close": closes,
        "volume": [1_000_000] * n, "amount": [1e8] * n,
        "adj_close": closes,
    }), root / "curated" / "bars_daily" / "year=2020.parquet")


def _write_many_codes(root: Path, count: int = 100, n: int = 800) -> None:
    dates = pd.bdate_range("2020-01-02", periods=n)
    ints = dates.strftime("%Y%m%d").astype(int).tolist()
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "curated" / "bars_daily").mkdir(parents=True, exist_ok=True)
    atomic_write(pd.DataFrame({"date": ints}), root / "meta" / "calendar.parquet")
    atomic_write(pd.DataFrame({
        "code": [f"S{i:03d}" for i in range(count)],
        "symbol": [f"Example {i}" for i in range(count)],
        "price_tick": [0.001] * count, "list_day": [20200101] * count,
        "limit_pct": [0.1] * count,
    }), root / "meta" / "instruments.parquet")
    frames = []
    for i in range(count):
        closes = [10.0 + i * 0.01 + j * 0.001 for j in range(n)]
        frames.append(pd.DataFrame({
            "code": [f"S{i:03d}"] * n, "date": ints, "ts": dates,
            "open": closes, "high": [c * 1.01 for c in closes],
            "low": [c * 0.99 for c in closes], "close": closes,
            "volume": [1_000_000] * n, "amount": [1e8] * n,
            "adj_close": closes,
        }))
    atomic_write(pd.concat(frames, ignore_index=True),
                 root / "curated" / "bars_daily" / "year=2020.parquet")


def _run(root: Path, *, max_cached_codes: int) -> tuple[float, dict]:
    ctx = DataContext.open(root, max_cached_codes=max_cached_codes)
    dates = ctx.calendar()
    start = time.perf_counter()
    for day in dates[60:]:
        ctx.asof(day, lookback=60).bars("X")
    elapsed = time.perf_counter() - start
    return elapsed, ctx.cache_info()


def _run_narrow(root: Path, *, codes: int = 100, days: int = 250,
                window: int = 5) -> tuple[float, float]:
    ctx = DataContext.open(root, max_cached_codes=codes)
    names = [f"S{i:03d}" for i in range(codes)]
    full = {code: ctx.bars(code) for code in names}
    date_arrays = {code: np.asarray(full[code]["date"], dtype=np.int64)
                   for code in names}
    cal = ctx.calendar()
    windows = [(cal[i - window + 1], cal[i])
               for i in range(len(cal) - days, len(cal))]

    start = time.perf_counter()
    for lo_date, hi_date in windows:
        for code in names:
            df = full[code]
            df.loc[(df["date"] >= lo_date) & (df["date"] <= hi_date)].copy()
    mask_seconds = time.perf_counter() - start

    start = time.perf_counter()
    for lo_date, hi_date in windows:
        for code in names:
            df = full[code]
            dates = date_arrays[code]
            lo = int(np.searchsorted(dates, lo_date, side="left"))
            hi = int(np.searchsorted(dates, hi_date, side="right"))
            df.iloc[lo:hi].copy()
    search_seconds = time.perf_counter() - start
    return mask_seconds, search_seconds


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="myquant-cache-") as tmp:
        root = Path(tmp) / "data"
        _write_root(root)
        uncached, uncached_info = _run(root, max_cached_codes=0)
        cached, cached_info = _run(root, max_cached_codes=256)
        print(f"views: {800 - 60}")
        print(f"uncached: {uncached:.3f}s  {uncached_info}")
        print(f"cached:   {cached:.3f}s  {cached_info}")
        if cached > 0:
            print(f"speedup:  {uncached / cached:.1f}x")

        many = Path(tmp) / "many"
        _write_many_codes(many)
        mask_seconds, search_seconds = _run_narrow(many)
        print("narrow: 100 codes x 250 days x 5-day windows")
        print(f"mask:     {mask_seconds:.3f}s")
        print(f"search:   {search_seconds:.3f}s")
        if search_seconds > 0:
            print(f"speedup:  {mask_seconds / search_seconds:.1f}x")


if __name__ == "__main__":
    main()
