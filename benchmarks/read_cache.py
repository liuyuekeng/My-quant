"""Reproduce the daily-bar cache speedup.

Run from the repository root::

    python -m benchmarks.read_cache

It creates a temporary 800-trading-day, single-symbol data root and compares
repeated AsOfView reads with the cache disabled (the old path) and enabled.
No repository data is touched.
"""
from __future__ import annotations

import tempfile
import time
from pathlib import Path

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


def _run(root: Path, *, max_cached_codes: int) -> tuple[float, dict]:
    ctx = DataContext.open(root, max_cached_codes=max_cached_codes)
    dates = ctx.calendar()
    start = time.perf_counter()
    for day in dates[60:]:
        ctx.asof(day, lookback=60).bars("X")
    elapsed = time.perf_counter() - start
    return elapsed, ctx.cache_info()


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


if __name__ == "__main__":
    main()
