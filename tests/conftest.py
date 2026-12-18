"""Shared synthetic data roots for data-path and look-ahead regression tests."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from myquant.data.store import atomic_write  # noqa: E402

DATES = [20240102, 20240103, 20240104, 20240105]


def write_minimal_data(root: Path, *, closes=None, opens=None, highs=None,
                       lows=None, nav_adj=None, accum_dist=None,
                       tradable=None) -> Path:
    """Write a tiny, valid curated/meta tree using atomic file replacement.

    ``atomic_write`` matters for snapshot tests: it creates a new inode, so a
    snapshot's hard links keep the old version instead of being overwritten.
    """
    root = Path(root)
    closes = list(closes) if closes is not None else [10.0, 10.1, 10.2, 10.3]
    if len(closes) != len(DATES):
        raise ValueError(f"closes must have {len(DATES)} values")
    opens = list(opens) if opens is not None else closes
    highs = list(highs) if highs is not None else [c * 1.01 for c in closes]
    lows = list(lows) if lows is not None else [c * 0.99 for c in closes]
    nav_adj = list(nav_adj) if nav_adj is not None else [1.0] * len(DATES)
    accum_dist = list(accum_dist) if accum_dist is not None else [0.0] * len(DATES)
    tradable = list(tradable) if tradable is not None else [True] * len(DATES)

    inst = pd.DataFrame({
        "code": ["X"], "symbol": ["Example ETF"], "security_status": [""],
        "price_tick": [0.001], "list_day": [20200101], "pre_close": [closes[-1]],
        "high_limited": [closes[-1] * 1.1], "low_limited": [closes[-1] * 0.9],
        "limit_pct": [0.1], "amt60": [1e8], "amp60": [0.02],
        "px": [closes[-1]], "data_start": [DATES[0]],
    })
    bars = pd.DataFrame({
        "code": ["X"] * len(DATES), "date": DATES,
        "ts": pd.to_datetime([str(d) for d in DATES]),
        "open": opens, "high": highs, "low": lows, "close": closes,
        "volume": [1_000_000] * len(DATES), "amount": [1e8] * len(DATES),
        "adj_factor": [1.0] * len(DATES), "adj_close": closes,
        "adj_open": opens, "adj_high": highs, "adj_low": lows,
        "total_factor": [1.0] * len(DATES),
        "split_mult": [1.0] * len(DATES), "tradable": tradable,
    })
    nav = pd.DataFrame({
        "code": ["X"] * len(DATES), "date": DATES, "nav_adj": nav_adj,
        "is_ex_div": [False] * len(DATES),
        "accum_dist": accum_dist,
    })
    nav_factor = pd.DataFrame({"code": ["X"], "eff_date": [DATES[0]], "factor": [1.0]})
    factors = pd.DataFrame({
        "code": ["X"] * len(DATES), "date": DATES, "L_t": [100.0] * len(DATES),
        "amt60": [1e8] * len(DATES), "amp60": [0.02] * len(DATES),
        "tick_bp": [10.0] * len(DATES), "close": closes,
    })

    for directory in (root / "meta", root / "curated" / "bars_daily"):
        directory.mkdir(parents=True, exist_ok=True)
    atomic_write(inst, root / "meta" / "instruments.parquet")
    atomic_write(pd.DataFrame({"date": DATES}), root / "meta" / "calendar.parquet")
    atomic_write(nav, root / "meta" / "nav_adj.parquet")
    atomic_write(nav_factor, root / "meta" / "nav_factor.parquet")
    atomic_write(bars, root / "curated" / "bars_daily" / "year=2024.parquet")
    atomic_write(factors, root / "curated" / "factors_daily.parquet")
    return root


@pytest.fixture
def data_root(tmp_path):
    return write_minimal_data(tmp_path / "data")


@pytest.fixture
def write_data():
    return write_minimal_data
