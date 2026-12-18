"""报告：结构完整 + 零外部依赖。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from myquant.metrics.report import render
from myquant.metrics.trades import round_trips, trade_stats


@pytest.fixture()
def equity():
    rng = np.random.default_rng(3)
    r = pd.Series(rng.normal(0.0003, 0.01, 250))
    eq = (1 + r).cumprod() * 1_000_000
    dates = pd.Series(pd.bdate_range("2023-01-02", periods=250).strftime("%Y%m%d").astype(int))
    return pd.DataFrame({"date": dates, "equity": eq.values})


def test_report_structure(equity):
    html = render(equity, None, {"snapshot": "snap-x", "config_hash": "abc", "commit": "deadbeef"})
    assert html.startswith("<!doctype html>")
    for marker in ("权益曲线", "回撤曲线", "月度收益", "snap-x", "deadbeef", "<svg"):
        assert marker in html
    assert "http://" not in html and "https://" not in html, "报告必须完全离线"


def test_round_trips_fifo():
    fills = pd.DataFrame([
        {"code": "X", "side": "buy", "date": 20240101, "qty": 100, "price": 4.0, "fee": 0.0, "tag": ""},
        {"code": "X", "side": "buy", "date": 20240102, "qty": 100, "price": 4.2, "fee": 0.0, "tag": ""},
        {"code": "X", "side": "sell", "date": 20240103, "qty": 150, "price": 4.5, "fee": 0.0, "tag": ""},
    ])
    trips = round_trips(fills)
    assert len(trips) == 2
    assert trips.iloc[0]["qty"] == 100 and trips.iloc[0]["entry_px"] == 4.0
    assert trips.iloc[1]["qty"] == 50 and trips.iloc[1]["entry_px"] == 4.2


def test_trade_stats_basic():
    fills = pd.DataFrame([
        {"code": "X", "side": "buy", "date": 20240101, "qty": 100, "price": 4.0, "fee": 0.0, "tag": ""},
        {"code": "X", "side": "sell", "date": 20240102, "qty": 100, "price": 4.4, "fee": 0.0, "tag": ""},
        {"code": "X", "side": "buy", "date": 20240103, "qty": 100, "price": 4.0, "fee": 0.0, "tag": ""},
        {"code": "X", "side": "sell", "date": 20240104, "qty": 100, "price": 3.8, "fee": 0.0, "tag": ""},
    ])
    st = trade_stats(round_trips(fills))
    assert st["n"] == 2
    assert st["win_rate"] == pytest.approx(0.5)
    assert st["profit_factor"] == pytest.approx(40.0 / 20.0)
