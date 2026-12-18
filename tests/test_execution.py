"""Execution-rule regressions: limits, first-entry risk, and fill price."""
from __future__ import annotations

import pytest

from myquant.data import DataContext
from myquant.engine import AStockETFProfile
from myquant.engine.cost import CostModel
from myquant.engine.drivers.daily import DailyDriver
from myquant.engine.rules import Bar, reject_reason

DATES = [20240102, 20240103, 20240104, 20240105]
CODE = "X"


class EnterOnce:
    def targets(self, view):
        return {CODE: 1.0} if view.as_of == 20240102 else None


def _driver(ctx, *, fill_price="open"):
    profile = AStockETFProfile.from_instruments(ctx.instruments(),
                                                trading_days=ctx.calendar())
    return DailyDriver(ctx, profile, CostModel(spread_ticks=0, slippage_ticks=0),
                       cash=1_000_000.0, participation=1.0, fill_price=fill_price)


def test_first_entry_does_not_ignore_limit_up(data_root, write_data):
    # Day 2 is a one-word limit-up (prev close 10, limit 11).
    write_data(data_root, closes=[10.0, 11.0, 11.0, 11.0],
               opens=[10.0, 11.0, 11.0, 11.0],
               highs=[10.0, 11.0, 11.0, 11.0],
               lows=[10.0, 11.0, 11.0, 11.0])
    ctx = DataContext.open(data_root)
    res = _driver(ctx).run(EnterOnce(), DATES[0], DATES[1])
    assert len(res.fills) == 0
    assert res.rejected["reason"].str.contains("涨停封板").any()


def test_fill_price_close_is_used_by_daily_driver(data_root, write_data):
    write_data(data_root, closes=[10.0, 11.0, 11.0, 11.0],
               opens=[10.0, 10.0, 11.0, 11.0],
               highs=[10.0, 11.5, 11.0, 11.0],
               lows=[10.0, 9.9, 11.0, 11.0])
    ctx = DataContext.open(data_root)
    opened = _driver(ctx, fill_price="open").run(EnterOnce(), DATES[0], DATES[1])
    closed = _driver(ctx, fill_price="close").run(EnterOnce(), DATES[0], DATES[1])
    assert opened.fills.iloc[0]["price"] == pytest.approx(10.0)
    assert closed.fills.iloc[0]["price"] == pytest.approx(11.0)


def test_invalid_fill_price_is_rejected(data_root):
    ctx = DataContext.open(data_root)
    with pytest.raises(ValueError):
        _driver(ctx, fill_price="mid")


def test_tradable_flag_rejects_orders():
    bar = Bar(CODE, 20240102, 4.0, 4.1, 3.9, 4.0, 1e6, 1e7, tradable=False)
    assert reject_reason(bar, "buy", AStockETFProfile(), 4.0) == "不可交易（tradable=False）"


def test_universe_excludes_untradable_bars(data_root, write_data):
    write_data(data_root, tradable=[True, False, True, True])
    ctx = DataContext.open(data_root)
    assert ctx.universe(DATES[0]) == [CODE]
    assert ctx.universe(DATES[1]) == []
