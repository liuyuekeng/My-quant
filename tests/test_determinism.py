"""回归：订单确定性（先卖后买 + 排序）、零股卖出、权重校验。

背景：`_build_orders` 曾用 `set` 遍历 universe，订单执行顺序随 PYTHONHASHSEED 变化；
买单先执行会被"现金不足"缩量 → 同参数两次跑出不同结果。
以及拆分产生的非整手残股（如 45 股）卖出时被整手取整为 0 → 永远卖不掉。
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from myquant.engine import AStockETFProfile
from myquant.engine.cost import CostModel
from myquant.engine.drivers.daily import DailyDriver
from myquant.engine.ledger import Ledger
from myquant.engine.order import Order, OrderBook, try_fill
from myquant.engine.rules import Bar


def _ledger():
    prof = AStockETFProfile(price_ticks={"510300.SH": 0.001, "511010.SH": 0.001})
    ld = Ledger(1_000_000.0, prof)
    ld.buy("510300.SH", 20240102, 1000, 4.0)
    ld.buy("511010.SH", 20240102, 2000, 100.0)
    return ld, prof


def _bar(code: str, px: float, amt: float = 1e8) -> Bar:
    return Bar(code=code, date=20240103, open=px, high=px * 1.01, low=px * 0.99,
               close=px, volume=1e6, amount=amt)


def test_sells_before_buys_and_sorted():
    ld, prof = _ledger()
    drv = SimpleNamespace(profile=prof)
    book = OrderBook()
    targets = {"510300.SH": 0.0, "511010.SH": 0.0, "588000.SH": 0.2}
    closes = {"510300.SH": 4.0, "511010.SH": 100.0, "588000.SH": 1.0}
    DailyDriver._build_orders(drv, ld, book, targets, closes, 20240103)
    codes = book.codes()
    sides = [book.pop(c).side for c in codes]
    assert sides.count("sell") == 2 and "buy" in sides
    assert sides.index("buy") == 2                      # 两笔卖单都在买单之前
    assert codes[:2] == ["510300.SH", "511010.SH"]      # 按代码排序 → 确定性


def test_target_weights_validation():
    ld, prof = _ledger()
    drv = SimpleNamespace(profile=prof)
    closes = {"510300.SH": 4.0}
    with pytest.raises(ValueError):
        DailyDriver._build_orders(drv, ld, OrderBook(), {"510300.SH": 1.2}, closes, 20240103)
    with pytest.raises(ValueError):
        DailyDriver._build_orders(drv, ld, OrderBook(), {"510300.SH": -0.1}, closes, 20240103)


def test_odd_lot_sell_fills_but_odd_lot_buy_rejected():
    prof = AStockETFProfile(price_ticks={"159934.SZ": 0.001})
    bar = _bar("159934.SZ", 7.0)
    sell = try_fill(Order("159934.SZ", "sell", 45), bar, prof, CostModel(), 7.0, 0.1)
    assert sell.ok and sell.filled == 45                # 卖出允许零股
    buy = try_fill(Order("159934.SZ", "buy", 45), bar, prof, CostModel(), 7.0, 0.1)
    assert not buy.ok and "不足 1 手" in (buy.reason or "")
