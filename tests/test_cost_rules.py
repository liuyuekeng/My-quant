import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from myquant.engine import AStockETFProfile
from myquant.engine.cost import CostModel, align, round_trip_cost_bp
from myquant.engine.rules import Bar, max_qty_by_liquidity, reject_reason

P = AStockETFProfile()
CODE = "510300.SH"


def test_align_rounds_against_you():
    assert align(4.0001, 0.001, "buy") == pytest.approx(4.001)
    assert align(4.0009, 0.001, "sell") == pytest.approx(4.000)


def test_exec_price_buys_higher_sells_lower():
    cm = CostModel()
    ref = 4.000
    assert cm.exec_price(CODE, "buy", ref, P) > ref
    assert cm.exec_price(CODE, "sell", ref, P) < ref


def test_exec_price_on_tick_grid():
    cm = CostModel()
    px = cm.exec_price(CODE, "buy", 4.1234, P)
    assert abs(px / 0.001 - round(px / 0.001)) < 1e-9


def test_round_trip_cost_formula():
    # 4 元 ETF：tick_bp = 2.5 → 往返 = 1 + 5 = 6bp
    assert round_trip_cost_bp(2.5) == pytest.approx(6.0)


def _bar(lo, hi, vol=1e6, amt=1e7, close=4.0):
    return Bar(CODE, 20240102, 4.0, hi, lo, close, vol, amt)


def test_limit_up_blocks_buy():
    assert reject_reason(_bar(4.40, 4.40), "buy", P, 4.0) == "涨停封板（4.400）"


def test_limit_down_blocks_sell():
    assert reject_reason(_bar(3.60, 3.60), "sell", P, 4.0) == "跌停封板（3.600）"


def test_suspended_blocks():
    assert reject_reason(_bar(4.0, 4.1, vol=0), "buy", P, 4.0) == "停牌或无成交"


def test_normal_bar_tradable():
    assert reject_reason(_bar(3.95, 4.05), "buy", P, 4.0) is None


def test_liquidity_cap():
    assert max_qty_by_liquidity(_bar(3.95, 4.05, amt=1e7), 4.0, 0.1) == 250_000
