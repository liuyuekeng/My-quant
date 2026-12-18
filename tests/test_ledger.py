"""账本：T+1 冻结、手数、缩量、公司行为、现金恒等式。"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from myquant.engine import AStockETFProfile, T0PaperProfile
from myquant.engine.ledger import Ledger

D1, D2 = 20240102, 20240103
CODE = "510300.SH"


def mk(profile=None, cash=1_000_000.0):
    return Ledger(cash, profile or AStockETFProfile())


def test_t1_blocks_same_day_sell():
    ld = mk()
    assert ld.buy(CODE, D1, 1000, 4.0) is not None
    assert ld.sell(CODE, D1, 1000, 4.1) is None          # T+1 冻结
    assert ld.rejected[-1]["reason"].startswith("可用不足")
    assert ld.sell(CODE, D2, 1000, 4.1) is not None      # 次日解冻


def test_t0_allows_same_day_round_trip():
    ld = mk(T0PaperProfile())
    ld.buy(CODE, D1, 1000, 4.0)
    assert ld.sell(CODE, D1, 1000, 4.1) is not None


def test_lot_size_rounding():
    ld = mk()
    f = ld.buy(CODE, D1, 1050, 4.0)      # 不是 100 的整数倍
    assert f.qty == 1000


def test_insufficient_cash_scales_down():
    ld = mk(cash=10_000.0)
    f = ld.buy(CODE, D1, 100_000, 4.0)
    assert f is not None and f.qty <= 2500        # 10000/4 ≈ 2500 份
    assert ld.cash >= 0


def test_split_adjusts_qty_and_cost():
    ld = mk()
    ld.buy(CODE, D1, 1000, 4.0)
    cost_before = ld.position(CODE).avg_cost
    ld.apply_action(CODE, D2, "split", ratio=2.0)
    assert ld.qty(CODE) == 2000
    assert ld.position(CODE).avg_cost == pytest.approx(cost_before / 2)


def test_dividend_credits_cash():
    ld = mk()
    ld.buy(CODE, D1, 1000, 4.0)
    cash_before = ld.cash
    ld.apply_action(CODE, D2, "dividend", cash_per_share=0.35)
    assert ld.cash == pytest.approx(cash_before + 350.0)


def test_cash_invariant_holds_after_random_ops():
    ld = mk()
    initial = ld.cash
    ld.buy(CODE, D1, 1000, 4.0)
    ld.buy(CODE, D1, 500, 4.05)
    ld.sell(CODE, D2, 700, 4.2)
    ld.apply_action(CODE, D2, "dividend", cash_per_share=0.1)
    assert ld.check_invariant({}, initial) < 1e-6


def test_realized_pnl_uses_moving_average_cost():
    ld = mk()
    ld.buy(CODE, D1, 1000, 4.0)
    ld.buy(CODE, D1, 1000, 4.2)          # 均价 ≈ 4.1
    avg = ld.position(CODE).avg_cost
    ld.sell(CODE, D2, 1000, 4.5)
    fee = ld.fills[-1].fee
    expect = 1000 * (4.5 - avg) - fee
    assert ld.position(CODE).realized == pytest.approx(expect)
