"""组合、交易清单、纸面跟踪。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from myquant.engine import AStockETFProfile
from myquant.engine.cost import CostModel
from myquant.portfolio import (build_order_sheet, correlation_filter,
                          diversification_ratio, equal_weights, erc_weights,
                          inverse_vol_weights, portfolio_returns)
from myquant.portfolio.paper import PaperBook, PaperTrade, tracking_error


@pytest.fixture()
def returns():
    rng = np.random.default_rng(0)
    n = 500
    common = rng.normal(0, 0.01, n)
    return pd.DataFrame({
        "A": common + rng.normal(0, 0.005, n),
        "B": common + rng.normal(0, 0.0015, n),        # 与 A 高度相关（≈0.98）
        "C": rng.normal(0.0002, 0.008, n),             # 独立
    })


def test_equal_weights_sum_one(returns):
    w = equal_weights(returns)
    assert w.sum() == pytest.approx(1.0)


def test_inverse_vol_prefers_low_vol(returns):
    r2 = returns.copy()
    r2["C"] = r2["C"] * 0.2                       # 人为压低 C 的波动
    w = inverse_vol_weights(r2)
    assert w["C"] == max(w.values)


def test_erc_balances_risk(returns):
    w = erc_weights(returns)
    cov = returns.cov().to_numpy()
    rc = w.to_numpy() * (cov @ w.to_numpy())
    rc = rc / rc.sum()
    assert np.allclose(rc, 1.0 / returns.shape[1], atol=0.05)


def test_correlation_filter_drops_redundant(returns):
    kept = correlation_filter(returns, max_corr=0.8,
                              score=pd.Series({"A": 1.0, "B": 0.9, "C": 0.8}))
    assert "A" in kept and "C" in kept
    assert "B" not in kept, "与 A 高相关的 B 应被剔除"


def test_diversification_ratio_above_one(returns):
    w = equal_weights(returns)
    assert diversification_ratio(returns, w) > 1.0


def test_order_sheet_respects_lot_and_cash():
    prof = AStockETFProfile(commission_bp=0.5)
    cost = CostModel(spread_ticks=0.5, slippage_ticks=0.5)
    sheet = build_order_sheet(
        target_weights={"510300.SH": 0.5, "510500.SH": 0.5},
        prices={"510300.SH": 4.0, "510500.SH": 7.0},
        equity=1_000_000, cash=1_000_000,
        current_qty={}, available_qty={},
        profile=prof, cost=cost)
    assert len(sheet) == 2
    for _, r in sheet.to_frame().iterrows():
        assert r["qty"] % 100 == 0, "必须是 100 的整数倍"
    assert sheet.cash_used <= 1_000_000


def test_order_sheet_blocks_frozen_shares():
    prof = AStockETFProfile(commission_bp=0.0)
    cost = CostModel(spread_ticks=0.0, slippage_ticks=0.0)
    sheet = build_order_sheet(
        target_weights={}, prices={"510300.SH": 4.0}, equity=1_000_000, cash=0,
        current_qty={"510300.SH": 1000}, available_qty={"510300.SH": 0},
        profile=prof, cost=cost)
    assert len(sheet) == 0
    assert "T+1" in sheet.blocked[0]["reason"]


def test_order_sheet_sells_before_buys():
    prof = AStockETFProfile(commission_bp=0.0)
    cost = CostModel(spread_ticks=0.0, slippage_ticks=0.0)
    sheet = build_order_sheet(
        target_weights={"510500.SH": 1.0},
        prices={"510300.SH": 4.0, "510500.SH": 7.0},
        equity=1_000_000, cash=1000,
        current_qty={"510300.SH": 200_000}, available_qty={"510300.SH": 200_000},
        profile=prof, cost=cost)
    sides = sheet.to_frame()["side"].tolist()
    assert sides[0] == "sell", "应先卖后买，用卖出资金买入"


def test_paper_book_and_tracking_error():
    b = PaperBook(cash=1_000_000)
    b.apply(PaperTrade(20240102, "X", "buy", 1000, 4.0, 2.0))
    assert b.positions["X"] == 1000
    assert b.cash == pytest.approx(1_000_000 - 4000 - 2.0)

    idx = pd.bdate_range("2024-01-02", periods=30)
    a = pd.Series(np.linspace(1e6, 1.02e6, 30), index=idx)
    r = tracking_error(a, a)
    assert r["te_ann"] == pytest.approx(0.0, abs=1e-9)
    assert r["corr"] == pytest.approx(1.0)
