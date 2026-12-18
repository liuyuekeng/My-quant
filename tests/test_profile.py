"""D17 的核心验收：切换 profile 不需要改任何内核逻辑。"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from myquant.engine import AStockETFProfile, MarketProfile, T0PaperProfile


@pytest.fixture()
def a_share():
    return AStockETFProfile(price_ticks={"510300.SH": 0.001},
                            trading_days=[20240102, 20240103, 20240104])


@pytest.fixture()
def t0():
    return T0PaperProfile()


def test_both_satisfy_protocol(a_share, t0):
    assert isinstance(a_share, MarketProfile)
    assert isinstance(t0, MarketProfile)


def test_settlement_lag_is_the_only_t1_switch(a_share, t0):
    assert a_share.settlement_lag("510300.SH") == 1
    assert t0.settlement_lag("BTCUSDT") == 0


def test_lot_and_tick(a_share, t0):
    assert a_share.lot_size("510300.SH") == 100
    assert a_share.price_tick("510300.SH") == pytest.approx(0.001)
    assert t0.lot_size("BTCUSDT") == 1
    assert t0.price_tick("BTCUSDT") == pytest.approx(0.01)


def test_price_limits_follow_exchange_rounding(a_share, t0):
    # 交易所按四舍五入取至最小变动单位，而不是向上/向下取整。
    lo, hi = a_share.price_limits("510300.SH", 4.106)
    assert hi == pytest.approx(4.517)          # 4.5166 → 4.517
    assert lo == pytest.approx(3.695)          # 3.6954 → 3.695
    lo2, hi2 = a_share.price_limits("510300.SH", 4.125)
    assert hi2 == pytest.approx(4.538)         # 4.5375 → 4.538（半 tick 向上）
    assert lo2 == pytest.approx(3.713)
    assert t0.price_limits("BTCUSDT", 100.0) == (None, None)


def test_sessions(a_share, t0):
    assert a_share.sessions(20240102) == [(930, 1130), (1300, 1500)]
    assert t0.sessions(20240102) == [(0, 2359)]


def test_fees(a_share, t0):
    f = a_share.fees("510300.SH", "buy", 1_000_000)
    assert f.commission == pytest.approx(50.0)      # 万0.5
    assert f.tax == 0.0                              # ETF 免印花税
    assert t0.fees("BTCUSDT", "buy", 1_000_000).total == 0.0


def test_available_qty_kernel_formula_is_profile_agnostic():
    """账本可用量公式：换 profile 不改一行代码，行为按预期变化。"""
    def available(lots, today, profile, code):
        lag = profile.settlement_lag(code)
        return sum(q for d, q in lots if d + lag <= today)

    lots = [(20240102, 1000)]        # 今天买入 1000
    today = 20240102
    assert available(lots, today, AStockETFProfile(), "X") == 0        # T+1：冻结
    assert available(lots, today, T0PaperProfile(), "X") == 1000       # T+0：可用
    # 次日解冻
    assert available(lots, 20240103, AStockETFProfile(), "X") == 1000


def test_limit_pct_from_instruments():
    """科创/创业板相关 ETF 是 20% 限幅，不能一律按 10%。"""
    from myquant.engine.profile import AStockETFProfile

    p = AStockETFProfile(limit_pct={"588000.SH": 0.20, "510300.SH": 0.10})
    lo, hi = p.price_limits("588000.SH", 1.000)
    assert hi == pytest.approx(1.200)
    lo2, hi2 = p.price_limits("510300.SH", 1.000)
    assert hi2 == pytest.approx(1.100)


def test_profile_from_instruments_frame():
    from myquant.engine.profile import AStockETFProfile

    df = pd.DataFrame({"code": ["588000.SH", "510300.SH"],
                       "price_tick": [0.001, 0.001],
                       "limit_pct": [0.20, 0.10]})
    p = AStockETFProfile.from_instruments(df)
    assert p.price_limits("588000.SH", 1.0)[1] == pytest.approx(1.2)
    assert p.price_limits("510300.SH", 1.0)[1] == pytest.approx(1.1)


def test_settlement_lag_can_be_configured_per_instrument():
    from myquant.engine.profile import AStockETFProfile

    p = AStockETFProfile(settlement_lags={"511010.SH": 0, "510300.SH": 1})
    assert p.settlement_lag("511010.SH") == 0
    assert p.settlement_lag("510300.SH") == 1
    assert p.settlement_lag("unknown") == 1

    df = pd.DataFrame({"code": ["511010.SH", "510300.SH"],
                       "price_tick": [0.001, 0.001],
                       "limit_pct": [0.10, 0.10],
                       "settlement_lag": [0, 1]})
    q = AStockETFProfile.from_instruments(df)
    assert q.settlement_lag("511010.SH") == 0
    assert q.settlement_lag("510300.SH") == 1
