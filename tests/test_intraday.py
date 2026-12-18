"""日内驱动：BaseHold-T 语义与 T 账本（用合成 5min 数据，可手算）。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from myquant.engine import AStockETFProfile, T0PaperProfile
from myquant.engine.cost import CostModel
from myquant.engine.drivers.intraday import IntradayDriver, StopOrder

CODE = "510300.SH"
DAY = 20240102


def _bars(prices, day=DAY):
    n = len(prices)
    ts = pd.date_range("2024-01-02 09:30", periods=n, freq="5min")
    p = np.asarray(prices, dtype=float)
    return pd.DataFrame({
        "code": CODE, "date": day, "ts": ts,
        "open": p, "high": p, "low": p, "close": p,
        "volume": 1e6, "amount": 1e7,
        "adj_open": p, "adj_high": p, "adj_low": p, "adj_close": p,
        "total_factor": 1.0,
    })


class FakeCtx:
    def __init__(self, df):
        self._df = df

    def bars(self, code=None, freq="day", start=None, end=None):
        return self._df.copy()

    def factor_frame(self, start=None, end=None, code=None):
        return pd.DataFrame({"code": [CODE], "date": [DAY], "L_t": [100.0]})

    def calendar(self):
        return [DAY]


class SellThenBuy:
    """第 1 根 bar 决策卖 100 份，第 10 根买回。"""

    def decide(self, bars, base_qty, dev_now, hhmm):
        i = bars.n
        if i == 1 and dev_now == 0:
            return -100
        if i == 10 and dev_now < 0:
            return 0
        return dev_now


class HoldDev:
    """一直持有偏离，用来验证收盘强平。"""

    def decide(self, bars, base_qty, dev_now, hhmm):
        return -100 if bars.n >= 1 and dev_now == 0 else dev_now


class BuyLate:
    """14:30 之后才想加仓，必须被拒。"""

    def decide(self, bars, base_qty, dev_now, hhmm):
        return 100 if hhmm >= 1440 else dev_now


def _driver(df, **kw):
    prof = AStockETFProfile(commission_bp=0.0, trading_days=[DAY])
    cost = CostModel(spread_ticks=0.0, slippage_ticks=0.0)
    return IntradayDriver(FakeCtx(df), prof, cost, code=CODE, base_qty=10_000, **kw)


def test_sell_then_buy_pnl_matches_hand_calc():
    prices = [4.00 + 0.01 * i for i in range(20)]
    r = _driver(_bars(prices)).run(SellThenBuy(), DAY, DAY)
    sell_px, buy_px = prices[2], prices[11]          # 决策在 i，成交在 i+1 的开盘
    assert r.trades.iloc[0]["side"] == "sell"
    assert r.trades.iloc[0]["price"] == pytest.approx(sell_px)
    assert r.trades.iloc[1]["price"] == pytest.approx(buy_px)
    assert r.daily.iloc[0]["t_pnl"] == pytest.approx((sell_px - buy_px) * 100)


def test_force_close_at_eod():
    prices = [4.00] * 20
    r = _driver(_bars(prices)).run(HoldDev(), DAY, DAY)
    last = r.trades.iloc[-1]
    assert last["tag"] == "force_close", "收盘必须平回"
    assert r.daily.iloc[0]["residual_dev"] == 0


def test_no_new_position_after_1430():
    prices = [4.00 + 0.001 * i for i in range(80)]
    r = _driver(_bars(prices)).run(BuyLate(), DAY, DAY)
    ts = pd.to_datetime(r.trades["ts"]) if len(r.trades) else pd.Series(dtype="datetime64[ns]")
    assert all(t.hour * 100 + t.minute <= 1500 for t in ts)
    assert len(r.trades) == 0, "14:30 后的加仓请求应全部被拒"


def test_capture_ratio_computed():
    prices = [4.00 + 0.01 * i for i in range(20)]
    r = _driver(_bars(prices)).run(SellThenBuy(), DAY, DAY)
    assert np.isfinite(r.capture) or np.isnan(r.capture)


def test_t_ledger_cash_flow_identity():
    """T 仓当日开平 ⇒ 卖出份额 == 买入份额，且 t_pnl == 现金流 − 费用。"""
    prices = [4.00, 4.02, 3.98, 4.01, 3.99, 4.03, 3.97, 4.00] * 3
    df = _bars(prices)
    df.loc[df.index % 2 == 0, "amount"] = 5e7
    prof = AStockETFProfile(commission_bp=0.5, trading_days=[DAY])
    cost = CostModel(spread_ticks=0.5, slippage_ticks=0.5)

    class Flip:
        def decide(self, bars, base_qty, dev_now, hhmm):
            return -100 if bars.n % 4 == 1 else 0

    drv = IntradayDriver(FakeCtx(df), prof, cost, code=CODE, base_qty=10_000)
    r = drv.run(Flip(), DAY, DAY)
    tr = r.trades
    sells, buys = tr[tr.side == "sell"], tr[tr.side == "buy"]
    assert sells.qty.sum() == buys.qty.sum(), "T 仓必须当日开平"
    cash = (sells.qty * sells.price).sum() - (buys.qty * buys.price).sum()
    assert r.daily.t_pnl.sum() == pytest.approx(cash - tr.fee.sum())


def test_session_attribution_uses_per_trip_pnl():
    from myquant.metrics.intraday import by_session, t_round_trips

    trades = pd.DataFrame([
        {"code": CODE, "date": DAY, "ts": pd.Timestamp("2024-01-02 09:35"),
         "side": "sell", "qty": 100, "price": 4.10, "fee": 0.0, "tag": ""},
        {"code": CODE, "date": DAY, "ts": pd.Timestamp("2024-01-02 11:00"),
         "side": "buy", "qty": 100, "price": 4.00, "fee": 0.0, "tag": ""},
        {"code": CODE, "date": DAY, "ts": pd.Timestamp("2024-01-02 14:40"),
         "side": "sell", "qty": 100, "price": 3.90, "fee": 0.0, "tag": ""},
        {"code": CODE, "date": DAY, "ts": pd.Timestamp("2024-01-02 14:55"),
         "side": "buy", "qty": 100, "price": 4.00, "fee": 0.0, "tag": ""},
    ])
    trips = t_round_trips(trades)
    assert len(trips) == 2
    tab = by_session(trades).set_index("session")
    assert tab.loc["mid", "pnl"] == pytest.approx(10.0)          # 4.10-4.00
    assert tab.loc["close_30m", "pnl"] == pytest.approx(-10.0)   # 3.90-4.00


def test_daywindow_exposes_only_current_prefix_and_is_readonly():
    from myquant.engine.drivers.intraday import DayWindow

    prices = np.array([4.0, 4.1, 4.2], dtype=float)
    w = DayWindow(
        date=DAY,
        open=prices.copy(), high=prices.copy(), low=prices.copy(),
        close=prices.copy(), volume=np.array([1.0, 1.0, 1.0]),
        amount=np.array([1.0, 1.0, 1.0]),
        hhmm=np.array([930, 935, 940], dtype=int),
        ts=pd.date_range("2024-01-02 09:30", periods=3, freq="5min").to_numpy(),
        n=0,
    )
    assert len(w.close) == 1
    assert w.close[-1] == pytest.approx(4.0)
    w._set_n(2)
    assert len(w.close) == 3
    assert w.close[-1] == pytest.approx(4.2)
    with pytest.raises(ValueError):
        w.close[0] = 99.0
    with pytest.raises(AttributeError):
        w.n = 1


def test_strategy_cannot_read_future_bars_from_window():
    prices = [4.0, 4.1, 4.2, 4.3]

    class Record:
        def __init__(self):
            self.seen = []

        def decide(self, bars, base_qty, dev_now, hhmm):
            self.seen.append((bars.n, float(bars.close[-1])))
            return dev_now

    strat = Record()
    _driver(_bars(prices)).run(strat, DAY, DAY)
    assert strat.seen == [(0, 4.0), (1, 4.1), (2, 4.2)]


def _profile_driver(df, profile, base_qty):
    cost = CostModel(spread_ticks=0.0, slippage_ticks=0.0)
    return IntradayDriver(FakeCtx(df), profile, cost, code=CODE, base_qty=base_qty)


def test_t1_blocks_selling_same_day_purchase_but_t0_allows_it():
    prices = [4.0] * 20

    class BuyThenSell:
        def decide(self, bars, base_qty, dev_now, hhmm):
            if bars.n == 1 and dev_now == 0:
                return 100
            if bars.n == 10:
                return -100
            return dev_now

    t1_profile = AStockETFProfile(commission_bp=0.0, trading_days=[DAY])
    r_t1 = _profile_driver(_bars(prices), t1_profile, base_qty=100).run(
        BuyThenSell(), DAY, DAY)
    r_t0 = _profile_driver(_bars(prices), T0PaperProfile(), base_qty=100).run(
        BuyThenSell(), DAY, DAY)

    assert list(zip(r_t1.trades["side"], r_t1.trades["qty"])) == [
        ("buy", 100), ("sell", 100)]
    assert list(zip(r_t0.trades["side"], r_t0.trades["qty"])) == [
        ("buy", 100), ("sell", 200), ("buy", 100)]


class DailyMin5Ctx(FakeCtx):
    def __init__(self, min5, daily):
        super().__init__(min5)
        self._daily = daily

    def bars(self, code=None, freq="day", start=None, end=None):
        df = self._daily if freq == "day" else self._df
        if start is not None:
            df = df[df["date"] >= int(start)]
        if end is not None:
            df = df[df["date"] <= int(end)]
        return df.copy()

    def prev_trading_day(self, date):
        dates = sorted(self._daily["date"].unique())
        prior = [d for d in dates if d < date]
        return int(prior[-1]) if prior else None


def _daily(prev_close, close, *, tradable=True):
    dates = [20240101, DAY]
    return pd.DataFrame({
        "code": [CODE, CODE], "date": dates,
        "ts": pd.to_datetime([str(d) for d in dates]),
        "open": [prev_close, close], "high": [prev_close, close],
        "low": [prev_close, close], "close": [prev_close, close],
        "volume": [1e6, 1e6], "amount": [1e7, 1e7],
        "tradable": [True, tradable],
    })


def test_intraday_limit_up_blocks_new_entry():
    class BuyAtOne:
        def decide(self, bars, base_qty, dev_now, hhmm):
            if bars.n == 1 and dev_now == 0:
                return 100
            return dev_now

    # Previous close 10, current 5-minute bars are all at the 11 limit-up.
    ctx = DailyMin5Ctx(_bars([11.0] * 20), _daily(10.0, 11.0))
    profile = AStockETFProfile(commission_bp=0.0, trading_days=[DAY])
    res = IntradayDriver(ctx, profile, CostModel(spread_ticks=0, slippage_ticks=0),
                         code=CODE, base_qty=0).run(BuyAtOne(), DAY, DAY)
    assert len(res.trades) == 0


def test_intraday_untradable_day_blocks_orders():
    class BuyAtOne:
        def decide(self, bars, base_qty, dev_now, hhmm):
            if bars.n == 1 and dev_now == 0:
                return 100
            return dev_now

    ctx = DailyMin5Ctx(_bars([4.0] * 20), _daily(4.0, 4.0, tradable=False))
    profile = AStockETFProfile(commission_bp=0.0, trading_days=[DAY])
    res = IntradayDriver(ctx, profile, CostModel(spread_ticks=0, slippage_ticks=0),
                         code=CODE, base_qty=0).run(BuyAtOne(), DAY, DAY)
    assert len(res.trades) == 0


def test_force_close_respects_participation_cap():
    df = _bars([4.0] * 20)
    df.loc[df.index[-1], "amount"] = 100.0     # cap ≈ 2 shares at 10% participation
    r = _driver(df).run(HoldDev(), DAY, DAY)
    assert r.daily.iloc[0]["residual_dev"] == -100
    assert "force_close_failed" in set(r.drift["kind"])


def test_opening_limit_order_requires_touch():
    class OpenLimit:
        def opening_orders(self, win, dev_now, base_qty):
            return [StopOrder("buy", 4.0, 100, kind="limit", tag="entry")]

        def decide(self, bars, base_qty, dev_now, hhmm):
            return dev_now

    r = _driver(_bars([4.1] * 20)).run(OpenLimit(), DAY, DAY)
    assert len(r.trades) == 0
