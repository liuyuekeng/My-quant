"""策略层止损与滑点统计（D16）。"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from myquant.engine.risk import StopLossWrapper
from myquant.metrics.risk import stop_slippage


class FakeFill:
    def __init__(self, code, side, qty, price):
        self.code, self.side, self.qty, self.price = code, side, qty, price


class FakeView:
    def __init__(self, prices, as_of=20240105):
        self._p = prices
        self.as_of = as_of

    def calendar(self):
        return [20240102, 20240103, 20240104, self.as_of]

    def bars(self, code, start=None):
        return pd.DataFrame({"date": [self.as_of], "close": [self._p[code]]})


class AlwaysHold:
    name = "hold"

    def targets(self, view):
        return {"X": 1.0}


def _wrapper_with_position(cost=4.0, qty=1000):
    w = StopLossWrapper(AlwaysHold(), stop_pct=0.05)
    w.on_fill(FakeFill("X", "buy", qty, cost))
    return w


def test_stop_triggers_on_loss():
    w = _wrapper_with_position(cost=4.0)
    out = w.targets(FakeView({"X": 3.70}))          # −7.5%，超过 5% 止损
    assert out == {}
    assert len(w.records) == 1 and w.records[0].reason == "stop"


def test_no_stop_within_threshold():
    w = _wrapper_with_position(cost=4.0)
    out = w.targets(FakeView({"X": 3.90}))          # −2.5%
    assert out == {"X": 1.0}
    assert w.records == []


def test_take_profit():
    w = StopLossWrapper(AlwaysHold(), stop_pct=0.05, take_pct=0.10)
    w.on_fill(FakeFill("X", "buy", 1000, 4.0))
    assert w.targets(FakeView({"X": 4.50})) == {}
    assert w.records[0].reason == "take_profit"


def test_moving_average_cost_updates():
    w = StopLossWrapper(AlwaysHold(), stop_pct=0.05)
    w.on_fill(FakeFill("X", "buy", 1000, 4.0))
    w.on_fill(FakeFill("X", "buy", 1000, 4.4))
    assert w._cost["X"] == pytest.approx(4.2)
    assert w._qty["X"] == 2000


def test_stop_slippage_measures_adverse_fill():
    from myquant.engine.risk import StopRecord

    fills = pd.DataFrame([
        {"code": "X", "date": 20240106, "side": "sell", "price": 3.70, "qty": 1000},
    ])
    recs = [StopRecord("X", 20240105, 3.75, "stop")]
    st = stop_slippage(recs, fills, tick=0.001)
    assert st["n"] == 1
    assert st["mean_bp"] == pytest.approx((3.75 - 3.70) / 3.75 * 1e4)
    assert st["over_1tick_ratio"] == 1.0


def test_stop_slippage_empty():
    assert stop_slippage([], pd.DataFrame())["n"] == 0
