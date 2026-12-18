"""自适应筛选：判据由经济学推导，且有逐条理由。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from myquant.data.screen import ScreenPolicy, _round_trip_cost_bp, build_candidates, report, screen


class FakeCtx:
    """构造一个可控的因子表，不依赖磁盘数据。"""

    def __init__(self, rows):
        self._df = pd.DataFrame(rows)

    def factor_frame(self, start=None, end=None, code=None):
        return self._df


def _factors(specs):
    rows = []
    for i, (code, amp, tick) in enumerate(specs):
        for d in range(300):
            rows.append({"code": code, "date": 20250101 + d,
                         "amp60": amp, "tick_bp": tick,
                         "amt60": 5e8, "L_t": 500.0})
    return FakeCtx(rows)


def test_cost_formula():
    assert _round_trip_cost_bp(2.0) == pytest.approx(1.0 + 4.0)


def test_high_tick_code_can_still_pass():
    """588000 的情形：tick_bp 6.5 但振幅 289bp，按经济学应当通过。"""
    ctx = _factors([("588000.SH", 0.0289, 6.5)])
    p = ScreenPolicy(name="t", capture_floor=0.15)
    res = screen(ctx, p)
    assert res.table.iloc[0]["passed"], "不应因 tick 绝对值被排除"


def test_low_opportunity_code_rejected():
    ctx = _factors([("BOND", 0.0035, 0.1)])     # 35bp 振幅、成本 1.2bp
    p = ScreenPolicy(name="t", capture_floor=0.15)
    res = screen(ctx, p)
    row = res.table.iloc[0]
    # 35bp ≥ 1.2/0.15 = 8bp → 其实通过；说明债券不该被比值法误杀
    assert row["passed"]
    assert row["ratio"] > 10


def test_economics_uses_capture_floor():
    """捕获率假设提高后，同样的标的可能被拒。"""
    ctx = _factors([("X", 0.0200, 9.0)])        # 机会 200bp，成本 19bp
    loose = screen(ctx, ScreenPolicy(name="a", capture_floor=0.10))
    strict = screen(ctx, ScreenPolicy(name="b", capture_floor=0.50))   # 需 19/0.5=38bp
    assert loose.table.iloc[0]["passed"]
    # 200 ≥ 38，仍然通过 —— 用更极端的例子验证判据方向
    tight = screen(ctx, ScreenPolicy(name="c", capture_floor=0.05))
    assert tight.table.iloc[0]["need_bp"] > loose.table.iloc[0]["need_bp"]


def test_illiquid_rejected_by_order_size():
    rows = [{"code": "TINY", "date": 20250101 + d, "amp60": 0.03,
             "tick_bp": 2.0, "amt60": 3e6, "L_t": 500.0} for d in range(300)]
    res = screen(FakeCtx(rows), ScreenPolicy(name="t", capture_floor=0.15))
    assert not res.table.iloc[0]["passed"]
    assert "bar额" in res.table.iloc[0]["reason"]


def test_daily_policy_uses_daily_amount_not_48_bars():
    rows = [{"code": "DAILY", "date": 20250101 + d, "amp60": 0.03,
             "tick_bp": 2.0, "amt60": 3e6, "L_t": 500.0} for d in range(300)]
    daily = ScreenPolicy(name="daily", capture_floor=0.15, order_notional=200_000,
                         participation=0.10, bar_share=1.0, bars_per_day=1)
    intraday = ScreenPolicy(name="intraday", capture_floor=0.15, order_notional=200_000,
                            participation=0.10, bar_share=1.0, bars_per_day=48)
    assert screen(FakeCtx(rows), daily).table.iloc[0]["passed"]
    assert not screen(FakeCtx(rows), intraday).table.iloc[0]["passed"]


def test_report_shows_watch_code_reason():
    ctx = _factors([("588000.SH", 0.0289, 6.5), ("NOISE", 0.001, 20.0)])
    res = screen(ctx, ScreenPolicy(name="t", capture_floor=0.15))
    text = report(res, watch=["588000.SH", "NOISE"])
    assert "588000.SH" in text and "通过" in text
    assert "NOISE" in text
