"""份额折算检测：用合成数据验证判定逻辑，不依赖真实行情。"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from myquant.data.splits import (Policy, build_factor, confirm_with_shares,
                            detect_price_jumps, summarize)

CAL = [20240102, 20240103, 20240104, 20240105, 20240108, 20240109,
       20240110, 20240111, 20240112, 20240115]


def _bars(prices, code="X"):
    return pd.DataFrame({"code": code, "date": CAL[:len(prices)],
                         "close": prices, "volume": [1000] * len(prices)})


def _shares(dates, shares, code="X"):
    return pd.DataFrame({"code": code, "CHANGE_DATE": dates,
                         "FUND_SHARE": shares})


def test_detect_split_jump():
    bars = _bars([10.0, 10.2, 5.1, 5.2, 5.1, 5.3])      # 1:2 拆分
    ev = detect_price_jumps(bars, CAL)
    assert len(ev) == 1
    assert ev.iloc[0]["date"] == 20240104
    assert abs(ev.iloc[0]["price_ratio"] - 0.5) < 1e-9


def test_limit_move_not_detected():
    """20% 涨跌停属正常，不应被当成折算候选。"""
    bars = _bars([10.0, 12.0, 12.2, 12.1, 12.3, 12.2])
    assert len(detect_price_jumps(bars, CAL)) == 0


def test_suspension_gap_ignored():
    """长期停牌复牌的大幅跳变不算折算候选（缺口 > MAX_GAP_DAYS）。"""
    bars = _bars([10.0, 10.1, 5.2])
    bars.loc[2, "date"] = 20240115          # 距上一行 7 个交易日
    assert len(detect_price_jumps(bars, CAL)) == 0


def test_short_gap_still_candidate():
    """折算日停牌 1~2 天是常态，缺口 ≤ MAX_GAP_DAYS 仍应识别。"""
    bars = _bars([10.0, 10.2, 5.1])
    bars.loc[2, "date"] = 20240105          # 隔了 2 个交易日
    ev = detect_price_jumps(bars, CAL)
    assert len(ev) == 1


def test_confirm_by_share_ratio():
    bars = _bars([10.0, 10.2, 5.1, 5.2, 5.1, 5.3])
    ev = detect_price_jumps(bars, CAL)
    fs = _shares([20240103, 20240104, 20240105], [1000, 2000, 2000])
    out = confirm_with_shares(ev, fs)
    assert out.iloc[0]["verdict"] == "confirmed"
    assert abs(out.iloc[0]["share_ratio"] - 2.0) < 1e-9


def test_unresolved_when_shares_flat():
    """价格跳了但份额没动 → 不能确认，也不能擅自调整。"""
    bars = _bars([10.0, 10.2, 5.1, 5.2, 5.1, 5.3])
    ev = detect_price_jumps(bars, CAL)
    fs = _shares([20240103, 20240104], [1000, 1005])
    out = confirm_with_shares(ev, fs)
    assert out.iloc[0]["verdict"] == "unresolved"


def test_factor_multiplier_is_inverse_of_price_ratio():
    """confirmed 事件的乘数应等于份额比 = 1/价格比。"""
    bars = _bars([10.0, 10.2, 5.1, 5.2, 5.1, 5.3])
    ev = detect_price_jumps(bars, CAL)
    fs = _shares([20240103, 20240104], [1000, 2000])
    out = confirm_with_shares(ev, fs)
    f = build_factor(out)
    assert abs(f.iloc[0]["split_mult"] - 2.0) < 1e-6


def test_summary_counts():
    bars = _bars([10.0, 10.2, 5.1, 5.2, 5.1, 5.3])
    ev = detect_price_jumps(bars, CAL)
    out = confirm_with_shares(ev, _shares([20240103, 20240104], [1000, 2000]))
    s = summarize(out)
    assert s["candidates"] == 1 and s["confirmed"] == 1 and s["unresolved"] == 0
