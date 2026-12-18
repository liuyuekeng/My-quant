"""交易规则：可交易性判定。规则来自 profile，不硬编码市场。"""
from __future__ import annotations

from dataclasses import dataclass

from .profile import MarketProfile


@dataclass(frozen=True)
class Bar:
    """撮合所需的最小 bar 视图。"""

    code: str
    date: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    amount: float
    tradable: bool = True


def reject_reason(bar: Bar, side: str, profile: MarketProfile,
                  prev_close: float | None) -> str | None:
    """返回拒单原因；可成交返回 None。

    顺序有意义：先判停牌，再判涨跌停 —— 停牌日的价格没有意义。
    """
    if not bar.tradable:
        return "不可交易（tradable=False）"
    if bar.volume <= 0:
        return "停牌或无成交"

    if prev_close is None or prev_close <= 0:
        return None

    lo, hi = profile.price_limits(bar.code, prev_close)
    if lo is None or hi is None:
        return None

    # 封板判定：全天最高价触及涨停且最低价也等于涨停 = 封死
    if side == "buy" and bar.low >= hi:
        return f"涨停封板（{hi:.3f}）"
    if side == "sell" and bar.high <= lo:
        return f"跌停封板（{lo:.3f}）"
    return None


def max_qty_by_liquidity(bar: Bar, price: float, participation: float) -> int:
    """参与率上限：单次成交不超过 bar 成交额的一个比例。"""
    if price <= 0 or participation <= 0:
        return 0
    return int(bar.amount * participation / price)
