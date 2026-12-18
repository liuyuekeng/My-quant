"""成本模型：tick 网格 + 价差 + 滑点 + 冲击。

口径（D11）
----------
每边成本 ≈ 0.5 tick（价差）+ 0.5 tick（滑点）= 1 tick，加佣金；
往返 c = 佣金 1bp + 2 tick。成交价必须落在 tick 网格上，且朝**不利方向**取整。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .profile import Fee, MarketProfile


def align(px: float, tick: float, side: str) -> float:
    """把价格对齐到 tick 网格，买向上取整、卖向下取整（只能更差）。"""
    if tick <= 0:
        return px
    n = px / tick
    if side == "buy":
        return round(math.ceil(n - 1e-9) * tick, 10)
    return round(math.floor(n + 1e-9) * tick, 10)


@dataclass
class CostModel:
    """`spread_ticks + slippage_ticks` 之和是每边的价格惩罚（以 tick 计）。"""

    spread_ticks: float = 0.5
    slippage_ticks: float = 0.5
    impact_coef: float = 0.0      # 冲击：k × sqrt(成交额占比)，0 = 关闭
    extra_slippage_bp: float = 0.0  # 额外 bp 滑点（日频/信号延迟的补偿）

    def exec_price(self, code: str, side: str, ref_price: float,
                   profile: MarketProfile, bar_amount: float | None = None,
                   qty: int = 0) -> float:
        tick = profile.price_tick(code)
        bump = (self.spread_ticks + self.slippage_ticks) * tick
        px = ref_price + (bump if side == "buy" else -bump)
        if self.extra_slippage_bp:
            adj = ref_price * self.extra_slippage_bp / 10000.0
            px += adj if side == "buy" else -adj
        if self.impact_coef and bar_amount and qty:
            part = min(1.0, qty * px / max(bar_amount, 1.0))
            imp = ref_price * self.impact_coef / 10000.0 * math.sqrt(part)
            px += imp if side == "buy" else -imp
        return align(px, tick, side)

    def fees(self, code: str, side: str, qty: int, price: float,
             profile: MarketProfile) -> Fee:
        return profile.fees(code, side, qty * price)

    def total(self, code: str, side: str, qty: int, price: float,
              profile: MarketProfile) -> float:
        return self.fees(code, side, qty, price, profile).total


def round_trip_cost_bp(tick_bp: float, commission_bp: float = 1.0) -> float:
    """往返成本（bp）：佣金 + 2 tick。D11 的 c 就是这个。"""
    return commission_bp + 2.0 * tick_bp
