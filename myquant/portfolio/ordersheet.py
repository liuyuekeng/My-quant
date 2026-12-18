"""每日交易清单（F8.2）：目标权重 → 可执行的买卖份数 + 预计成本。

清单必须"照着能下单"，所以要处理：
  * 交易单位取整（A股 100 份）
  * 可用份额（T+1 冻结）
  * 现金约束（买入总成本不得超过可用现金）
  * 成本预估（佣金 + 价差 + 滑点）
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..engine.cost import CostModel
from ..engine.profile import MarketProfile


@dataclass
class OrderSheet:
    rows: pd.DataFrame
    cash_used: float = 0.0
    total_cost: float = 0.0
    blocked: list[dict] = field(default_factory=list)

    def to_frame(self) -> pd.DataFrame:
        return self.rows

    def __len__(self) -> int:
        return len(self.rows)


COLS = ["code", "side", "qty", "price", "notional", "est_cost", "reason"]


def build_order_sheet(target_weights: dict[str, float],
                      prices: dict[str, float],
                      equity: float,
                      cash: float,
                      current_qty: dict[str, int],
                      available_qty: dict[str, int],
                      profile: MarketProfile,
                      cost: CostModel,
                      min_trade_notional: float = 0.0) -> OrderSheet:
    """生成清单。买卖分开排序：先卖后买（卖出释放现金）。"""
    rows: list[dict] = []
    blocked: list[dict] = []

    # 1) 先算目标份额
    targets: dict[str, int] = {}
    for code, w in target_weights.items():
        px = prices.get(code)
        if not px or px <= 0:
            blocked.append({"code": code, "reason": "无价格"})
            continue
        lot = profile.lot_size(code)
        targets[code] = int(max(0.0, equity * float(w)) / px / lot) * lot

    # 持仓里不在目标中的 → 目标 0（清仓）
    for code, q in current_qty.items():
        if q > 0 and code not in targets:
            targets[code] = 0

    # 2) 卖出
    for code, tgt in targets.items():
        cur = int(current_qty.get(code, 0))
        delta = tgt - cur
        if delta >= 0:
            continue
        px = prices[code]
        sellable = min(-delta, int(available_qty.get(code, 0)))
        lot = profile.lot_size(code)
        sellable = (sellable // lot) * lot
        if sellable <= 0:
            blocked.append({"code": code, "reason": "无可卖份额（T+1 冻结）"})
            continue
        fee = cost.total(code, "sell", sellable, px, profile)
        rows.append({"code": code, "side": "sell", "qty": sellable, "price": px,
                     "notional": sellable * px, "est_cost": fee, "reason": "rebalance"})

    # 3) 买入（受现金约束）
    cash_avail = float(cash) + sum(r["notional"] - r["est_cost"] for r in rows
                                   if r["side"] == "sell")
    cash_used = 0.0
    total_cost = sum(r["est_cost"] for r in rows)
    for code, tgt in targets.items():
        cur = int(current_qty.get(code, 0))
        delta = tgt - cur
        if delta <= 0:
            continue
        px = prices[code]
        lot = profile.lot_size(code)
        qty = (delta // lot) * lot
        if qty <= 0:
            continue
        # 现金不足则缩量
        unit_cost = px + cost.total(code, "buy", 1, px, profile)
        max_qty = int((cash_avail - cash_used) / unit_cost) if unit_cost > 0 else 0
        max_qty = (max_qty // lot) * lot
        if max_qty < qty:
            blocked.append({"code": code, "reason": f"现金不足，缩量 {qty}→{max_qty}"})
            qty = max_qty
        if qty <= 0:
            continue
        notional = qty * px
        if min_trade_notional and notional < min_trade_notional:
            blocked.append({"code": code, "reason": f"金额 {notional:.0f} 低于下限"})
            continue
        fee = cost.total(code, "buy", qty, px, profile)
        cash_used += notional + fee
        total_cost += fee
        rows.append({"code": code, "side": "buy", "qty": qty, "price": px,
                     "notional": notional, "est_cost": fee, "reason": "rebalance"})

    if not rows:
        return OrderSheet(pd.DataFrame(columns=COLS), 0.0, 0.0, blocked)
    df = pd.DataFrame(rows)[COLS]
    return OrderSheet(df, cash_used, total_cost, blocked)
