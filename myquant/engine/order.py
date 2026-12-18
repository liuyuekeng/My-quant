"""订单与撮合（D15）。

三原则
------
1. 订单在**下一根 bar** 判定，绝不当根成交
2. 市价单按 `fill_price` 选定的 open/close 成交；限价是硬上限
3. 价格对齐 tick 网格，且朝不利方向取整
另：同一标的同一 bar 只允许一个活动订单；参与率上限导致部分成交。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .cost import CostModel, align
from .profile import MarketProfile
from .rules import Bar, max_qty_by_liquidity, reject_reason

Side = str  # buy / sell


@dataclass
class Order:
    code: str
    side: Side
    qty: int
    kind: str = "market"           # market | limit
    limit: float | None = None
    tif: int = 1                   # 剩余有效 bar 数
    tag: str = ""

    def __post_init__(self) -> None:
        if self.kind == "limit" and self.limit is None:
            raise ValueError("限价单必须给 limit")
        if self.qty <= 0:
            raise ValueError("数量必须为正")


@dataclass
class FillResult:
    filled: int = 0
    price: float = 0.0
    reason: str | None = None

    @property
    def ok(self) -> bool:
        return self.filled > 0


class OrderBook:
    """每个标的每根 bar 最多一个活动订单。"""

    def __init__(self) -> None:
        self._orders: dict[str, Order] = {}

    def add(self, order: Order) -> None:
        if order.code in self._orders:
            raise ValueError(
                f"{order.code} 已有活动订单；同 bar 同标的只允许一单（D15），"
                f"否则无法判定先到高点还是低点")
        self._orders[order.code] = order

    def pop(self, code: str) -> Order | None:
        return self._orders.pop(code, None)

    def codes(self) -> list[str]:
        return list(self._orders)

    def __len__(self) -> int:
        return len(self._orders)


def try_fill(order: Order, bar: Bar, profile: MarketProfile,
             cost: CostModel, prev_close: float | None,
             participation: float = 0.1, mode: str = "touch",
             fill_price: str = "open") -> FillResult:
    """在给定 bar 上尝试成交。返回 FillResult（可能部分成交或附带原因）。

    ``fill_price`` selects the reference price for market orders (open/close);
    limit orders keep their limit constraint and use the same reference.
    """
    if fill_price not in ("open", "close"):
        raise ValueError(f"fill_price 必须是 'open' 或 'close'，得到 {fill_price!r}")
    why = reject_reason(bar, order.side, profile, prev_close)
    if why:
        return FillResult(reason=why)

    reference = bar.close if fill_price == "close" else bar.open

    if order.kind == "limit":
        assert order.limit is not None
        if mode == "strict":
            touched = (bar.close <= order.limit) if order.side == "buy" \
                else (bar.close >= order.limit)
        else:
            touched = (bar.low <= order.limit) if order.side == "buy" \
                else (bar.high >= order.limit)
        if not touched:
            return FillResult(reason="未触及限价")

        tick = profile.price_tick(order.code)
        if order.side == "buy":
            px = min(order.limit, reference)
            px = align(px, tick, "buy")
            px = min(px, order.limit)          # 限价是硬上限，不得越过
        else:
            px = max(order.limit, reference)
            px = align(px, tick, "sell")
            px = max(px, order.limit)
    else:
        px = cost.exec_price(order.code, order.side, reference, profile,
                             bar_amount=bar.amount, qty=order.qty)

    cap = max_qty_by_liquidity(bar, px, participation)
    lot = profile.lot_size(order.code)
    qty = int(min(order.qty, cap))
    if order.side == "buy":
        qty = (qty // lot) * lot          # 买入必须整手
    # 卖出允许零股：拆分会产生非整手残股（如 45 股），A 股规则允许零股卖出。
    if qty <= 0:
        if order.side == "buy":
            return FillResult(reason=f"不足 1 手（可成交 {cap} 股，整手后为 0）")
        return FillResult(reason=f"参与率上限不足（可成交 {cap}）")
    return FillResult(filled=qty, price=px)
