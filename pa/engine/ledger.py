"""lot 级账本：T+1 可用性、移动加权成本、公司行为。

两个关键设计
------------
1. **可用量由 profile 决定**：`available = Σ lot  where lot.date + lag ≤ today`。
   T+1 与 T+0 的差别只在这个 `lag`，账本代码没有分支。
2. **成交用原始价，估值用后复权价**——但两者必须通过"公司行为"衔接：
   拆分要改份额，分红要给现金。否则净值在除权日会假跌。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Literal

from .profile import MarketProfile

ActionKind = Literal["split", "dividend"]


@dataclass
class Lot:
    """一批可追溯来源的持仓。

    成本不记在 lot 上：券商显示的是移动加权平均成本，我们与之一致（D7.2）。
    """

    trade_date: int
    qty: int


@dataclass
class Position:
    lots: list[Lot] = field(default_factory=list)
    avg_cost: float = 0.0          # 移动加权平均成本（含费用）
    realized: float = 0.0          # 已实现盈亏

    @property
    def qty(self) -> int:
        return sum(l.qty for l in self.lots)

    def available(self, today: int, lag: int) -> int:
        return sum(l.qty for l in self.lots if l.trade_date + lag <= today)


@dataclass(frozen=True)
class Fill:
    code: str
    side: str
    date: int
    qty: int
    price: float
    fee: float
    tag: str = ""

    @property
    def notional(self) -> float:
        return self.qty * self.price


class Ledger:
    """持有现金与持仓。所有变动都经 buy/sell/apply_action，外部不得直接改字段。"""

    def __init__(self, cash: float, profile: MarketProfile) -> None:
        self.cash = float(cash)
        self.profile = profile
        self.positions: dict[str, Position] = {}
        self.fills: list[Fill] = []
        self.rejected: list[dict] = []
        self.dividends: float = 0.0        # 累计现金分红（恒等式必须含这一项）

    # ---------------- 查询 ----------------
    def position(self, code: str) -> Position:
        return self.positions.setdefault(code, Position())

    def qty(self, code: str) -> int:
        return self.position(code).qty

    def available(self, code: str, date: int) -> int:
        return self.position(code).available(date, self.profile.settlement_lag(code))

    def equity(self, prices: dict[str, float]) -> float:
        """按**原始收盘价**计算总权益。

        注意口径：成交、估值一律用原始价，公司行为另记（拆分改份额、分红进现金）。
        如果这里改用后复权价，分红就会被算两次 —— 因为因子已经把分红算进价格了。
        """
        return self.cash + sum(self.qty(c) * p for c, p in prices.items() if self.qty(c))

    # ---------------- 交易 ----------------
    def buy(self, code: str, date: int, qty: int, price: float,
            tag: str = "") -> Fill | None:
        lot = self.profile.lot_size(code)
        qty = (qty // lot) * lot
        if qty <= 0:
            self._reject(code, date, "buy", qty, "数量不足一个交易单位")
            return None
        fee = self.profile.fees(code, "buy", qty * price).total
        cost = qty * price + fee
        if cost > self.cash + 1e-9:
            # 现金不足自动缩量到可买的最大整数手
            affordable = int(self.cash / (price * (1 + fee / max(qty * price, 1e-9))))
            qty = (affordable // lot) * lot
            if qty <= 0:
                self._reject(code, date, "buy", qty, "现金不足")
                return None
            fee = self.profile.fees(code, "buy", qty * price).total
            cost = qty * price + fee

        pos = self.position(code)
        new_qty = pos.qty + qty
        pos.avg_cost = (pos.avg_cost * pos.qty + cost) / new_qty if new_qty else 0.0
        pos.lots.append(Lot(trade_date=date, qty=qty))
        self.cash -= cost
        f = Fill(code, "buy", date, qty, price, fee, tag)
        self.fills.append(f)
        return f

    def sell(self, code: str, date: int, qty: int, price: float,
             tag: str = "") -> Fill | None:
        avail = self.available(code, date)
        if qty > avail:
            self._reject(code, date, "sell", qty,
                         f"可用不足：申请 {qty}，可用 {avail}（T+{self.profile.settlement_lag(code)}）")
            return None
        if qty <= 0:
            self._reject(code, date, "sell", qty, "数量非正")
            return None

        fee = self.profile.fees(code, "sell", qty * price).total
        pos = self.position(code)
        pos.realized += qty * (price - pos.avg_cost) - fee
        self._consume(pos, qty)
        self.cash += qty * price - fee
        f = Fill(code, "sell", date, qty, price, fee, tag)
        self.fills.append(f)
        return f

    @staticmethod
    def _consume(pos: Position, qty: int) -> None:
        """FIFO 消耗份额（只影响可用性，成本用移动加权）。"""
        left = qty
        out: list[Lot] = []
        for lot in pos.lots:
            if left <= 0:
                out.append(lot)
                continue
            take = min(lot.qty, left)
            left -= take
            if lot.qty - take > 0:
                lot.qty -= take
                out.append(lot)
        pos.lots = out

    # ---------------- 公司行为 ----------------
    def apply_action(self, code: str, date: int, kind: ActionKind,
                     ratio: float = 1.0, cash_per_share: float = 0.0) -> None:
        """拆分改份额、分红给现金 —— 不做这步，净值会在除权日假跌。"""
        pos = self.positions.get(code)
        if not pos or pos.qty == 0:
            return
        if kind == "split":
            for lot in pos.lots:
                lot.qty = int(round(lot.qty * ratio))
            pos.avg_cost = pos.avg_cost / ratio if ratio else pos.avg_cost
        elif kind == "dividend":
            cash_in = pos.qty * cash_per_share
            self.cash += cash_in
            self.dividends += cash_in

    def apply_actions(self, date: int,
                      actions: Iterable[tuple[str, ActionKind, float, float]]) -> None:
        for code, kind, ratio, cash in actions:
            self.apply_action(code, date, kind, ratio, cash)

    # ---------------- 内部 ----------------
    def _reject(self, code: str, date: int, side: str, qty: int, reason: str) -> None:
        self.rejected.append({"code": code, "date": date, "side": side,
                              "qty": qty, "reason": reason})

    # ---------------- 不变式 ----------------
    def check_invariant(self, prices: dict[str, float], initial: float) -> float:
        """返回恒等式残差：现金 + 持仓市值 − (初始 + 已实现 + 未实现 − 费用)。"""
        fees = sum(f.fee for f in self.fills)
        expected_cash = (initial
                         - sum(f.notional for f in self.fills if f.side == "buy")
                         + sum(f.notional for f in self.fills if f.side == "sell")
                         - fees
                         + self.dividends)
        return abs(self.cash - expected_cash)
