"""日频驱动：决策在 t 日收盘，成交在 t+1。

时序（每根日线）
----------------
1. 应用当日公司行为（拆分改份额、分红进现金）
2. 执行昨日产生的订单（用当日 open 或 close）
3. 用**原始收盘价**估值
4. 基于 as-of 视图生成今日目标 → 订单，留给下一交易日

第 4 步只用 t 及之前的信息，第 2 步用的是 t 的价格 —— 两者时间上不重叠，无前视。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import pandas as pd

from ..actions import load_actions
from ..cost import CostModel
from ..ledger import Ledger
from ..order import Order, OrderBook, try_fill
from ..profile import MarketProfile
from ..rules import Bar


@dataclass
class BacktestResult:
    equity: pd.DataFrame                      # date, equity, cash, n_pos
    fills: pd.DataFrame
    rejected: pd.DataFrame
    turnover: float = 0.0
    fees: float = 0.0
    actions: dict = field(default_factory=dict)

    @property
    def returns(self) -> pd.Series:
        e = self.equity.set_index("date")["equity"]
        return e.pct_change().dropna()


class DailyDriver:
    def __init__(self, ctx, profile: MarketProfile, cost: CostModel | None = None,
                 cash: float = 1_000_000.0, participation: float = 0.1,
                 fill_price: Literal["open", "close"] = "open",
                 fill_mode: str = "touch",
                 share_cache: dict | None = None) -> None:
        self.ctx = ctx
        self.profile = profile
        self.cost = cost or CostModel()
        self.cash = cash
        self.participation = participation
        if fill_price not in ("open", "close"):
            raise ValueError(f"fill_price 必须是 'open' 或 'close'，得到 {fill_price!r}")
        self.fill_price = fill_price
        self.fill_mode = fill_mode
        self.actions = load_actions(ctx.calendar(), paths=getattr(ctx, "paths", None))
        # 按日期反查，避免每日遍历 1737 只
        self._acts_by_date: dict[int, list[tuple[str, str, float, float]]] = {}
        for _code, _days in self.actions.items():
            for _d, _lst in _days.items():
                for _kind, _ratio, _cash in _lst:
                    self._acts_by_date.setdefault(_d, []).append((_code, _kind, _ratio, _cash))
        # 允许外部注入缓存：同一进程跑多个参数配置时，行情只加载一次。
        # 这是扫描提速的关键 —— 每个配置 1 秒里有 0.9 秒是读 parquet。
        self._cache: dict[str, pd.DataFrame] = share_cache if share_cache is not None else {}

    # ------------------------------------------------------------------
    def run(self, strategy, start: int, end: int) -> BacktestResult:
        cal = [d for d in self.ctx.calendar() if start <= d <= end]
        if not cal:
            raise ValueError("区间内没有交易日")

        ledger = Ledger(self.cash, self.profile)
        book = OrderBook()
        rows, prev_close, last_px = [], {}, {}

        for i, day in enumerate(cal):
            # 1) 公司行为（拆分改份额 / 分红进现金）
            for code, kind, ratio, cash_ps in self._acts_by_date.get(day, []):
                ledger.apply_action(code, day, kind, ratio, cash_ps)

            # 需要行情的标的 = 今日有挂单的 ∪ 已持有的
            need = set(book.codes()) | {c for c in ledger.positions if ledger.qty(c)}
            bars = self._bars_for(need, day, start, end)
            for c, b in bars.items():
                last_px[c] = b.close

            # 2) 执行昨日订单（用今日价格）
            for code in book.codes():
                order = book.pop(code)
                bar = bars.get(code)
                if bar is None:
                    ledger._reject(code, day, order.side, order.qty, "当日无行情")
                    continue
                res = try_fill(order, bar, self.profile, self.cost,
                               prev_close.get(code), self.participation,
                               self.fill_mode, self.fill_price)
                if not res.ok:
                    ledger._reject(code, day, order.side, order.qty, res.reason or "未成交")
                    continue
                fill = (ledger.buy(code, day, res.filled, res.price, order.tag)
                        if order.side == "buy"
                        else ledger.sell(code, day, res.filled, res.price, order.tag))
                hook = getattr(strategy, "on_fill", None)
                if fill is not None and callable(hook):
                    hook(fill)

            # 3) 估值：原始收盘价；停牌标的沿用最近价
            px_now = {c: (bars[c].close if c in bars else last_px[c])
                      for c in need if c in bars or c in last_px}
            equity = ledger.equity(px_now)
            rows.append({"date": day, "equity": equity, "cash": ledger.cash,
                         "n_pos": sum(1 for c in ledger.positions if ledger.qty(c))})
            for c, b in bars.items():
                prev_close[c] = b.close

            # 4) 生成明日订单（只用 as-of 信息 + 今日收盘价做规模换算）
            if i < len(cal) - 1:
                view = self.ctx.asof(day)
                lookback = getattr(strategy, "lookback", None)
                if callable(lookback):
                    n = lookback()
                    if n is not None:
                        if hasattr(view, "with_lookback"):
                            view = view.with_lookback(n)
                        else:
                            # Compatibility for custom contexts that predate
                            # lookback-aware views; real DataContext views
                            # always take the branch above.
                            try:
                                view = self.ctx.asof(day, lookback=n)
                            except TypeError:
                                pass
                targets = strategy.targets(view)
                # 注意：{} 表示"全部清仓"，None 表示"不改变"。
                # 若用 `if targets:` 判断，空字典会被当成无变化，永远不卖 —— 曾踩过。
                if targets is not None:
                    # 首日既无持仓也无挂单，目标标的的价格不在 need 里 ——
                    # 必须补取，否则订单规模算不出来，永远不会下单。
                    extra = [c for c in targets if c not in px_now]
                    if extra:
                        more = self._bars_for(extra, day, start, end)
                        for c, b in more.items():
                            last_px[c] = b.close
                            px_now[c] = b.close
                            # The next day's limit check needs this close as
                            # prev_close for a first-time entry.
                            prev_close[c] = b.close
                    self._build_orders(ledger, book, targets, px_now, day)

        return self._result(rows, ledger)

    def _load(self, code: str, start: int, end: int) -> pd.DataFrame:
        """整段区间预取一次，之后按日期查内存。逐日查表会慢两个数量级。"""
        if code not in self._cache:
            df = self.ctx.bars(code, start=start, end=end)
            self._cache[code] = (df.set_index("date").sort_index()
                                 if len(df) else pd.DataFrame())
        return self._cache[code]

    def _bars_for(self, codes, day: int, start: int, end: int) -> dict[str, Bar]:
        out: dict[str, Bar] = {}
        for code in codes:
            df = self._load(code, start, end)
            if len(df) == 0 or day not in df.index:
                continue
            r = df.loc[day]
            tr = r.get("tradable", True)
            tradable = True if pd.isna(tr) else bool(tr)
            out[code] = Bar(code=code, date=int(day),
                            open=float(r["open"]), high=float(r["high"]),
                            low=float(r["low"]), close=float(r["close"]),
                            volume=float(r["volume"]), amount=float(r["amount"]),
                            tradable=tradable)
        return out

    def _build_orders(self, ledger, book, targets, closes, day) -> None:
        equity = ledger.equity(closes)
        lot = lambda c: self.profile.lot_size(c)
        # 权重和必须 ≤ 1：超过会靠"现金不足"静默缩量，等于悄悄改配置
        wsum = float(sum(targets.values()))
        if not math.isfinite(wsum) or wsum > 1.0 + 1e-6:
            raise ValueError(f"目标权重之和 {wsum:.6f} > 1：targets 必须 ≤ 1")
        neg = [c for c, w in targets.items() if float(w) < 0]
        if neg:
            raise ValueError(f"目标权重为负：{neg[:5]}（本引擎 long-only）")

        # 排序的 universe：订单顺序确定，不再受 set 的哈希顺序影响
        # （同样的输入，两次运行必须得到完全一样的结果）
        universe = sorted(set(targets) | {c for c in ledger.positions if ledger.qty(c)})

        # 先卖后买：卖出回笼的现金当日可用。
        # 如果买在卖之前执行，买单会被"现金不足"缩量 —— 结果会依赖字典/集合的遍历顺序。
        sells, buys = [], []
        for code in universe:
            w = float(targets.get(code, 0.0))
            px = closes.get(code)
            if not px or px <= 0:
                continue
            target_qty = int(equity * w / px / lot(code)) * lot(code)
            delta = target_qty - ledger.qty(code)
            if delta > 0:
                buys.append((code, delta))
            elif delta < 0:
                sellable = min(-delta, ledger.available(code, day))
                if sellable > 0:
                    sells.append((code, sellable))
        for code, q in sells:
            book.add(Order(code, "sell", q, tag="rebalance"))
        for code, q in buys:
            book.add(Order(code, "buy", q, tag="rebalance"))

    def _result(self, rows, ledger: Ledger) -> BacktestResult:
        eq = pd.DataFrame(rows)
        fills = pd.DataFrame(
            [{"code": f.code, "side": f.side, "date": f.date, "qty": f.qty,
              "price": f.price, "notional": f.notional, "fee": f.fee, "tag": f.tag}
             for f in ledger.fills],
            columns=["code", "side", "date", "qty", "price", "notional", "fee", "tag"])
        rej = pd.DataFrame(ledger.rejected)
        turnover = float(fills["notional"].abs().sum()) if len(fills) else 0.0
        fees = float(fills["fee"].sum()) if len(fills) else 0.0
        return BacktestResult(eq, fills, rej, turnover, fees, self.actions)
