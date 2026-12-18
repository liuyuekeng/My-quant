"""日内驱动：BaseHold-T（D7/D8/D9）。

语义
----
* **底仓外生**：`base_qty` 由外部给定，策略对它只读（D8）
* **策略只产出 `intraday_dev`**：相对底仓的份额偏离，可正可负
* **收盘必须回到 0 偏离**（D9）；平不掉的记 `drift_event` 并结转
* **14:30 后禁止开新仓**（D7 a+c）
* **只评估 T 账本**（D12）：`intraday_pnl` 与底仓 beta 分列
* 用日线昨收与 `tradable` 做涨跌停/停牌检查；按 profile 的 settlement_lag
  限制当日可卖底仓，收盘强平也受参与率上限约束

性能
----
策略拿到的是 `DayWindow`（当日 numpy 视图），不是 DataFrame 切片。
早先每根 bar 做 `.iloc[-1]` 一类的 pandas 操作，单次回测要 5 s 以上，
200 次参数扫描直接跑到超时；换成数组视图后降到 ~0.2 s。
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol

import numpy as np
import pandas as pd

from ..cost import CostModel, align
from ..profile import MarketProfile
from ..rules import Bar, reject_reason


class Mode(str, Enum):
    BASE_HOLD_T = "BaseHold-T"
    INTRADAY_FLAT = "IntradayFlat"


@dataclass
class StopOrder:
    """触价单（止损单/突破单）。

    与「收盘出信号、次 bar 开盘成交」不同，触价单在**bar 内部**成交：
    买入单在 `bar.high >= trigger` 时以 `max(trigger, bar.open)` 成交
    —— 跳空穿越时按开盘价（更差），这是现实约束。
    """

    side: str          # buy / sell
    trigger: float
    qty: int
    tag: str = ""
    priority: int = 0     # 同 bar 多单同时触发时，取优先级最高者（并列则全部跳过）
    exact: bool = False   # True = 按触发价成交，不加价差/滑点（用于止盈止损）
    kind: str = "stop"    # stop = 突破才成交（止损单）；limit = 回落到触发价才成交（止盈单）


class DayWindow:
    """Read-only view of the current day up to the current bar (``n``).

    The full-day arrays stay private.  Every public array is a view truncated to
    ``[:n + 1]`` and marked read-only, so a strategy cannot read the closing
    price from bar 0 or mutate the data used by later bars.  The driver advances
    ``n`` through the private ``_set_n`` method between strategy callbacks.
    """

    __slots__ = ("date", "_open", "_high", "_low", "_close", "_volume",
                 "_amount", "_hhmm", "_ts", "_n")

    def __init__(self, date: int, open: np.ndarray, high: np.ndarray,
                 low: np.ndarray, close: np.ndarray, volume: np.ndarray,
                 amount: np.ndarray, hhmm: np.ndarray, ts: np.ndarray,
                 n: int = 0) -> None:
        self.date = int(date)
        self._open = open
        self._high = high
        self._low = low
        self._close = close
        self._volume = volume
        self._amount = amount
        self._hhmm = hhmm
        self._ts = ts
        for _arr in (open, high, low, close, volume, amount, hhmm, ts):
            _arr.flags.writeable = False
        self._n = 0
        self._set_n(n)

    @property
    def n(self) -> int:
        return self._n

    def _set_n(self, n: int) -> None:
        n = int(n)
        if not 0 <= n < len(self._close):
            raise IndexError(f"DayWindow bar index {n} out of range")
        self._n = n

    def _view(self, values: np.ndarray) -> np.ndarray:
        view = values[: self._n + 1]
        view.flags.writeable = False
        return view

    @property
    def open(self) -> np.ndarray:
        return self._view(self._open)

    @property
    def high(self) -> np.ndarray:
        return self._view(self._high)

    @property
    def low(self) -> np.ndarray:
        return self._view(self._low)

    @property
    def close(self) -> np.ndarray:
        return self._view(self._close)

    @property
    def volume(self) -> np.ndarray:
        return self._view(self._volume)

    @property
    def amount(self) -> np.ndarray:
        return self._view(self._amount)

    @property
    def hhmm(self) -> np.ndarray:
        return self._view(self._hhmm)

    @property
    def ts(self) -> np.ndarray:
        return self._view(self._ts)

    def __len__(self) -> int:
        return self._n + 1

    def upto(self, name: str) -> np.ndarray:
        return getattr(self, name)

    def last(self, name: str) -> float:
        return float(getattr(self, name)[self._n])

    @property
    def price(self) -> float:
        return float(self.close[-1])

    @property
    def clock(self) -> int:
        return int(self.hhmm[-1])


class IntradayStrategy(Protocol):
    """日内策略契约。

    `win` 是截至当前 bar 的当日视图，物理上无法看到未来。
    返回目标 `intraday_dev`（份额，正 = 加仓，负 = 减仓）。
    """

    def decide(self, win: DayWindow, base_qty: int,
               dev_now: int, hhmm: int) -> int: ...


@dataclass
class Trade:
    code: str
    date: int
    ts: pd.Timestamp
    side: str
    qty: int
    price: float
    fee: float
    tag: str = ""

    @property
    def notional(self) -> float:
        return self.qty * self.price


@dataclass
class IntradayResult:
    daily: pd.DataFrame
    trades: pd.DataFrame
    exposure: pd.DataFrame
    drift: pd.DataFrame
    base_qty: int = 0
    capture: float = float("nan")

    @property
    def t_returns(self) -> pd.Series:
        d = self.daily.set_index("date")
        return d["t_pnl"] / d["base_value"].replace(0, np.nan)

    @property
    def t_equity(self) -> pd.Series:
        d = self.daily.set_index("date")
        return d["t_pnl"].cumsum() / d["base_value"].iloc[0] + 1.0


class IntradayDriver:
    def __init__(self, ctx, profile: MarketProfile, cost: CostModel | None = None,
                 code: str = "510300.SH", base_qty: int = 0,
                 participation: float = 0.1, no_new_after: int = 1430,
                 pessimistic: bool = False, share_cache: dict | None = None,
                 stop_model: str = "trigger") -> None:
        self.ctx = ctx
        self.profile = profile
        self.cost = cost or CostModel(spread_ticks=0.5, slippage_ticks=0.5)
        self.code = code
        self.base_qty = int(base_qty)
        self.participation = participation
        self.no_new_after = no_new_after
        self.pessimistic = pessimistic
        # 触价单成交模型：
        #   trigger = 按触发价成交（跳空则按开盘价）—— 与策略原意一致
        #   close   = 触及后按该 bar 收盘价成交 —— 最悲观
        self.stop_model = stop_model
        self._cache: dict = share_cache if share_cache is not None else {}

    # ------------------------------------------------------------------
    def _daily_risk(self, start: int, end: int) -> tuple[dict[int, float], dict[int, bool]]:
        """Per-day previous close and tradable flag for limit/suspension checks."""
        start_day = int(start)
        prev_fn = getattr(self.ctx, "prev_trading_day", None)
        if callable(prev_fn):
            prev = prev_fn(start_day)
            if prev is not None:
                start_day = min(start_day, int(prev))
        daily = self.ctx.bars(self.code, freq="day", start=start_day, end=end)
        if daily is None or len(daily) == 0 or "date" not in daily.columns:
            return {}, {}
        sort_cols = ["date"] + (["ts"] if "ts" in daily.columns else [])
        last = daily.sort_values(sort_cols).groupby("date").last()
        dates = sorted(int(d) for d in last.index)
        prev_close: dict[int, float] = {}
        tradable: dict[int, bool] = {}
        for pos, day in enumerate(dates):
            row = last.loc[day]
            if pos:
                prev_close[day] = float(last.loc[dates[pos - 1], "close"])
            if "tradable" in last.columns:
                value = row["tradable"]
                tradable[day] = True if pd.isna(value) else bool(value)
        return prev_close, tradable

    def _allowed(self, day: int, win: DayWindow, i: int, side: str,
                 prev_close: float | None, tradable: bool) -> bool:
        bar = Bar(self.code, day, float(win.open[i]), float(win.high[i]),
                  float(win.low[i]), float(win.close[i]), float(win.volume[i]),
                  float(win.amount[i]), tradable=tradable)
        return reject_reason(bar, side, self.profile, prev_close) is None

    def run(self, strategy: IntradayStrategy, start: int, end: int) -> IntradayResult:
        key = (self.code, int(start), int(end))
        if key not in self._cache:
            self._cache[key] = self.ctx.bars(self.code, freq="min5", start=start, end=end)
        bars = self._cache[key]
        if len(bars) == 0:
            raise ValueError("区间内没有 5min 数据")
        bars = bars.sort_values("ts")

        day_key = bars["ts"].dt.strftime("%Y%m%d").astype(int).to_numpy()
        cols = {c: bars[c].to_numpy(dtype=float)
                for c in ("open", "high", "low", "close", "volume", "amount")}
        hhmm_all = (bars["ts"].dt.hour * 100 + bars["ts"].dt.minute).to_numpy()
        ts_all = bars["ts"].to_numpy()
        # Freeze the day slices at the source as well: a strategy that reaches
        # into the implementation cannot mutate bars used by later fills.
        for _arr in (*cols.values(), hhmm_all, ts_all):
            _arr.flags.writeable = False
        bounds = np.flatnonzero(np.r_[True, day_key[1:] != day_key[:-1]])
        ends = np.r_[bounds[1:], len(day_key)]
        prev_close_by_day, tradable_by_day = self._daily_risk(start, end)

        trades: list[Trade] = []
        drift: list[dict] = []
        exposure: list[dict] = []
        rows: list[dict] = []
        lot = self.profile.lot_size(self.code)
        px_tick = self.profile.price_tick(self.code)

        for bi, (lo_i, hi_i) in enumerate(zip(bounds, ends)):
            day = int(day_key[lo_i])
            win = DayWindow(
                date=day,
                open=cols["open"][lo_i:hi_i], high=cols["high"][lo_i:hi_i],
                low=cols["low"][lo_i:hi_i], close=cols["close"][lo_i:hi_i],
                volume=cols["volume"][lo_i:hi_i], amount=cols["amount"][lo_i:hi_i],
                hhmm=hhmm_all[lo_i:hi_i], ts=ts_all[lo_i:hi_i], n=0)

            n_bars = hi_i - lo_i
            prev_close = prev_close_by_day.get(day)
            day_tradable = tradable_by_day.get(day, True)
            dev = 0
            realized = fees = turnover = 0.0
            n_tr = 0
            bought = sold = 0
            lag = self.profile.settlement_lag(self.code)

            # --- 开盘瞬间可下的单（只能用 open[0] 与盘前信息） ---
            at_open = getattr(strategy, "opening_orders", None)
            if callable(at_open):
                win._set_n(0)
                for od in at_open(win, 0, self.base_qty) or []:
                    if not self._allowed(day, win, 0, od.side, prev_close, day_tradable):
                        continue
                    max_qty = self._sellable(bought, sold, lag) if od.side == "sell" else None
                    filled = self._fill_stop(od, win, 0, lot, max_qty=max_qty)
                    if filled is None:
                        continue
                    qty, px, fee = filled
                    if od.side == "buy":
                        bought += qty
                    else:
                        sold += qty
                    signed = qty if od.side == "buy" else -qty
                    dev += signed
                    realized += -signed * px - fee
                    fees += fee
                    turnover += qty * px
                    n_tr += 1
                    _t = Trade(self.code, day, pd.Timestamp(win.ts[0]),
                               od.side, qty, px, fee, od.tag)
                    trades.append(_t)
                    hook = getattr(strategy, "on_fill", None)
                    if callable(hook):
                        hook(_t)
                    exposure.append({"ts": win.ts[0], "dev": dev, "price": px})

            for i in range(n_bars):
                # --- 触价单：用「截至上一根 bar」的信息下单，在本根 bar 内成交 ---
                emit = getattr(strategy, "pending_orders", None)
                if callable(emit) and i > 0:
                    win._set_n(i - 1)
                    batch = list(emit(win, dev, self.base_qty) or [])
                    win._set_n(i)
                    # D15：同 bar 同标的只允许一个成交。若多张单同时触发
                    # （例如巨幅 bar 同时穿过上下轨），说明该 bar 信息矛盾，
                    # 全部跳过比"任取其一"更诚实。
                    hits = [od for od in batch if self._stop_touched(od, win, i)]
                    if len(hits) > 1:
                        top = max(o.priority for o in hits)
                        best = [o for o in hits if o.priority == top]
                        # 并列最高 → 信息矛盾，全部跳过；否则取最高优先级（如止损优先于止盈）
                        hits = best if len(best) == 1 else []
                    for od in hits:
                        if not self._allowed(day, win, i, od.side, prev_close, day_tradable):
                            continue
                        max_qty = self._sellable(bought, sold, lag) if od.side == "sell" else None
                        filled = self._fill_stop(od, win, i, lot, max_qty=max_qty)
                        if filled is None:
                            continue
                        qty, px, fee = filled
                        if od.side == "buy":
                            bought += qty
                        else:
                            sold += qty
                        signed = qty if od.side == "buy" else -qty
                        dev += signed
                        realized += -signed * px - fee
                        fees += fee
                        turnover += qty * px
                        n_tr += 1
                        _t = Trade(self.code, day, pd.Timestamp(win.ts[i]),
                                   od.side, qty, px, fee, od.tag)
                        trades.append(_t)
                        hook = getattr(strategy, "on_fill", None)
                        if callable(hook):
                            hook(_t)
                        exposure.append({"ts": win.ts[i], "dev": dev, "price": px})

                if i >= n_bars - 1:
                    break
                win._set_n(i)
                want = int(strategy.decide(win, self.base_qty, dev, int(win.hhmm[i])))
                delta = want - dev
                if int(win.hhmm[i]) >= self.no_new_after and delta > 0:
                    delta = 0
                if delta == 0:
                    continue

                # The strategy has returned; only now may the driver read the
                # next bar that will actually execute the decision.
                win._set_n(i + 1)
                side = "buy" if delta > 0 else "sell"
                if not self._allowed(day, win, i + 1, side, prev_close, day_tradable):
                    continue
                requested = abs(delta)
                if side == "sell":
                    requested = min(requested, self._sellable(bought, sold, lag))
                if requested <= 0:
                    continue
                ref = float(win.open[i + 1])
                if self.pessimistic:
                    ref = float(win.high[i + 1]) if side == "buy" else float(win.low[i + 1])
                px = self.cost.exec_price(self.code, side, ref, self.profile,
                                          bar_amount=float(win.amount[i + 1]),
                                          qty=requested)
                qty = min(requested, int(float(win.amount[i + 1]) * self.participation / px))
                qty = (qty // lot) * lot
                if qty <= 0:
                    continue
                fee = self.cost.total(self.code, side, qty, px, self.profile)
                if side == "buy":
                    bought += qty
                else:
                    sold += qty
                signed = qty if side == "buy" else -qty
                dev += signed
                realized += -signed * px - fee
                fees += fee
                turnover += qty * px
                n_tr += 1
                _t = Trade(self.code, day, pd.Timestamp(win.ts[i + 1]),
                           side, qty, px, fee)
                trades.append(_t)
                hook = getattr(strategy, "on_fill", None)
                if callable(hook):
                    hook(_t)
                exposure.append({"ts": win.ts[i + 1], "dev": dev, "price": px})
                if side == "sell" and dev + self.base_qty < 0:
                    drift.append({"date": day, "ts": win.ts[i + 1],
                                  "kind": "base_insufficient"})

            # 收盘强平（D9）
            win._set_n(n_bars - 1)
            if dev != 0:
                side = "buy" if dev < 0 else "sell"
                if self._allowed(day, win, n_bars - 1, side, prev_close, day_tradable):
                    px = self.cost.exec_price(self.code, side, win.price, self.profile,
                                              bar_amount=float(win.amount[-1]), qty=abs(dev))
                    qty = (abs(dev) // lot) * lot
                    if side == "sell":
                        qty = min(qty, (self._sellable(bought, sold, lag) // lot) * lot)
                    cap = int(float(win.amount[-1]) * self.participation / px) if px > 0 else 0
                    qty = min(qty, (cap // lot) * lot)
                    if qty > 0:
                        fee = self.cost.total(self.code, side, qty, px, self.profile)
                        if side == "buy":
                            bought += qty
                        else:
                            sold += qty
                        signed = qty if side == "buy" else -qty
                        realized += -signed * px - fee
                        fees += fee
                        turnover += qty * px
                        n_tr += 1
                        dev += signed
                        _t = Trade(self.code, day, pd.Timestamp(win.ts[-1]),
                                   side, qty, px, fee, "force_close")
                        trades.append(_t)
                        hook = getattr(strategy, "on_fill", None)
                        if callable(hook):
                            hook(_t)
                        exposure.append({"ts": win.ts[-1], "dev": dev, "price": px})
                if dev != 0:
                    drift.append({"date": day, "ts": win.ts[-1],
                                  "kind": "force_close_failed", "residual": int(dev)})

            rows.append({"date": day, "t_pnl": realized, "fees": fees,
                         "n_trades": n_tr, "turnover": turnover,
                         "base_value": self.base_qty * float(win.close[-1]),
                         "residual_dev": int(dev)})

        daily = pd.DataFrame(rows)
        td = (pd.DataFrame([t.__dict__ for t in trades]) if trades
              else pd.DataFrame(columns=["code", "date", "ts", "side", "qty",
                                         "price", "fee", "tag"]))
        return IntradayResult(daily=daily, trades=td,
                              exposure=pd.DataFrame(exposure),
                              drift=pd.DataFrame(drift),
                              base_qty=self.base_qty,
                              capture=self._capture(daily, start, end))

    # ------------------------------------------------------------------
    def _sellable(self, bought: int, sold: int, lag: int) -> int:
        """Shares that may be sold today.

        The base holding is assumed to be available at the start of the day.
        Same-day purchases become sellable immediately only when the profile
        says T+0; with T+1 they remain frozen.
        """
        if lag == 0:
            return max(0, self.base_qty + bought - sold)
        return max(0, self.base_qty - sold)

    def _stop_touched(self, od: StopOrder, win: DayWindow, i: int) -> bool:
        """触发判定。

        stop（止损单）：买入要在价格**涨破**触发价时成交，卖出在**跌破**时成交
        limit（止盈单）：方向相反——卖出止盈要**涨到**目标价，买入止盈要**跌到**目标价
        """
        hi, lo = float(win.high[i]), float(win.low[i])
        if od.kind == "limit":
            return lo <= od.trigger if od.side == "buy" else hi >= od.trigger
        return hi >= od.trigger if od.side == "buy" else lo <= od.trigger

    def _fill_stop(self, od: StopOrder, win: DayWindow, i: int,
                   lot: int, max_qty: int | None = None) -> tuple[int, float, float] | None:
        """判定触价单是否成交。返回 (qty, price, fee) 或 None。"""
        if od.kind == "limit" and not self._stop_touched(od, win, i):
            return None
        requested = od.qty if max_qty is None else min(od.qty, int(max_qty))
        if requested <= 0:
            return None
        hi, lo, op = float(win.high[i]), float(win.low[i]), float(win.open[i])
        if od.kind == "limit":
            # 止盈单：成交价取「更有利」的一侧（跳空高开则按开盘价成交）
            ref = min(od.trigger, op) if od.side == "buy" else max(od.trigger, op)
        elif od.side == "buy":
            if hi < od.trigger:
                return None
            ref = max(od.trigger, op) if self.stop_model == "trigger" else float(win.close[i])
        else:
            if lo > od.trigger:
                return None
            ref = min(od.trigger, op) if self.stop_model == "trigger" else float(win.close[i])

        # 14:30 之后不开新仓（多空都拦，之前的实现只拦了买入）
        if int(win.hhmm[i]) >= self.no_new_after and od.tag.startswith("entry"):
            return None

        if od.exact:
            # 按触发价成交（用户要求：止盈止损触及即出场）
            px = align(ref, self.profile.price_tick(self.code), od.side)
        else:
            px = self.cost.exec_price(self.code, od.side, ref, self.profile,
                                      bar_amount=float(win.amount[i]), qty=requested)
        cap = int(float(win.amount[i]) * self.participation / px)
        qty = (min(requested, cap) // lot) * lot
        if qty <= 0:
            return None
        fee = self.cost.total(self.code, od.side, qty, px, self.profile)
        return qty, px, fee

    def _capture(self, daily: pd.DataFrame, start: int, end: int) -> float:
        """实测捕获率 λ_hat = 日内毛收益 / Σ L_t（D13 的配套指标）。"""
        f = self.ctx.factor_frame(start=start, end=end, code=self.code)
        if len(f) == 0 or "L_t" not in f.columns:
            return float("nan")
        L = float(f["L_t"].sum())
        gross = float((daily["t_pnl"] + daily["fees"]).sum())
        base0 = float(daily["base_value"].iloc[0]) if len(daily) else 0.0
        if L <= 0 or base0 <= 0:
            return float("nan")
        return float(gross / base0 / (L / 10000.0))
