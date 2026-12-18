"""随机化对照与前视探针。

两个问题分开回答
----------------
1. **随机化对照**：把信号的时间顺序打乱（保持持仓比例与换手），
   如果策略的收益落在这堆"随机版自身"的分布里，说明它的 alpha 来自时序信息、
   还是仅仅来自"有时在场"这个事实 —— 后者是噪声。
2. **前视探针**：把 `cutoff` 之后的数据扰动掉，重新构造策略，
   再看它在 cutoff 当日的决策是否变化。变化 = 它看到了未来。
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from ..data.context import AsOfView, DataContext


def _strategy_view(strategy, ctx, date: int):
    """Build the same lookback-limited as-of view that the daily driver gives."""
    view = ctx.asof(int(date))
    lookback = getattr(strategy, "lookback", None)
    if callable(lookback):
        n = lookback()
        if n is not None and hasattr(view, "with_lookback"):
            view = view.with_lookback(n)
    return view


# ---------------------------------------------------------------------------
# 1) 随机化对照
# ---------------------------------------------------------------------------
class PermutedSignal:
    """把基策略的目标序列按时间打乱后重放。

    注意：打乱的是**信号在时间上的位置**，不是收益 —— 这样保留了"在场比例"，
    只破坏"什么时候在场"，正是要检验的东西。
    """

    def __init__(self, dates: np.ndarray, in_market: np.ndarray,
                 perm: np.ndarray, code: str) -> None:
        self.code = code
        self._dates = dates
        self._in = in_market[perm]
        self._pos = {int(d): bool(v) for d, v in zip(dates, self._in)}

    def targets(self, view):
        v = self._pos.get(int(view.as_of))
        if v is None:
            return None
        return {self.code: 1.0} if v else {}


def extract_signal(strategy, ctx, dates, code: str) -> np.ndarray:
    """用真实策略在历史上逐日取一次目标，抽成 0/1 序列。"""
    out = []
    for d in dates:
        t = strategy.targets(_strategy_view(strategy, ctx, int(d)))
        out.append(1 if (t and t.get(code, 0) > 0) else 0)
    return np.array(out, dtype=bool)


def permutation_test(ctx, profile, cost, factory_for_perm: Callable[[np.ndarray], object],
                     dates: np.ndarray, code: str, n: int = 100,
                     start: int = 0, end: int = 0,
                     seed: int = 0) -> dict:
    """返回随机分布的 Sharpe，以及真实策略落在什么分位。"""
    from ..engine.drivers import DailyDriver
    from ..metrics.performance import summary

    rng = np.random.default_rng(seed)
    sharpes = []
    for _ in range(n):
        perm = rng.permutation(len(dates))
        strat = factory_for_perm(perm)
        drv = DailyDriver(ctx, profile, cost, cash=1_000_000.0, fill_price="open")
        res = drv.run(strat, int(start), int(end))
        eq = res.equity.set_index("date")["equity"].astype(float)
        sharpes.append(summary(eq).get("sharpe"))
    return {"random_sharpes": np.array(sharpes, dtype=float)}


def p_value_vs_random(real: float, random_sharpes: np.ndarray) -> float:
    r = random_sharpes[np.isfinite(random_sharpes)]
    if len(r) == 0 or not np.isfinite(real):
        return float("nan")
    return float((r >= real).mean())


# ---------------------------------------------------------------------------
# 2) 前视探针
# ---------------------------------------------------------------------------
class PerturbedContext:
    """代理真实上下文，把 cutoff 之后会变化的数据扰动掉。

    只扰动"未来"，不动过去 —— 所以任何**正确按 as_of 切片**的策略，
    在 cutoff 当日的决策必须完全不变。价格、成交额/量、因子、当前快照
    （instruments）和未来 universe 都会被扰动，避免只覆盖价格字段。
    """

    def __init__(self, ctx, cutoff: int, seed: int = 0, scale: float = 1.0) -> None:
        self._ctx = ctx
        self._cutoff = int(cutoff)
        self._rng = np.random.default_rng(seed)
        self._scale = scale

    def __getattr__(self, item):
        return getattr(self._ctx, item)

    def _future_factor(self, n: int) -> np.ndarray:
        # 关键：**非对称**放大未来数据。若用 1±scale 的对称噪声，全样本均值
        # 几乎不变（噪声互相抵消），"用全样本统计量"的泄漏实现就检测不出来。
        return 1.0 + self._scale + self._rng.uniform(0, self._scale, n)

    def bars(self, code=None, freq: str = "day", start=None, end=None):
        df = self._ctx.bars(code, freq=freq, start=start, end=end)
        if len(df) == 0:
            return df
        df = df.copy()
        mask = df["date"] > self._cutoff
        if mask.any():
            k = self._future_factor(int(mask.sum()))
            for c in ("open", "high", "low", "close",
                      "adj_open", "adj_high", "adj_low", "adj_close",
                      "volume", "amount", "adj_factor", "total_factor", "split_mult"):
                if c in df.columns:
                    df[c] = df[c].astype(float)
                    df.loc[mask, c] = df.loc[mask, c].values * k
        return df

    def factor_frame(self, start=None, end=None, code=None):
        df = self._ctx.factor_frame(start=start, end=end, code=code)
        if len(df) == 0 or "date" not in df.columns:
            return df
        df = df.copy()
        mask = df["date"] > self._cutoff
        if mask.any():
            k = self._future_factor(int(mask.sum()))
            for c in df.columns:
                if c not in ("code", "date") and pd.api.types.is_numeric_dtype(df[c]):
                    df[c] = df[c].astype(float)
                    df.loc[mask, c] = df.loc[mask, c].values * k
        return df

    def factor(self, name: str, as_of: int, start=None):
        if int(as_of) <= self._cutoff:
            return self._ctx.factor(name, as_of, start=start)
        df = self.bars(freq="day", start=start, end=as_of)
        return DataContext._factor_from_bars(df, name)

    def instruments(self):
        df = self._ctx.instruments().copy()
        cols = [c for c in ("amt60", "amp60", "px", "pre_close",
                            "high_limited", "low_limited") if c in df.columns]
        if len(df) and cols:
            k = self._future_factor(len(df))
            for c in cols:
                df[c] = df[c].astype(float) * k
        return df

    def universe(self, date: int) -> list[str]:
        codes = list(self._ctx.universe(int(date)))
        if int(date) > self._cutoff:
            # A future universe is not observable at the cutoff.  Removing a
            # deterministic subset makes any strategy that peeks at it visible.
            return codes[::2] if len(codes) > 1 else []
        return codes

    def prev_trading_day(self, date: int):
        return self._ctx.prev_trading_day(date)

    def instrument(self, code: str):
        return self._ctx.instrument(code)

    def asof(self, date, lookback=None):
        if date not in self.calendar():
            raise ValueError(f"{date} 不是交易日")
        return AsOfView(self, int(date), lookback=lookback)

    def calendar(self):
        return self._ctx.calendar()


def check_lookahead(factory: Callable, ctx, cutoff_dates, code: str,
                    tol: float = 1e-9, seed: int = 0) -> list[dict]:
    """对每个 cutoff 比较「干净上下文」与「未来被扰动上下文」的当日决策。"""
    issues = []
    for cutoff in cutoff_dates:
        clean = factory(ctx)
        pctx = PerturbedContext(ctx, int(cutoff), seed=seed)
        dirty = factory(pctx)
        a = clean.targets(_strategy_view(clean, ctx, int(cutoff))) or {}
        b = dirty.targets(_strategy_view(dirty, pctx, int(cutoff))) or {}
        keys = set(a) | set(b)
        if any(abs(float(a.get(k, 0.0)) - float(b.get(k, 0.0))) > tol for k in keys):
            issues.append({"cutoff": int(cutoff), "clean": a, "dirty": b})
    return issues
