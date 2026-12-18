"""绩效指标。全部基于收益序列或权益曲线，无外部依赖。

约定
----
* 输入 `returns` 为**逐期简单收益**（不是对数收益）
* `periods_per_year` 日频 252；5min 若按 bar 计算需传入对应年化因子
* 权益曲线传 `equity` 的函数自己内部转收益，避免口径混用
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

PPY = 252


def to_returns(equity: pd.Series) -> pd.Series:
    e = pd.Series(equity).astype(float)
    return e.pct_change().dropna()


def ann_return(returns: pd.Series, ppy: int = PPY) -> float:
    r = pd.Series(returns).dropna()
    if len(r) == 0:
        return float("nan")
    return float(r.mean() * ppy)


def cagr(equity: pd.Series, ppy: int = PPY) -> float:
    e = pd.Series(equity).astype(float).dropna()
    if len(e) < 2 or e.iloc[0] <= 0:
        return float("nan")
    years = (len(e) - 1) / ppy
    if years <= 0:
        return float("nan")
    return float((e.iloc[-1] / e.iloc[0]) ** (1 / years) - 1)


def ann_vol(returns: pd.Series, ppy: int = PPY) -> float:
    r = pd.Series(returns).dropna()
    if len(r) < 2:
        return float("nan")
    return float(r.std(ddof=1) * math.sqrt(ppy))


def sharpe(returns: pd.Series, rf: float = 0.0, ppy: int = PPY) -> float:
    r = pd.Series(returns).dropna()
    if len(r) < 2:
        return float("nan")
    excess = r - rf / ppy
    sd = excess.std(ddof=1)
    # 常量序列的 std 是浮点残差（~1e-19），用阈值而不是 ==0
    if not np.isfinite(sd) or sd <= 1e-12:
        return float("nan")
    return float(excess.mean() / sd * math.sqrt(ppy))


def downside_vol(returns: pd.Series, mar: float = 0.0, ppy: int = PPY) -> float:
    r = pd.Series(returns).dropna()
    if len(r) < 2:
        return float("nan")
    d = np.minimum(r - mar / ppy, 0.0)
    return float(math.sqrt((d ** 2).mean()) * math.sqrt(ppy))


def sortino(returns: pd.Series, mar: float = 0.0, ppy: int = PPY) -> float:
    r = pd.Series(returns).dropna()
    dv = downside_vol(r, mar, ppy)
    if not np.isfinite(dv) or dv <= 1e-12:
        return float("nan")
    return float((r.mean() * ppy - mar) / dv)


def drawdown_series(equity: pd.Series) -> pd.Series:
    e = pd.Series(equity).astype(float)
    peak = e.cummax()
    return e / peak - 1.0


def max_drawdown(equity: pd.Series) -> float:
    dd = drawdown_series(equity)
    return float(dd.min()) if len(dd) else float("nan")


def max_drawdown_duration(equity: pd.Series) -> int:
    """最长回撤持续期（周期数）。"""
    dd = drawdown_series(equity)
    best = cur = 0
    for v in dd:
        cur = cur + 1 if v < 0 else 0
        best = max(best, cur)
    return int(best)


def calmar(equity: pd.Series, ppy: int = PPY) -> float:
    mdd = max_drawdown(equity)
    if not mdd or mdd == 0:
        return float("nan")
    return float(cagr(equity, ppy) / abs(mdd))


def ulcer(equity: pd.Series) -> float:
    dd = drawdown_series(equity)
    return float(math.sqrt((dd ** 2).mean())) if len(dd) else float("nan")


def var_cvar(returns: pd.Series, level: float = 0.95) -> tuple[float, float]:
    r = pd.Series(returns).dropna()
    if len(r) < 20:
        return float("nan"), float("nan")
    q = r.quantile(1 - level)
    tail = r[r <= q]
    return float(q), float(tail.mean()) if len(tail) else float("nan")


def summary(equity: pd.Series, ppy: int = PPY) -> dict[str, float]:
    r = to_returns(equity)
    var95, cvar95 = var_cvar(r, 0.95)
    return {
        "cagr": cagr(equity, ppy),
        "ann_return": ann_return(r, ppy),
        "ann_vol": ann_vol(r, ppy),
        "sharpe": sharpe(r, 0.0, ppy),
        "sortino": sortino(r, 0.0, ppy),
        "calmar": calmar(equity, ppy),
        "max_drawdown": max_drawdown(equity),
        "mdd_duration": float(max_drawdown_duration(equity)),
        "ulcer": ulcer(equity),
        "var95": var95,
        "cvar95": cvar95,
    }
