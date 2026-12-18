"""多策略组合（F8.1）。

组合的意义不在于"更高收益"，而在于**在同等收益下降低波动**。
如果两个策略相关系数 0.9，把它们组合起来几乎不会改善 —— 先做相关性筛除。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def equal_weights(returns: pd.DataFrame) -> pd.Series:
    n = returns.shape[1]
    return pd.Series(1.0 / n, index=returns.columns)


def inverse_vol_weights(returns: pd.DataFrame, cap: float = 1.0) -> pd.Series:
    vol = returns.std(ddof=1)
    vol = vol.replace(0, np.nan)
    w = (1.0 / vol).dropna()
    if w.empty:
        return equal_weights(returns)
    w = w / w.sum()
    return w.clip(upper=cap) / w.clip(upper=cap).sum()


def erc_weights(returns: pd.DataFrame, iters: int = 500, tol: float = 1e-8) -> pd.Series:
    """等风险贡献（简化迭代法）：让每个策略对组合波动的贡献相等。"""
    cov = returns.cov().to_numpy()
    n = cov.shape[0]
    w = np.full(n, 1.0 / n)
    target = 1.0 / n
    for _ in range(iters):
        port_var = float(w @ cov @ w)
        if port_var <= 0:
            break
        mrc = cov @ w                       # 边际风险贡献
        rc = w * mrc / np.sqrt(port_var)    # 风险贡献
        rc = rc / rc.sum()
        w_new = w * (target / np.clip(rc, 1e-12, None)) ** 0.5
        w_new = np.clip(w_new, 1e-8, None)
        w_new = w_new / w_new.sum()
        if np.max(np.abs(w_new - w)) < tol:
            w = w_new
            break
        w = w_new
    return pd.Series(w, index=returns.columns)


def correlation_filter(returns: pd.DataFrame, max_corr: float = 0.8,
                       score: pd.Series | None = None) -> list[str]:
    """贪心去冗余：按质量从高到低保留，与已选相关系数超阈值的剔除。"""
    if returns.shape[1] <= 1:
        return list(returns.columns)
    corr = returns.corr().abs()
    order = (score.reindex(returns.columns).fillna(-np.inf).sort_values(ascending=False)
             if score is not None else pd.Series(1.0, index=returns.columns))
    kept: list[str] = []
    for c in order.index:
        if all(corr.loc[c, k] < max_corr for k in kept):
            kept.append(c)
    return kept


def portfolio_returns(returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    w = weights.reindex(returns.columns).fillna(0.0)
    if w.sum() == 0:
        raise ValueError("权重全为零")
    return (returns * w).sum(axis=1) / w.sum()


def diversification_ratio(returns: pd.DataFrame, weights: pd.Series) -> float:
    """分散化比率 = Σ wᵢσᵢ / σ_组合。>1 说明分散化有效。"""
    w = weights.reindex(returns.columns).fillna(0.0)
    w = w / w.sum()
    vol = returns.std(ddof=1)
    num = float((w * vol).sum())
    port = portfolio_returns(returns, w).std(ddof=1)
    return float(num / port) if port > 0 else float("nan")
