"""显著性：Newey-West t 值与多重检验（White RC / Hansen SPA）。

为什么需要
----------
* 收益常有一阶自相关 → 普通 t 检验的方差不一致，会**高估**显著性
* 同时比较 N 个策略、挑最好的那个 → 多重检验问题，必须校正
  （BH-FDR 控制假发现率，White RC / SPA 直接检验"最好的那个是否真的更好"）
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm


def newey_west_tstat(returns, lags: int | None = None) -> dict:
    """HAC（Newey-West）校正后的 t 统计量与 p 值。"""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 10:
        return {"n": n, "t": float("nan"), "p": float("nan"), "lags": 0}
    L = lags if lags is not None else int(math.floor(4 * (n / 100) ** (2 / 9)))
    L = max(0, min(L, n - 2))

    mu = float(r.mean())
    e = r - mu
    gamma0 = float(np.dot(e, e) / n)
    var = gamma0
    for l in range(1, L + 1):
        w = 1.0 - l / (L + 1.0)
        gl = float(np.dot(e[l:], e[:-l]) / n)
        var += 2.0 * w * gl
    var = max(var, 1e-18)
    se = math.sqrt(var / n)
    t = mu / se if se > 0 else float("nan")
    p = float(2 * (1 - norm.cdf(abs(t)))) if np.isfinite(t) else float("nan")
    return {"n": n, "mean": mu, "se_nw": se, "t": t, "p": p, "lags": L}


def _stationary_bootstrap_idx(n: int, rng: np.random.Generator, avg_block: int = 10):
    """平稳 bootstrap 索引：保留一定的时间结构，不像 iid 那样破坏自相关。"""
    p = 1.0 / max(avg_block, 1)
    idx = np.empty(n, dtype=int)
    cur = rng.integers(0, n)
    for i in range(n):
        if rng.random() < p:
            cur = rng.integers(0, n)
        idx[i] = cur
        cur = (cur + 1) % n
    return idx


def white_reality_check(returns_matrix, n_boot: int = 1000, avg_block: int = 10,
                        seed: int = 0) -> dict:
    """White's Reality Check：H0 = 所有策略的期望收益都不超过基准（默认 0）。

    p 值小 → 拒绝 H0 → "至少有一个策略真的有正期望"。
    """
    R = np.asarray(returns_matrix, dtype=float)
    if R.ndim != 2 or R.shape[1] < 1:
        raise ValueError("需要 (T, N) 矩阵")
    R = np.where(np.isfinite(R), R, 0.0)
    T, N = R.shape
    rng = np.random.default_rng(seed)

    means = R.mean(axis=0)
    v_obs = float(np.max(means))
    centered = R - means                      # 去均值 → 生成 H0 下的分布

    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = _stationary_bootstrap_idx(T, rng, avg_block)
        boot[b] = float(np.max(centered[idx].mean(axis=0)))
    p = float((boot >= v_obs).mean())
    return {"v_stat": v_obs, "p_value": p, "n_boot": n_boot, "n_strategies": N}


def spa_test(returns_matrix, benchmark: float = 0.0, n_boot: int = 1000,
             avg_block: int = 10, seed: int = 0) -> dict:
    """Hansen SPA：对「最好的策略优于基准」做单边检验，比 White RC 更有功效。

    做法：把每个策略标准化（学生化），再用 bootstrap 的 max 分布比较。
    """
    R = np.asarray(returns_matrix, dtype=float)
    R = np.where(np.isfinite(R), R, 0.0)
    T, N = R.shape
    if T < 30 or N < 1:
        return {"p_value": float("nan"), "best": float("nan"), "n_strategies": N}

    mu = R.mean(axis=0) - benchmark
    sd = R.std(axis=0, ddof=1)
    sd = np.where(sd > 0, sd, np.inf)
    t_obs = float(np.max(np.sqrt(T) * mu / sd))

    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = _stationary_bootstrap_idx(T, rng, avg_block)
        m = R[idx].mean(axis=0) - mu - benchmark
        boot[b] = float(np.max(np.sqrt(T) * m / sd))
    p = float((boot >= t_obs).mean())
    return {"t_stat": t_obs, "p_value": p, "n_boot": n_boot, "n_strategies": N}
