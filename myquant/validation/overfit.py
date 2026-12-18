"""抗过拟合的统计检验。

参考
----
* PSR / DSR / MinTRL：Bailey & López de Prado (2012, 2014)
* PBO（CSCV）：Bailey, Borwein, López de Prado & Zhu (2016)

核心思想：**Sharpe 高不一定代表有 alpha**。尝试次数越多、收益分布越偏斜厚尾，
同样的 Sharpe 就越可能是噪声。这些指标把"试了多少次"折价进去。
"""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import norm

EULER = 0.5772156649015329


def _moments(r: np.ndarray) -> tuple[float, float, float, float]:
    n = len(r)
    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1)) if n > 1 else 0.0
    sr = mu / sd if sd > 0 else 0.0
    if n > 2 and sd > 0:
        z = (r - mu) / sd
        skew = float(np.mean(z ** 3))
        kurt = float(np.mean(z ** 4))
    else:
        skew, kurt = 0.0, 3.0
    return sr, skew, kurt, n


def probabilistic_sharpe(returns, benchmark_sr: float = 0.0) -> float:
    """PSR：观测 Sharpe 大于基准 SR* 的概率（0~1）。收益按逐期、未年化。"""
    r = np.asarray(returns, dtype=float)
    sr, skew, kurt, n = _moments(r)
    if n < 3:
        return float("nan")
    denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2
    if denom <= 0:
        return float("nan")
    z = (sr - benchmark_sr) * math.sqrt(n - 1) / math.sqrt(denom)
    return float(norm.cdf(z))


def deflated_sharpe(returns, n_trials: int, sr_variance: float | None = None) -> float:
    """DSR：在尝试了 n_trials 次之后，观测 Sharpe 仍显著的概率。

    `sr_variance` 是各次试验 Sharpe 的方差；未知时用 (1/(n-1)) 的保守近似。
    返回 <0.95 通常应判死；返回 <0 表示"还不如什么都不做"。
    """
    r = np.asarray(returns, dtype=float)
    sr, skew, kurt, n = _moments(r)
    if n < 3 or n_trials < 1:
        return float("nan")
    var = sr_variance if sr_variance and sr_variance > 0 else 1.0 / max(n - 1, 1)

    # 期望最大 Sharpe（在 n_trials 次独立试验下）
    q1 = norm.ppf(1.0 - 1.0 / n_trials) if n_trials > 1 else 0.0
    q2 = norm.ppf(1.0 - 1.0 / (n_trials * math.e)) if n_trials > 1 else 0.0
    sr0 = math.sqrt(var) * ((1 - EULER) * q1 + EULER * q2)
    return probabilistic_sharpe(r, benchmark_sr=sr0)


def min_track_record_length(returns, benchmark_sr: float = 0.0,
                            confidence: float = 0.95) -> float:
    """MinTRL：要把 Sharpe 显著高于基准，至少要多少期样本。"""
    r = np.asarray(returns, dtype=float)
    sr, skew, kurt, n = _moments(r)
    if n < 3 or sr <= benchmark_sr:
        return float("inf")
    denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2
    if denom <= 0:
        return float("inf")
    z = norm.ppf(confidence)
    return float(1.0 + denom * (z / (sr - benchmark_sr)) ** 2)


def _sharpe(r: np.ndarray) -> float:
    sd = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
    return float(np.mean(r) / sd) if sd > 0 else -np.inf


def probability_of_backtest_overfitting(returns_matrix, n_blocks: int = 16,
                                        max_combos: int = 2000,
                                        seed: int = 0) -> dict:
    """PBO / CSCV。

    `returns_matrix`: shape (T, N)，每列一个参数组合的逐期收益。

    做法：把时间轴切成 S 个等长块，任取一半作 IS、另一半作 OOS；
    每组合里选出 IS 最优，看它在 OOS 的排名。若经常落到中位数以下，
    说明"选出来的最优"是噪声 → PBO 高。
    """
    R = np.asarray(returns_matrix, dtype=float)
    if R.ndim != 2 or R.shape[1] < 2:
        raise ValueError("需要 (T, N) 且 N ≥ 2 的收益矩阵")
    T, N = R.shape
    S = n_blocks if n_blocks % 2 == 0 else n_blocks - 1
    S = min(S, T // 10 * 2) if T >= 20 else 2
    if S < 2:
        raise ValueError("样本太短，无法切块")
    size = T // S
    blocks = [R[i * size:(i + 1) * size] for i in range(S)]

    idx = list(range(S))
    splits = list(combinations(idx, S // 2))
    if len(splits) > max_combos:
        rng = np.random.default_rng(seed)
        pick = rng.choice(len(splits), size=max_combos, replace=False)
        splits = [splits[i] for i in pick]

    lambdas = []
    for is_idx in splits:
        oos_idx = [i for i in idx if i not in is_idx]
        is_r = np.concatenate([blocks[i] for i in is_idx], axis=0)
        oos_r = np.concatenate([blocks[i] for i in oos_idx], axis=0)
        is_metric = np.array([_sharpe(is_r[:, j]) for j in range(N)])
        oos_metric = np.array([_sharpe(oos_r[:, j]) for j in range(N)])
        best = int(np.argmax(is_metric))
        rank = int((oos_metric < oos_metric[best]).sum()) + 1     # 1..N
        omega = rank / (N + 1)
        omega = min(max(omega, 1e-6), 1 - 1e-6)
        lambdas.append(math.log(omega / (1 - omega)))

    lam = np.array(lambdas)
    pbo = float((lam <= 0).mean())
    return {"pbo": pbo, "n_splits": len(splits), "n_configs": N,
            "median_logit": float(np.median(lam))}


def bh_fdr(pvalues, alpha: float = 0.05) -> dict:
    """Benjamini-Hochberg FDR：多重检验下控制假发现比例。"""
    p = np.asarray(pvalues, dtype=float)
    n = len(p)
    if n == 0:
        return {"reject": [], "threshold": float("nan")}
    order = np.argsort(p)
    ranked = p[order]
    crit = alpha * (np.arange(1, n + 1) / n)
    passed = ranked <= crit
    k = int(np.max(np.where(passed)[0]) + 1) if passed.any() else 0
    reject = order[:k].tolist()
    return {"reject": reject, "k": k, "threshold": float(ranked[k - 1]) if k else float("nan")}
