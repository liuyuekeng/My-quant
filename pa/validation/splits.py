"""时间序列切分：Walk-Forward / Purged K-Fold / CPCV。

为什么普通 K-Fold 不行
----------------------
时间序列有顺序与自相关，随机切分会让"未来"进入训练集。
即使按时间切，测试块边界附近的样本仍与训练集高度相关 → 必须 purge + embargo。
"""
from __future__ import annotations

from itertools import combinations

import numpy as np


def walk_forward_splits(n: int, train: int, test: int, step: int | None = None,
                        expanding: bool = False) -> list[tuple[np.ndarray, np.ndarray]]:
    """滚动（或扩展）窗口。返回 [(train_idx, test_idx), ...]。"""
    if train <= 0 or test <= 0:
        raise ValueError("train/test 必须为正")
    step = step or test
    out = []
    start = 0
    while start + train + test <= n:
        tr = np.arange(0, start + train) if expanding else np.arange(start, start + train)
        te = np.arange(start + train, start + train + test)
        out.append((tr, te))
        start += step
    return out


def purged_kfold_splits(n: int, k: int = 5,
                        embargo: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Purged K-Fold：训练集剔除测试块及其两侧 embargo 区。"""
    if k < 2:
        raise ValueError("k 至少为 2")
    idx = np.arange(n)
    folds = np.array_split(idx, k)
    out = []
    for te in folds:
        lo, hi = int(te[0]), int(te[-1])
        mask = (idx < lo - embargo) | (idx > hi + embargo)
        out.append((idx[mask], te))
    return out


def cpcv_splits(n: int, n_groups: int = 6, k_test: int = 2,
                embargo: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """组合 Purged 交叉验证：任取 k_test 组作测试，其余作训练。

    产出的是**多条 OOS 路径**，而不是单点估计 —— 这是它比 Walk-Forward 强的地方。
    """
    if k_test < 1 or k_test >= n_groups:
        raise ValueError("需满足 1 ≤ k_test < n_groups")
    idx = np.arange(n)
    groups = np.array_split(idx, n_groups)
    out = []
    for combo in combinations(range(n_groups), k_test):
        te = np.concatenate([groups[g] for g in combo])
        mask = np.ones(n, dtype=bool)
        for g in combo:
            block = groups[g]
            lo, hi = int(block[0]), int(block[-1])
            mask[max(0, lo - embargo):min(n, hi + embargo + 1)] = False
        out.append((idx[mask], np.sort(te)))
    return out


def n_paths(n_groups: int, k_test: int) -> int:
    from math import comb
    return comb(n_groups, k_test)
