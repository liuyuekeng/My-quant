"""参数扫描：把 param_space 变成「收益矩阵」，喂给 PBO / 敏感性 / 随机化对照。

一次扫描产出三样东西：
  * returns_matrix —— T×N，PBO 的输入
  * metrics        —— 每个配置的绩效，挑最优用
  * grid           ——— 参数组合，画敏感性热力图用
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Callable

import numpy as np
import pandas as pd

from ..metrics.performance import summary


@dataclass
class ScanResult:
    returns: pd.DataFrame                  # index=date, columns=config_id
    metrics: pd.DataFrame                  # index=config_id
    grid: list[dict]
    equities: dict[str, pd.Series] = field(default_factory=dict)

    @property
    def n_configs(self) -> int:
        return len(self.grid)

    def best(self, key: str = "sharpe") -> dict:
        if key not in self.metrics.columns:
            raise KeyError(f"没有指标 {key}")
        cid = self.metrics[key].astype(float).idxmax()
        rec = self.grid[int(cid.split("_")[1])].copy()
        rec["_id"] = cid
        rec.update({k: float(self.metrics.loc[cid, k]) for k in self.metrics.columns})
        return rec


def expand_grid(grid: dict[str, list],
                invalid: Callable[[dict], bool] | None = None) -> list[dict]:
    """展开参数网格。`invalid` 用于剔除退化组合（如 fast ≥ slow）。

    退化组合会产生"永不交易"的结果，Sharpe 为 NaN，而 NaN 会顺着
    PBO / DSR 一路传播，把整轮扫描的结论搞脏。
    """
    keys = list(grid)
    combos = [dict(zip(keys, vals)) for vals in product(*(grid[k] for k in keys))]
    return [c for c in combos if not (invalid and invalid(c))]


class Scanner:
    def __init__(self, ctx, profile, cost, cash: float = 1_000_000.0,
                 fill_price: str = "open") -> None:
        self.ctx = ctx
        self.profile = profile
        self.cost = cost
        self.cash = cash
        self.fill_price = fill_price

    def scan(self, factory: Callable[[dict], object], grid: dict[str, list],
             start: int, end: int, keep_equity: bool = False,
             workers: int = 1,
             invalid: Callable[[dict], bool] | None = None) -> ScanResult:
        combos = expand_grid(grid, invalid)
        if workers and workers > 1 and len(combos) > 1:
            try:
                return self._scan_parallel(factory, combos, start, end, workers)
            except Exception:
                pass          # fork 不可用则退回串行
        return self._scan_serial(factory, combos, start, end, keep_equity)

    def _scan_parallel(self, factory, combos, start, end, workers) -> "ScanResult":
        from .parallel import scan_parallel

        rets, rows = scan_parallel(self.ctx, self.profile, self.cost, factory,
                                   combos, start, end, self.cash, self.fill_price,
                                   workers)
        R = pd.DataFrame({f"cfg_{i}": pd.Series(d) for i, d in enumerate(rets)})
        R = R.dropna(how="all")          # 与串行口径一致：去掉首行全 NaN
        M = pd.DataFrame({f"cfg_{i}": m for i, m in enumerate(rows)}).T
        return ScanResult(returns=R, metrics=M, grid=combos)

    def _scan_serial(self, factory, combos, grid_start_end=None, end=0,
                     keep_equity=False) -> "ScanResult":
        return self._scan_serial_impl(factory, combos, grid_start_end, end, keep_equity)

    def _scan_serial_impl(self, factory, combos, start, end, keep_equity: bool = False) -> "ScanResult":
        from .drivers import DailyDriver

        cache: dict = {}          # 同进程内复用行情
        rets: dict[str, pd.Series] = {}
        rows: dict[str, dict] = {}
        eqs: dict[str, pd.Series] = {}

        for i, params in enumerate(combos):
            cid = f"cfg_{i}"
            strat = factory(params)
            drv = DailyDriver(self.ctx, self.profile, self.cost,
                              cash=self.cash, fill_price=self.fill_price,
                              share_cache=cache)
            res = drv.run(strat, start, end)
            eq = res.equity.set_index("date")["equity"].astype(float)
            eqs[cid] = eq
            rets[cid] = eq.pct_change()
            m = summary(eq)
            m["turnover"] = res.turnover
            m["fees"] = res.fees
            rows[cid] = m

        R = pd.DataFrame(rets).dropna(how="all")
        M = pd.DataFrame(rows).T
        return ScanResult(returns=R, metrics=M, grid=combos,
                          equities=eqs if keep_equity else {})


def sensitivity_table(metrics: pd.DataFrame, grid: list[dict],
                      x: str, y: str, key: str = "sharpe") -> pd.DataFrame:
    """把扫描结果摊成二维表，用于看"高原还是尖峰"。"""
    df = metrics.copy()
    df["_i"] = range(len(df))
    df[x] = [g[x] for g in grid]
    df[y] = [g[y] for g in grid]
    return df.pivot_table(index=y, columns=x, values=key)


def peak_fragility(tab: pd.DataFrame) -> float:
    """最优点相对邻域的孤立程度，0 = 高原，1 = 孤峰。

    不能用「最优 / 邻域均值」：Sharpe 可以为负，比值会翻转甚至除零。
    改用**归一化落差**：(最优 − 邻域中位数) / 全表极差。
    """
    a = tab.to_numpy(dtype=float)
    if a.size < 4:
        return float("nan")
    finite = a[np.isfinite(a)]
    if finite.size < 4:
        return float("nan")
    rng = float(finite.max() - finite.min())
    if rng <= 0:
        return 0.0
    i, j = divmod(int(np.nanargmax(a)), a.shape[1])
    best = a[i, j]
    nb = []
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            ii, jj = i + di, j + dj
            if 0 <= ii < a.shape[0] and 0 <= jj < a.shape[1] and np.isfinite(a[ii, jj]):
                nb.append(a[ii, jj])
    if not nb:
        return float("nan")
    return float((best - float(np.median(nb))) / rng)
