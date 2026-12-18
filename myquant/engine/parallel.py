"""并行参数扫描。

为什么用 fork：策略工厂通常是闭包（捕获 ctx / 代码 / 区间），
spawn 模式无法传递。fork 后子进程直接继承父进程内存，无需序列化。
macOS 上 fork 有已知限制（与线程混用不安全），因此失败时自动退回串行。
"""
from __future__ import annotations

import multiprocessing as mp
import os
import warnings

_G: dict = {}


def _setup(ctx, profile, cost, factory, grid, start, end, cash, fill_price):
    _G.update(dict(ctx=ctx, profile=profile, cost=cost, factory=factory,
                   grid=grid, start=start, end=end, cash=cash,
                   fill_price=fill_price))


_BAR_CACHE: dict = {}


def _run_one(i: int) -> tuple[int, dict, dict]:
    from .drivers import DailyDriver
    from ..metrics.performance import summary

    p = _G["grid"][i]
    strat = _G["factory"](p)
    drv = DailyDriver(_G["ctx"], _G["profile"], _G["cost"],
                      cash=_G["cash"], fill_price=_G["fill_price"],
                      share_cache=_BAR_CACHE)
    res = drv.run(strat, _G["start"], _G["end"])
    eq = res.equity.set_index("date")["equity"].astype(float)
    m = summary(eq)
    m["turnover"] = res.turnover
    m["fees"] = res.fees
    return i, eq.pct_change().to_dict(), m


def scan_parallel(ctx, profile, cost, factory, grid: list[dict],
                  start: int, end: int, cash: float = 1_000_000.0,
                  fill_price: str = "open", workers: int | None = None):
    """返回 (returns Series list, metrics dict list)。失败时抛异常由调用方退回串行。"""
    workers = workers or max(1, (os.cpu_count() or 2))
    workers = min(workers, len(grid))
    if workers <= 1:
        raise RuntimeError("workers<=1，应走串行路径")

    _setup(ctx, profile, cost, factory, grid, start, end, cash, fill_price)
    ctx_mp = mp.get_context("fork")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        with ctx_mp.Pool(processes=workers) as pool:
            out = pool.map(_run_one, range(len(grid)), chunksize=1)
    out.sort(key=lambda x: x[0])
    return [o[1] for o in out], [o[2] for o in out]
