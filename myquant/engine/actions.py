"""公司行为表：从 nav_adj 派生「哪天发生了什么」。

为什么必须从事件重建，而不是直接用 total_factor
--------------------------------------------
账本要记真实的份额和现金：
  * 拆分 → 份额 × 比例（估值时才不会假跌）
  * 分红 → 现金入账（估值时才不会假跌）
若只拿一个累计因子去乘价格，等于同时套用"价格已复权"和"份额未变"两种口径，
分红会被重复计算。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..data.store import DataPaths, default_paths

Kind = str  # "split" | "dividend"


def load_actions(calendar: list[int] | None = None,
                 paths: DataPaths | None = None) -> dict[str, dict[int, list[tuple[Kind, float, float]]]]:
    """返回 {code: {date: [(kind, ratio, cash_per_share), ...]}}。

    `paths` should be the data root/snapshot owned by the running context; the
    fallback is only for standalone callers that have no DataContext.
    """
    f = (paths or default_paths()).nav_adj
    if not f.exists():
        return {}
    nav = pd.read_parquet(f)
    cal = sorted(calendar) if calendar else None
    next_td = {}
    if cal:
        next_td = {d: cal[i + 1] for i, d in enumerate(cal[:-1])}

    # 向量化：1.6 万行逐行循环会慢到分钟级
    nav = nav.sort_values(["code", "date"])
    grp = nav.groupby("code", sort=False)
    nav["f_prev"] = grp["nav_adj"].shift()
    nav["acc_prev"] = grp["accum_dist"].shift()
    chg = nav[nav["f_prev"].notna() & (nav["nav_adj"] != nav["f_prev"])].copy()
    chg["d_acc"] = chg["accum_dist"].fillna(0.0) - chg["acc_prev"].fillna(0.0)

    out: dict[str, dict[int, list]] = {}

    # 现金分红：与 NAV 同日生效
    div = chg[chg["d_acc"] > 0]
    for code, d, cash in zip(div["code"], div["date"], div["d_acc"]):
        out.setdefault(str(code), {}).setdefault(int(d), []).append(
            ("dividend", 1.0, float(cash)))

    # 份额折算：次日生效
    sp = chg[chg["d_acc"] <= 0]
    ratio = (sp["nav_adj"] / sp["f_prev"]).to_numpy()
    for code, d, r in zip(sp["code"], sp["date"], ratio):
        eff = int(next_td.get(int(d), int(d))) if next_td else int(d)
        out.setdefault(str(code), {}).setdefault(eff, []).append(("split", float(r), 0.0))
    return out
