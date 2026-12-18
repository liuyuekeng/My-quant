"""标的筛选（自适应，可复用于所有策略族）。

为什么不能写死阈值
------------------
曾用「成交额≥5亿、振幅≥150bp、tick_bp≤5」三条硬门槛筛 ORB 标的，
结果把 **588000（科创50ETF）** 筛掉了 —— 它成交额 56.7 亿（池内最高）、
振幅 289bp（充裕），只因为 tick_bp=6.5 超过了一个拍脑袋定的 5。

这种写死阈值的筛法有三个毛病：
1. **不是经济判据**：6.5bp 到底能不能做，取决于策略能赚多少，而不是它是否大于 5
2. **歧视低价品种**：tick_bp = tick/price，价格越低越吃亏，与策略质量无关
3. **不可审计**：为什么被排除，没人记得

替代方案
--------
所有门槛从**策略自身的经济学**推导：

    机会（opportunity_bp） × 最低可接受捕获率 ≥ 成本（cost_bp） × 安全倍数

其中：
* `opportunity_bp` 由策略族声明（ORB 用日内振幅，日频策略用日收益波动）
* `cost_bp` = 佣金 + 2×tick_bp（往返，tick 由实际价格算出）
* `capture_floor` 是**研究假设**（"我只关心能捕获 20% 以上机会的品种"），
  它必须被显式声明、可审计，而不是隐藏在某个阈值里

流动性则按**真实下单金额**反推：订单必须能被 bar 成交额吸收，
而不是"成交额大于某个数"。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ScreenPolicy:
    """一次筛选的全部假设。改任何一个都必须记进实验记录。"""

    name: str
    capture_floor: float = 0.20      # 研究假设：最低可接受捕获率
    safety: float = 1.0              # 成本安全倍数
    min_trades: int = 300            # 统计功效下限
    trades_per_day: float = 0.5      # 策略频率（用于推算需要多少交易日）
    order_notional: float = 200_000  # 单笔目标名义金额
    participation: float = 0.10      # 参与率上限
    bar_share: float = 0.50          # 目标 bar 至少占日均 bar 成交额的比例
    bars_per_day: int = 48           # 5min 策略 48 根；日频策略应设为 1
    lookback_days: int = 250         # 估计机会/成本用的回看窗口
    min_days_required: int | None = None

    def required_days(self) -> int:
        if self.min_days_required is not None:
            return int(self.min_days_required)
        return int(np.ceil(self.min_trades / max(self.trades_per_day, 1e-9)))


@dataclass
class ScreenResult:
    table: pd.DataFrame
    policy: ScreenPolicy
    opportunity_name: str

    @property
    def selected(self) -> list[str]:
        t = self.table
        return list(t[t["passed"]]["code"])

    def explain(self, code: str) -> dict:
        row = self.table[self.table["code"] == code]
        if len(row) == 0:
            return {"code": code, "error": "不在候选集内"}
        return row.iloc[0].to_dict()


# ---------------------------------------------------------------------------
def _round_trip_cost_bp(tick_bp: float, commission_bp_per_side: float = 0.5) -> float:
    return 2 * commission_bp_per_side + 2 * tick_bp


def build_candidates(ctx, lookback_days: int = 250,
                     commission_bp_per_side: float = 0.5) -> pd.DataFrame:
    """从 factors_daily 取每个标的的机会与成本（不依赖任何阈值）。"""
    import pandas as pd  # 局部导入避免循环

    f = ctx.factor_frame()
    end = int(f["date"].max())
    start = int(f[f["date"] <= end]["date"].unique()[-lookback_days])
    f = f[f["date"] >= start]
    g = f.groupby("code").agg(
        opportunity_bp=("amp60", "median"),      # (high-low)/close 中位数
        tick_bp=("tick_bp", "median"),
        amt60=("amt60", "median"),
        n_days=("date", "nunique"),
    ).reset_index()
    g["opportunity_bp"] = g["opportunity_bp"] * 1e4
    g["cost_bp"] = _round_trip_cost_bp(g["tick_bp"], commission_bp_per_side)
    g["ratio"] = g["opportunity_bp"] / g["cost_bp"].replace(0, np.nan)
    return g


def screen(ctx, policy: ScreenPolicy,
           opportunity_col: str = "opportunity_bp",
           history_fn: Callable | None = None) -> ScreenResult:
    """执行筛选。返回带**逐条判定理由**的表。

    `history_fn(code) -> int|None` 可注入"该标的实际可用交易日数"；
    默认用 factors_daily 的覆盖天数（对 5min 策略偏乐观，需二次校验）。
    """
    cand = build_candidates(ctx, policy.lookback_days)
    need_days = policy.required_days()

    rows = []
    for r in cand.itertuples():
        ok_hist = getattr(r, "n_days", 0) >= min(need_days, policy.lookback_days)
        if history_fn is not None:
            real = history_fn(r.code)
            ok_hist = (real is not None and real >= need_days)

        # 经济判据：机会 × 捕获率 ≥ 成本 × 安全倍数
        need_opp = r.cost_bp * policy.safety / max(policy.capture_floor, 1e-9)
        ok_econ = bool(np.isfinite(need_opp) and getattr(r, opportunity_col) >= need_opp)

        # 流动性：单笔订单必须能被目标 bar 吸收
        bar_amt = r.amt60 / max(int(policy.bars_per_day), 1) * policy.bar_share
        ok_liq = bool(bar_amt * policy.participation >= policy.order_notional)

        reasons = []
        if not ok_hist:
            reasons.append(f"覆盖不足（需{need_days}天）")
        if not ok_econ:
            reasons.append(f"机会{getattr(r, opportunity_col):.0f}bp < 需要{need_opp:.0f}bp")
        if not ok_liq:
            reasons.append(f"bar额{bar_amt/1e4:.0f}万 × {policy.participation:.0%} < 订单{policy.order_notional/1e4:.0f}万")

        rows.append({
            "code": r.code, "opportunity_bp": getattr(r, opportunity_col),
            "cost_bp": r.cost_bp, "tick_bp": r.tick_bp, "ratio": r.ratio,
            "need_bp": need_opp, "amt60_yi": r.amt60 / 1e8,
            "bar_amount_wan": bar_amt / 1e4,
            "passed": ok_hist and ok_econ and ok_liq,
            "reason": "；".join(reasons) if reasons else "通过",
        })

    t = pd.DataFrame(rows).sort_values("ratio", ascending=False).reset_index(drop=True)
    return ScreenResult(table=t, policy=policy, opportunity_name=opportunity_col)


def refine_history(res: ScreenResult, ctx, min_days: int,
                   start: int = 20200101, end: int = 20991231,
                   freq: str = "min5") -> ScreenResult:
    """对**已通过经济筛选**的标的做真实历史覆盖校验。

    全量候选逐个查 5min 会慢到超时（几百只 × 每次读 parquet），
    所以只校验幸存者 —— 这一步的顺序很关键。
    """
    t = res.table.copy()
    checked = {}
    for i, r in t.iterrows():
        if not r["passed"]:
            continue
        code = r["code"]
        if code not in checked:
            d = ctx.bars(code, freq=freq, start=start, end=end)
            checked[code] = int((d.groupby("date").size() == 48).sum()) if len(d) else 0
        n = checked[code]
        if n < min_days:
            t.at[i, "passed"] = False
            t.at[i, "reason"] = f"5min 满 bar 天数 {n} < {min_days}"
        else:
            t.at[i, "reason"] = "通过"
    return ScreenResult(table=t, policy=res.policy,
                        opportunity_name=res.opportunity_name)


def report(res: ScreenResult, top: int = 20, watch: list[str] | None = None) -> str:
    """人类可读的筛选报告，含被排除标的的理由。"""
    t = res.table
    p = res.policy
    lines = [
        f"筛选策略: {p.name}",
        f"  捕获率假设 {p.capture_floor:.0%} | 安全倍数 {p.safety:g} | "
        f"订单 {p.order_notional:,.0f} 元 × {p.participation:.0%} 参与率",
        f"  统计下限 {p.min_trades} 笔 @ {p.trades_per_day:g} 笔/日 → 需 {p.required_days()} 个交易日",
        f"候选 {len(t)} 只，通过 {int(t['passed'].sum())} 只",
        "",
        f"{'code':11s} {'机会bp':>7s} {'成本bp':>7s} {'倍数':>6s} {'判定':>4s}  理由",
    ]
    for r in t.head(top).itertuples():
        lines.append(f"{r.code:11s} {r.opportunity_bp:>7.0f} {r.cost_bp:>7.1f} "
                     f"{r.ratio:>6.1f} {'✓' if r.passed else '✗':>4s}  {r.reason}")
    if watch:
        lines.append("\n关注标的：")
        for c in watch:
            r = t[t.code == c]
            if len(r) == 0:
                lines.append(f"  {c}: 无因子数据")
                continue
            r = r.iloc[0]
            lines.append(f"  {c}: 机会 {r.opportunity_bp:.0f}bp / 成本 {r.cost_bp:.1f}bp "
                         f"/ 倍数 {r.ratio:.1f} → {'通过' if r.passed else '排除：' + r.reason}")
    return "\n".join(lines)


def save(res: ScreenResult, path: str | None = None) -> str:
    """把筛选结果落盘，保证"当时为什么选这些标的"可追溯。"""
    import json
    import time
    from pathlib import Path

    if path is None:
        path = f"runs/screen_{res.policy.name}_{time.strftime('%Y%m%d-%H%M%S')}.parquet"
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    res.table.to_parquet(p, index=False)
    meta = p.with_suffix(".json")
    meta.write_text(json.dumps({**res.policy.__dict__,
                                "opportunity": res.opportunity_name,
                                "selected": res.selected}, ensure_ascii=False, indent=2))
    return str(p)
