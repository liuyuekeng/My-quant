"""日内专项检验（D11 / M5-7）。

三条判死规则
------------
1. **成本压力**：成本 ×2 后仍 > 0；×3 后不劣于 −1%/年
2. **beta 泄漏**：`t_pnl` 与当日标的收益、隔夜跳空的相关性不显著
   —— 否则所谓"日内 T 超额"其实是方向性暴露的伪装
3. **捕获率红线**：`λ_hat > 50%` 直接红牌（现实不存在）
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import pearsonr


def cost_stress(run_once, multipliers=(1.0, 2.0, 3.0)) -> pd.DataFrame:
    """`run_once(mult)` 返回 (t_pnl_total, fees_total)；此处只做汇总。"""
    rows = []
    for m in multipliers:
        pnl, fees = run_once(m)
        rows.append({"cost_mult": m, "t_pnl": float(pnl), "fees": float(fees)})
    return pd.DataFrame(rows)


def cost_verdict(stress: pd.DataFrame, base_value: float, days: int) -> dict:
    """按 D11 第 4 条判定成本韧性。"""
    ann = {float(r.cost_mult): float(r.t_pnl) / base_value * 252.0 / max(days, 1)
           for r in stress.itertuples()}
    two = ann.get(2.0, float("nan"))
    three = ann.get(3.0, float("nan"))
    return {
        "ann_return_by_mult": ann,
        "passes_times2": bool(np.isfinite(two) and two > 0),
        "passes_times3": bool(np.isfinite(three) and three >= -0.01),
        "verdict": "pass" if (np.isfinite(two) and two > 0
                              and np.isfinite(three) and three >= -0.01) else "fail",
    }


def beta_leakage(t_pnl: pd.Series, day_ret: pd.Series,
                 overnight_gap: pd.Series | None = None,
                 benchmark_ret: pd.Series | None = None,
                 alpha: float = 0.05) -> dict:
    """T 账本收益与各种方向性收益的相关性。

    若显著相关，说明这个"T alpha"其实是 beta 的变形 —— D12 的前提不成立。
    """
    idx = t_pnl.index.intersection(day_ret.index)
    y = pd.Series(t_pnl.reindex(idx)).astype(float)
    x = pd.Series(day_ret.reindex(idx)).astype(float)
    ok = x.notna() & y.notna()
    x, y = x[ok], y[ok]
    if len(x) < 30 or x.std() == 0 or y.std() == 0:
        return {"n": int(len(x)), "corr_same_day": float("nan"), "p_same_day": float("nan"),
                "leak": False, "verdict": "样本不足或零波动"}

    def _corr(series):
        if series is None:
            return float("nan"), float("nan")
        a = pd.Series(series).reindex(x.index).astype(float)
        m = a.notna() & y.notna()
        if m.sum() < 30 or a[m].std() == 0:
            return float("nan"), float("nan")
        r, p = pearsonr(a[m], y[m])
        return float(r), float(p)

    c1, p1 = _corr(x)
    c2, p2 = _corr(overnight_gap)
    c3, p3 = _corr(benchmark_ret)
    leak = (p1 < alpha) or (np.isfinite(p2) and p2 < alpha) or (np.isfinite(p3) and p3 < alpha)
    return {
        "n": int(len(x)),
        "corr_same_day": c1, "p_same_day": p1,
        "corr_overnight": c2, "p_overnight": p2,
        "corr_benchmark": c3, "p_benchmark": p3,
        "leak": bool(leak),
        "verdict": "非纯 T（存在方向性暴露）" if leak else "纯 T",
    }


def capture_gate(lambda_hat: float, redline: float = 0.50) -> dict:
    ok = np.isfinite(lambda_hat) and lambda_hat <= redline
    return {"capture": float(lambda_hat), "redline": redline,
            "verdict": "pass" if ok else "red_card",
            "reason": "" if ok else f"捕获率 {lambda_hat:.1%} 超过 {redline:.0%}，现实不存在"}


def daily_gate(result) -> dict:
    """D11 第 1/2 条：按笔 t 值 + 盈利笔平均幅度。"""
    from ..metrics.intraday import t_round_trips

    trips = t_round_trips(result.trades)
    if len(trips) < 2:
        return {"n_trips": int(len(trips)), "t_stat": float("nan"), "verdict": "insufficient"}
    net = trips["net"].to_numpy(dtype=float)
    sd = float(np.std(net, ddof=1))
    t_stat = float(np.mean(net) / (sd / np.sqrt(len(net)))) if sd > 0 else float("nan")
    wins = net[net > 0]
    return {
        "n_trips": int(len(net)),
        "t_stat": t_stat,
        "avg_win": float(wins.mean()) if len(wins) else float("nan"),
        "passes_t2": bool(np.isfinite(t_stat) and t_stat >= 2.0),
        "verdict": "pass" if (np.isfinite(t_stat) and t_stat >= 2.0) else "fail",
    }
