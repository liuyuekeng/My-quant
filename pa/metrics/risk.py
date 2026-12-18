"""止损滑点统计（D16 配套）。

止损信号在 t 日收盘触发、t+1 成交，所以成交价几乎不可能等于触发价。
这个偏差必须被度量，否则会误以为"止损能做到触发价"。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def stop_slippage(records, fills: pd.DataFrame, tick: float = 0.001) -> dict:
    """records: [StopRecord]；fills: 含 code/date/price/side 的成交表。

    滑点 = |实际成交价 − 触发价| / 触发价，按**不利方向**计。
    """
    if not records or fills is None or len(fills) == 0:
        return {"n": 0, "mean_bp": float("nan"), "p95_bp": float("nan"),
                "over_1tick_ratio": float("nan"), "worst_bp": float("nan")}

    rows = []
    for rec in records:
        cand = fills[(fills["code"] == rec.code) & (fills["date"] > rec.signal_date)]
        if len(cand) == 0:
            continue
        f = cand.sort_values("date").iloc[0]
        px = float(f["price"])
        if rec.trigger_px <= 0:
            continue
        slip = (rec.trigger_px - px) / rec.trigger_px     # 卖出止损：价格越低越不利
        rows.append({"code": rec.code, "signal_date": rec.signal_date,
                     "fill_date": int(f["date"]), "trigger_px": rec.trigger_px,
                     "fill_px": px, "slip_bp": slip * 1e4,
                     "tick_bp": tick / rec.trigger_px * 1e4,
                     "reason": rec.reason})
    if not rows:
        return {"n": 0, "mean_bp": float("nan"), "p95_bp": float("nan"),
                "over_1tick_ratio": float("nan"), "worst_bp": float("nan")}
    d = pd.DataFrame(rows)
    return {
        "n": int(len(d)),
        "mean_bp": float(d["slip_bp"].mean()),
        "p95_bp": float(d["slip_bp"].quantile(0.95)),
        "worst_bp": float(d["slip_bp"].max()),
        "over_1tick_ratio": float((d["slip_bp"] > d["tick_bp"]).mean()),
        "detail": d,
    }
