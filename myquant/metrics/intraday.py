"""日内专用指标（F5.9 / M5-5）。

与日频的区别
------------
* 日内 T 是**先卖后买**（短仓），配对方向与做多相反
* 事件稀疏：大量日子无交易，按日统计会被 0 稀释 → 主指标按笔
* 敞口曲线与分时段 PnL 是判断"是不是只靠开盘那几分钟"的关键
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def t_round_trips(trades: pd.DataFrame) -> pd.DataFrame:
    """把「先卖后买」配成一笔笔 T。也兼容先买后卖（正 T）。"""
    cols = ["entry_ts", "exit_ts", "qty", "side", "entry_px", "exit_px",
            "gross", "fee", "net", "mfe", "mae"]
    if trades is None or len(trades) == 0:
        return pd.DataFrame(columns=cols)

    tr = trades.sort_values("ts").reset_index(drop=True)
    open_lots: list[dict] = []
    out: list[dict] = []

    for _, r in tr.iterrows():
        qty = int(r["qty"])
        px = float(r["price"])
        fee = float(r["fee"])
        # 若与已有未平仓方向相反则平仓，否则开新仓
        if open_lots and open_lots[0]["side"] != r["side"]:
            left = qty
            while left > 0 and open_lots:
                lot = open_lots[0]
                take = min(lot["qty"], left)
                sign = -1 if lot["side"] == "sell" else 1
                gross = sign * (px - lot["px"]) * take
                out.append({
                    "entry_ts": lot["ts"], "exit_ts": r["ts"], "qty": take,
                    "side": lot["side"], "entry_px": lot["px"], "exit_px": px,
                    "gross": gross,
                    "fee": take * (lot["fee_per"] + fee / qty if qty else 0.0),
                })
                lot["qty"] -= take
                left -= take
                if lot["qty"] == 0:
                    open_lots.pop(0)
        else:
            open_lots.append({"ts": r["ts"], "qty": qty, "px": px, "side": r["side"],
                              "fee_per": fee / qty if qty else 0.0})

    if not out:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(out)
    df["net"] = df["gross"] - df["fee"]
    df["mfe"] = np.nan
    df["mae"] = np.nan
    return df[cols]


def excursions(trips: pd.DataFrame, bars: pd.DataFrame) -> pd.DataFrame:
    """给每笔 T 补上 MFE / MAE（相对入场价，bp）。

    短仓（先卖）：有利 = 价格下跌；不利 = 价格上涨。
    """
    if trips is None or len(trips) == 0:
        return trips
    b = bars[["ts", "high", "low"]].sort_values("ts")
    out = trips.copy()
    for i, r in out.iterrows():
        seg = b[(b["ts"] >= r["entry_ts"]) & (b["ts"] <= r["exit_ts"])]
        if len(seg) == 0 or not r["entry_px"]:
            continue
        if r["side"] == "sell":
            mfe = (r["entry_px"] - float(seg["low"].min())) / r["entry_px"] * 1e4
            mae = (float(seg["high"].max()) - r["entry_px"]) / r["entry_px"] * 1e4
        else:
            mfe = (float(seg["high"].max()) - r["entry_px"]) / r["entry_px"] * 1e4
            mae = (r["entry_px"] - float(seg["low"].min())) / r["entry_px"] * 1e4
        out.at[i, "mfe"] = mfe
        out.at[i, "mae"] = mae
    return out


def by_session(trades: pd.DataFrame) -> pd.DataFrame:
    """分时段 PnL：按**平仓时刻**归属到开盘 30min / 盘中 / 尾盘 30min。

    注意必须用「一笔 T 的净盈亏」，不能用现金流 ——
    现金流在一买一卖之间正负相抵，直接汇总会得到 ±千万级的假数字。
    """
    cols = ["session", "n_trips", "pnl", "fees", "avg_pnl"]
    trips = t_round_trips(trades)
    if len(trips) == 0:
        return pd.DataFrame(columns=cols)

    t = pd.to_datetime(trips["exit_ts"])
    hhmm = t.dt.hour * 100 + t.dt.minute
    trips = trips.assign(session=np.select(
        [hhmm <= 1000, hhmm >= 1430], ["open_30m", "close_30m"], default="mid"))
    g = (trips.groupby("session")
         .agg(n_trips=("net", "size"), pnl=("net", "sum"), fees=("fee", "sum"))
         .reset_index())
    g["avg_pnl"] = g["pnl"] / g["n_trips"]
    return g[cols]


def exposure_stats(exposure: pd.DataFrame, base_qty: int) -> dict:
    if exposure is None or len(exposure) == 0:
        return {"n_bars": 0}
    dev = exposure["dev"].astype(float).to_numpy()
    leverage = dev / base_qty if base_qty else dev * np.nan
    return {
        "n_bars": float(len(dev)),
        "dev_mean": float(np.mean(dev)),
        "dev_abs_max": float(np.max(np.abs(dev))),
        "leverage_max": float(np.max(np.abs(leverage))) if base_qty else float("nan"),
        "non_flat_ratio": float(np.mean(dev != 0)),
    }


def t_summary(result, bars: pd.DataFrame | None = None) -> dict:
    """把 IntradayResult 汇总成一份指标字典。"""
    d = result.daily
    out = {
        "days": float(len(d)),
        "days_traded": float((d["n_trades"] > 0).sum()),
        "t_pnl_total": float(d["t_pnl"].sum()),
        "fees_total": float(d["fees"].sum()),
        "t_pnl_mean": float(d["t_pnl"].mean()) if len(d) else float("nan"),
        "t_pnl_std": float(d["t_pnl"].std(ddof=1)) if len(d) > 1 else float("nan"),
        "n_trades": float(len(result.trades)),
        "capture": float(result.capture),
        "drift_events": float(len(result.drift)),
    }
    if len(d) > 1 and out["t_pnl_std"] and out["t_pnl_std"] > 0:
        out["t_sharpe_ann"] = float(out["t_pnl_mean"] / out["t_pnl_std"] * np.sqrt(252))
    else:
        out["t_sharpe_ann"] = float("nan")
    trips = t_round_trips(result.trades)
    if bars is not None and len(trips):
        trips = excursions(trips, bars)
    if len(trips):
        net = trips["net"]
        wins, losses = net[net > 0], net[net < 0]
        out.update({
            "n_trips": float(len(net)),
            "win_rate": float(len(wins) / len(net)),
            "avg_net": float(net.mean()),
            "profit_factor": float(wins.sum() / -losses.sum()) if len(losses) else float("inf"),
            "mfe_mean": float(trips["mfe"].mean()),
            "mae_mean": float(trips["mae"].mean()),
        })
    return out
