"""按笔统计（F5.9）。

"一笔"的定义
------------
一次**由 0 偏离到回归 0** 的完整周期。对日内 T，就是一次 `intraday_dev`
从偏离到回归；对日频，就是建仓到清仓。

实现用 FIFO 配对：买入进队列，卖出按顺序消耗，凑满即成一笔（可部分成交合并）。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Mapping

import numpy as np
import pandas as pd


def _yyyymmdd(value: int) -> date:
    n = int(value)
    year, rest = divmod(n, 10000)
    month, day = divmod(rest, 100)
    return date(year, month, day)


@dataclass
class RoundTrip:
    code: str
    entry_date: int
    exit_date: int
    qty: int
    entry_px: float
    exit_px: float
    fee: float
    tag: str = ""

    @property
    def gross(self) -> float:
        return (self.exit_px - self.entry_px) * self.qty

    @property
    def net(self) -> float:
        return self.gross - self.fee

    @property
    def ret(self) -> float:
        base = self.entry_px * self.qty
        return self.net / base if base else float("nan")

    @property
    def holding_days(self) -> int:
        """Calendar days held (not the raw YYYYMMDD integer difference)."""
        return (_yyyymmdd(self.exit_date) - _yyyymmdd(self.entry_date)).days


def round_trips(fills: pd.DataFrame,
                actions: Mapping[str, Mapping[int, list[tuple[str, float, float]]]] | None = None
                ) -> pd.DataFrame:
    """把成交明细配对成一笔笔完整交易。

    When ``actions`` is supplied (the same mapping returned by
    ``load_actions``), split ratios and cash dividends are applied to open lots
    in event order.  The reported ``qty``/``entry_px`` are then split/dividend
    adjusted, so ``gross``/``net``/``ret`` include those corporate actions.
    """
    cols = ["code", "entry_date", "exit_date", "qty", "entry_px", "exit_px",
            "fee", "tag", "gross", "net", "ret", "holding_days"]
    if fills is None or len(fills) == 0:
        return pd.DataFrame(columns=cols)

    f = fills.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)
    queues: dict[str, list[dict]] = {}
    out: list[RoundTrip] = []
    action_map: dict[str, list[tuple[int, list[tuple[str, float, float]]]]] = {}
    for code, days in (actions or {}).items():
        action_map[str(code)] = sorted(
            (int(day), list(events)) for day, events in days.items())
    action_pos: dict[str, int] = {}

    for _, row in f.iterrows():
        code = str(row["code"])
        side = str(row["side"])
        qty = int(row["qty"])
        px = float(row["price"])
        fee = float(row["fee"])
        fill_date = int(row["date"])
        q = queues.setdefault(code, [])

        # Apply corporate actions in date order before this fill, matching the
        # Ledger's "actions at the start of the day" timing.
        pos = action_pos.get(code, 0)
        events_list = action_map.get(code, [])
        while pos < len(events_list) and events_list[pos][0] <= fill_date:
            _, events = events_list[pos]
            for kind, ratio, cash in events:
                for lot in q:
                    if kind == "split" and ratio > 0:
                        lot["qty"] = int(round(lot["qty"] * ratio))
                        lot["px"] /= ratio
                    elif kind == "dividend":
                        lot["px"] -= float(cash)
                q[:] = [lot for lot in q if lot["qty"] > 0]
            pos += 1
        action_pos[code] = pos

        if side == "buy":
            q.append({"date": fill_date, "qty": qty, "px": px,
                      "fee_total": fee, "tag": str(row.get("tag", ""))})
            continue

        left = qty
        fee_per_sell = fee / qty if qty else 0.0
        while left > 0 and q:
            lot = q[0]
            take = min(lot["qty"], left)
            buy_fee = lot["fee_total"] * (take / lot["qty"]) if lot["qty"] else 0.0
            lot["fee_total"] -= buy_fee
            out.append(RoundTrip(
                code=code, entry_date=lot["date"], exit_date=fill_date,
                qty=take, entry_px=lot["px"], exit_px=px,
                fee=buy_fee + take * fee_per_sell,
                tag=lot["tag"] or str(row.get("tag", "")),
            ))
            lot["qty"] -= take
            left -= take
            if lot["qty"] == 0:
                q.pop(0)

    if not out:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame([{
        "code": t.code, "entry_date": t.entry_date, "exit_date": t.exit_date,
        "qty": t.qty, "entry_px": t.entry_px, "exit_px": t.exit_px,
        "fee": t.fee, "tag": t.tag, "gross": t.gross, "net": t.net,
        "ret": t.ret, "holding_days": t.holding_days,
    } for t in out])
    return df[cols]


def trade_stats(trips: pd.DataFrame) -> dict[str, float]:
    if trips is None or len(trips) == 0:
        return {"n": 0}
    net = trips["net"].astype(float)
    wins = net[net > 0]
    losses = net[net < 0]
    n = len(net)
    sd = net.std(ddof=1) if n > 1 else float("nan")
    tstat = float(net.mean() / (sd / np.sqrt(n))) if n > 1 and sd > 0 else float("nan")
    gross_win = wins.sum()
    gross_loss = -losses.sum()
    return {
        "n": float(n),
        "win_rate": float(len(wins) / n),
        "avg_net": float(net.mean()),
        "avg_win": float(wins.mean()) if len(wins) else float("nan"),
        "avg_loss": float(losses.mean()) if len(losses) else float("nan"),
        "profit_factor": float(gross_win / gross_loss) if gross_loss > 0 else float("inf"),
        "payoff": float(wins.mean() / abs(losses.mean()))
                  if len(wins) and len(losses) and losses.mean() != 0 else float("nan"),
        "t_stat": tstat,
        "total_net": float(net.sum()),
        "avg_holding_days": float(trips["holding_days"].mean()),
        "cost_ratio": float(trips["fee"].sum() / max(abs(trips["gross"]).sum(), 1e-12)),
    }
