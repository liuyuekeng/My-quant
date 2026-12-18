"""纸面交易记录与跟踪误差（F8.3）。

用途：把"回测说该买这些"和"我实际买了这些"对起来，量化执行偏差。
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class PaperTrade:
    date: int
    code: str
    side: str
    qty: int
    price: float
    fee: float = 0.0


@dataclass
class PaperBook:
    cash: float
    positions: dict[str, int] = field(default_factory=dict)
    trades: list[PaperTrade] = field(default_factory=list)

    def apply(self, t: PaperTrade) -> None:
        signed = t.qty if t.side == "buy" else -t.qty
        self.positions[t.code] = self.positions.get(t.code, 0) + signed
        self.cash += (-t.qty * t.price if t.side == "buy" else t.qty * t.price) - t.fee
        self.trades.append(t)

    def equity(self, prices: dict[str, float]) -> float:
        return self.cash + sum(q * prices.get(c, 0.0) for c, q in self.positions.items())

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({
            "cash": self.cash,
            "positions": self.positions,
            "trades": [asdict(t) for t in self.trades],
        }, ensure_ascii=False, indent=2))

    @classmethod
    def from_json(cls, path: str | Path) -> "PaperBook":
        d = json.loads(Path(path).read_text())
        b = cls(cash=float(d["cash"]), positions=dict(d["positions"]))
        b.trades = [PaperTrade(**t) for t in d.get("trades", [])]
        return b


def tracking_error(paper_equity: pd.Series, backtest_equity: pd.Series) -> dict:
    """纸面组合 vs 回测的跟踪误差。两者按日期对齐。"""
    a = pd.Series(paper_equity).astype(float).sort_index()
    b = pd.Series(backtest_equity).astype(float).sort_index()
    idx = a.index.intersection(b.index)
    if len(idx) < 3:
        return {"n": len(idx), "te_ann": float("nan"), "corr": float("nan")}
    ra = a.reindex(idx).pct_change().dropna()
    rb = b.reindex(idx).pct_change().dropna()
    j = pd.concat([ra, rb], axis=1, keys=["paper", "bt"]).dropna()
    if len(j) < 3:
        return {"n": len(j), "te_ann": float("nan"), "corr": float("nan")}
    diff = j["paper"] - j["bt"]
    return {
        "n": int(len(j)),
        "te_ann": float(diff.std(ddof=1) * np.sqrt(252)),
        "corr": float(j["paper"].corr(j["bt"])),
        "mean_diff": float(diff.mean()),
        "cum_diff": float((1 + j["paper"]).prod() - (1 + j["bt"]).prod()),
    }
