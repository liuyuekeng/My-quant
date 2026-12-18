"""试验台账：记录每一次回测尝试，失败也要记。

为什么必须有
------------
DSR 的惩罚项是「你试了多少次」。如果只记成功的，N 会偏小，
Sharpe 就会被高估 —— 这正是"炼丹"式研究最危险的地方。
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from ..data.store import default_paths


def default_trial_path() -> Path:
    """The research ledger lives with the active data root, not the cwd."""
    return default_paths().root / "trials.jsonl"


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


class TrialRegistry:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else default_trial_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, config: dict, metrics: dict | None = None,
            strategy: str = "", note: str = "", ok: bool = True) -> str:
        h = config_hash(config)
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "strategy": strategy,
               "config_hash": h, "config": config, "ok": ok,
               "metrics": metrics or {}, "note": note}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        return h

    def records(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return out

    def n_trials(self, strategy: str | None = None) -> int:
        """去重后的独立尝试次数 —— DSR 的 N 取这个。"""
        recs = self.records()
        if strategy:
            recs = [r for r in recs if r.get("strategy") == strategy]
        return len({r["config_hash"] for r in recs})

    def best(self, strategy: str | None = None, key: str = "sharpe") -> dict | None:
        recs = [r for r in self.records() if (strategy is None or r.get("strategy") == strategy)]
        recs = [r for r in recs if isinstance(r.get("metrics", {}).get(key), (int, float))]
        return max(recs, key=lambda r: r["metrics"][key]) if recs else None
