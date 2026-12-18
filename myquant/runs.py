"""试验运行存档：让每次回测可回看、可复现。

一次 run 落地为：runs/<run_id>/equity.parquet、trades.parquet、meta.json
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import pandas as pd

RUNS = Path("runs")


def new_run_id(prefix: str = "run") -> str:
    return f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}"


def git_commit() -> str | None:
    """Best-effort short commit for the source checkout, if any."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True, text=True, timeout=2, check=False,
        )
        return result.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def save(run_id: str, equity: pd.DataFrame, trades: pd.DataFrame | None = None,
         meta: dict | None = None, extra: dict[str, pd.DataFrame] | None = None) -> Path:
    d = RUNS / run_id
    d.mkdir(parents=True, exist_ok=True)
    equity.to_parquet(d / "equity.parquet", index=False)
    if trades is not None and len(trades):
        trades.to_parquet(d / "trades.parquet", index=False)
    for name, df in (extra or {}).items():
        df.to_parquet(d / f"{name}.parquet", index=False)
    (d / "meta.json").write_text(json.dumps(
        meta or {}, ensure_ascii=False, indent=2, default=str))
    return d


def load(run_id: str) -> dict:
    d = RUNS / run_id
    if not d.exists():
        raise FileNotFoundError(f"run 不存在：{run_id}")
    out = {"meta": json.loads((d / "meta.json").read_text()),
           "equity": pd.read_parquet(d / "equity.parquet")}
    tp = d / "trades.parquet"
    out["trades"] = pd.read_parquet(tp) if tp.exists() else pd.DataFrame()
    return out


def list_runs() -> pd.DataFrame:
    if not RUNS.exists():
        return pd.DataFrame(columns=["run_id", "strategy", "created"])
    rows = []
    for d in sorted(RUNS.iterdir(), reverse=True):
        mf = d / "meta.json"
        if not mf.exists():
            continue
        try:
            m = json.loads(mf.read_text())
        except json.JSONDecodeError:
            m = {}
        rows.append({"run_id": d.name, "strategy": m.get("strategy", "—"),
                     "created": m.get("created_at", "—")})
    return pd.DataFrame(rows)
