"""路径与 schema 的唯一真相。任何模块不要自己拼路径。"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
# 数据根：默认 <repo>/data；可用环境变量 PA_DATA_ROOT 指到别处（不提交任何数据）
DATA = Path(os.environ.get("PA_DATA_ROOT", ROOT / "data")).expanduser().resolve()
RAW = DATA / "raw"
CURATED = DATA / "curated"
META = DATA / "meta"
SNAP = DATA / "snapshots"

for _d in (RAW, CURATED, META, SNAP):
    _d.mkdir(parents=True, exist_ok=True)

# 日线/分钟统一列（curated 层）
BAR_COLS = ["code", "date", "ts", "open", "high", "low", "close",
            "volume", "amount", "adj_factor", "adj_close", "tradable"]

DAILY_PARQUET = CURATED / "bars_daily"
MIN5_PARQUET = CURATED / "bars_min5"
QUALITY_FILE = CURATED / "_quality.parquet"


def atomic_write(df: pd.DataFrame, dst: Path) -> None:
    """写 tmp 再 rename —— 同目录内 rename 是原子的。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + f".tmp{os.getpid()}")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, dst)
