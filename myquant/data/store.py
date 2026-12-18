"""Paths and schema for the data layer.

The runtime uses an injectable :class:`DataPaths`; the module-level constants are
kept for backwards compatibility with older build scripts.  They are resolved at
import time and must not be used by new code that needs to follow a different
data root or a snapshot.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def default_data_root() -> Path:
    """Resolve the data root from the environment, falling back to <repo>/data."""
    raw = os.environ.get("MYQUANT_DATA_ROOT") or os.environ.get("PA_DATA_ROOT")
    return Path(raw).expanduser().resolve() if raw else (ROOT / "data").resolve()


@dataclass(frozen=True)
class DataPaths:
    """All filesystem locations for one data root.

    Keeping the root in one immutable object is what makes snapshots and
    alternate data roots safe: an engine only reads through the paths it was
    given and never falls back to a process-global directory.
    """

    root: Path

    @classmethod
    def from_root(cls, root: str | Path) -> "DataPaths":
        return cls(Path(root).expanduser().resolve())

    @property
    def raw(self) -> Path:
        return self.root / "raw"

    @property
    def curated(self) -> Path:
        return self.root / "curated"

    @property
    def meta(self) -> Path:
        return self.root / "meta"

    @property
    def snapshots(self) -> Path:
        return self.root / "snapshots"

    @property
    def daily(self) -> Path:
        return self.curated / "bars_daily"

    @property
    def min5(self) -> Path:
        return self.curated / "bars_min5"

    @property
    def factors(self) -> Path:
        return self.curated / "factors_daily.parquet"

    @property
    def quality(self) -> Path:
        return self.curated / "_quality.parquet"

    @property
    def calendar(self) -> Path:
        return self.meta / "calendar.parquet"

    @property
    def instruments(self) -> Path:
        return self.meta / "instruments.parquet"

    @property
    def nav_adj(self) -> Path:
        return self.meta / "nav_adj.parquet"

    @property
    def nav_factor(self) -> Path:
        return self.meta / "nav_factor.parquet"

    def snapshot_dir(self, snapshot_id: str) -> Path:
        return self.snapshots / snapshot_id

    def snapshot_paths(self, snapshot_id: str) -> "DataPaths":
        """The immutable data tree stored for one snapshot."""
        return DataPaths(self.snapshot_dir(snapshot_id) / "data")


def default_paths() -> DataPaths:
    return DataPaths.from_root(default_data_root())


# Legacy module-level names. New runtime code must use a DataPaths instance.
DATA = default_data_root()
RAW = DATA / "raw"
CURATED = DATA / "curated"
META = DATA / "meta"
SNAP = DATA / "snapshots"

# Day/minute bars share the same identity columns; adjusted columns are produced
# by the curated build rather than by consumers.
BAR_COLS = ["code", "date", "ts", "open", "high", "low", "close",
            "volume", "amount", "adj_factor", "adj_close", "tradable"]

DAILY_PARQUET = CURATED / "bars_daily"
MIN5_PARQUET = CURATED / "bars_min5"
QUALITY_FILE = CURATED / "_quality.parquet"


def atomic_write(df: pd.DataFrame, dst: Path) -> None:
    """Write a temp file and rename it into place (same-directory rename is atomic)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + f".tmp{os.getpid()}")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, dst)
