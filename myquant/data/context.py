"""D3：DataContext / AsOfView —— 策略层的唯一数据入口。

核心约束
--------
**策略只能通过 `AsOfView` 看数据。** 它把"未来"物理上裁掉，
任何越过 `as_of` 的请求直接抛 `LookAheadError`，而不是静默返回。
如果策略声明了 `lookback()`，视图还会把可用历史限制在该窗口内。
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Sequence

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from .factors import rolling_amp60, rolling_amt60
from .store import DataPaths, default_paths


class LookAheadError(RuntimeError):
    """请求了 as_of 之后的数据 —— 前视偏差。"""


class HistoryLimitError(RuntimeError):
    """请求了策略声明的 lookback 窗口之前的历史数据。"""


@dataclass(frozen=True)
class _BarCacheEntry:
    frame: pd.DataFrame
    dates: np.ndarray


@dataclass(frozen=True)
class Instrument:
    code: str
    symbol: str
    price_tick: float
    list_day: int | None

    @property
    def tick_bp(self) -> float:
        """一个 tick 相对当前价格的 bp 数 —— 需要价格，故由调用方提供。"""
        raise ValueError("请用 tick_bp_of(price)")


class DataContext:
    """只读数据上下文。日线按 code 缓存，其他频率仍按查询读取。

    All paths come from an injected :class:`DataPaths`; passing ``root`` opens
    another data root, and ``open_snapshot`` opens the immutable tree stored in
    a snapshot rather than silently reading the current data.

    The cache is scoped to this object (one data root or one snapshot), so it
    can be shared safely across parameter scans.  The strategy-facing
    :class:`AsOfView` still applies ``as_of`` and ``lookback`` slicing after
    reading from the cache; caching never widens the visible history.
    """

    def __init__(self, root: str | Path | DataPaths | None = None, *,
                 max_cached_codes: int | None = 256) -> None:
        if max_cached_codes is not None and int(max_cached_codes) < 0:
            raise ValueError("max_cached_codes 必须为非负整数或 None")
        if isinstance(root, DataPaths):
            self.paths = root
        elif root is not None:
            self.paths = DataPaths.from_root(root)
        else:
            self.paths = default_paths()
        self._daily = self.paths.daily
        self._min5 = self.paths.min5
        self._meta = self.paths.meta
        self.snapshot_id: str | None = None
        self.max_cached_codes = (None if max_cached_codes is None
                                 else int(max_cached_codes))
        self._cal: list[int] | None = None
        self._instruments: pd.DataFrame | None = None
        self._bar_cache: OrderedDict[tuple[str, str], _BarCacheEntry] = OrderedDict()
        self._bar_cache_hits = 0
        self._bar_cache_misses = 0
        self._cache_lock = RLock()

    @property
    def root(self) -> Path:
        return self.paths.root

    # ---------------- 打开 ----------------
    @classmethod
    def open(cls, root: str | Path | DataPaths | None = None, *,
             max_cached_codes: int | None = 256) -> "DataContext":
        ctx = cls(root, max_cached_codes=max_cached_codes)
        if not ctx._daily.exists():
            raise FileNotFoundError(f"curated 数据不存在：{ctx._daily}，先跑 build_curated")
        return ctx

    @classmethod
    def open_snapshot(cls, snapshot_id: str,
                      root: str | Path | DataPaths | None = None, *,
                      max_cached_codes: int | None = 256) -> "DataContext":
        """打开某个不可变快照的完整数据副本，而不是当前数据。"""
        from .build import verify_snapshot

        if isinstance(root, DataPaths):
            base = root
        elif root is not None:
            base = DataPaths.from_root(root)
        else:
            base = default_paths()
        verify_snapshot(snapshot_id, root=base.root)
        snap = base.snapshot_paths(snapshot_id)
        if not snap.daily.exists():
            raise FileNotFoundError(f"快照 {snapshot_id} 缺少数据目录：{snap.daily}")
        ctx = cls(snap, max_cached_codes=max_cached_codes)
        ctx.snapshot_id = snapshot_id
        return ctx

    # ---------------- 缓存 ----------------
    def cache_info(self) -> dict[str, int | None]:
        """Expose cache counters for benchmarks and diagnostics."""
        with self._cache_lock:
            return {"cached_codes": len(self._bar_cache),
                    "max_cached_codes": self.max_cached_codes,
                    "hits": self._bar_cache_hits,
                    "misses": self._bar_cache_misses}

    def clear_cache(self) -> None:
        """Drop cached bars and metadata after the live data root is rebuilt."""
        with self._cache_lock:
            self._bar_cache.clear()
            self._bar_cache_hits = 0
            self._bar_cache_misses = 0
        self._cal = None
        self._instruments = None

    # ---------------- 元数据 ----------------
    def calendar(self) -> list[int]:
        if self._cal is None:
            df = pd.read_parquet(self._meta / "calendar.parquet")
            self._cal = [int(x) for x in df["date"].tolist()]
        return self._cal

    def instruments(self) -> pd.DataFrame:
        if self._instruments is None:
            self._instruments = pd.read_parquet(self._meta / "instruments.parquet")
        return self._instruments.copy()

    def instrument(self, code: str) -> Instrument:
        row = self.instruments().set_index("code").loc[code]
        return Instrument(code=code, symbol=str(row.get("symbol", "")),
                          price_tick=float(row.get("price_tick", 0.001)),
                          list_day=int(row["list_day"]) if pd.notna(row.get("list_day")) else None)

    def prev_trading_day(self, date: int) -> int | None:
        cal = self.calendar()
        idx = bisect_left(cal, int(date))
        return cal[idx - 1] if idx > 0 else None

    # ---------------- 行情 ----------------
    def _dataset(self, freq: str):
        path = self._daily if freq == "day" else self._min5
        return ds.dataset(path, format="parquet", partitioning="hive")

    def _read_bars(self, code, freq: str, start: int | None,
                   end: int | None) -> pd.DataFrame:
        col = "ts" if freq == "min5" else "date"
        cond = None
        if isinstance(code, str):
            cond = ds.field("code") == code
        elif code:
            cond = ds.field("code").isin(list(code))
        if start is not None:
            c = ds.field("date") >= int(start)
            cond = c if cond is None else (cond & c)
        if end is not None:
            c = ds.field("date") <= int(end)
            cond = c if cond is None else (cond & c)
        tbl = self._dataset(freq).to_table(filter=cond)
        df = tbl.to_pandas()
        if df.empty:
            return df
        return df.sort_values([col, "code"]).reset_index(drop=True)

    @staticmethod
    def _filter_bars(entry: _BarCacheEntry, start: int | None,
                     end: int | None) -> pd.DataFrame:
        df = entry.frame
        if df.empty:
            return df.copy()
        dates = entry.dates
        lo = 0 if start is None else int(np.searchsorted(
            dates, int(start), side="left"))
        hi = len(dates) if end is None else int(np.searchsorted(
            dates, int(end), side="right"))
        if hi <= lo:
            return df.iloc[0:0].copy().reset_index(drop=True)
        return df.iloc[lo:hi].copy().reset_index(drop=True)

    def _full_bars(self, freq: str, code: str) -> _BarCacheEntry:
        key = (freq, str(code))
        with self._cache_lock:
            cached = self._bar_cache.get(key)
            if cached is not None:
                self._bar_cache.move_to_end(key)
                self._bar_cache_hits += 1
                return cached
            self._bar_cache_misses += 1
        df = self._read_bars(code, freq, None, None)
        dates = (np.asarray(df["date"], dtype=np.int64)
                 if "date" in df.columns else np.empty(0, dtype=np.int64))
        dates.flags.writeable = False
        entry = _BarCacheEntry(frame=df, dates=dates)
        with self._cache_lock:
            cached = self._bar_cache.get(key)
            if cached is not None:
                self._bar_cache.move_to_end(key)
                return cached
            if self.max_cached_codes != 0:
                self._bar_cache[key] = entry
                if self.max_cached_codes is not None:
                    while len(self._bar_cache) > self.max_cached_codes:
                        self._bar_cache.popitem(last=False)
            return entry

    def bars(self, code: str | Sequence[str] | None = None, freq: str = "day",
             start: int | None = None, end: int | None = None) -> pd.DataFrame:
        """读取行情。**不截断**——策略请改走 AsOfView。

        Daily bars are cached per code; a scan shares one DataContext and
        therefore one cache.  Other frequencies keep the direct parquet path.
        """
        if self.max_cached_codes != 0 and freq == "day" and code is not None:
            if isinstance(code, str):
                codes = [code]
            else:
                codes = list(dict.fromkeys(str(c) for c in code))
            if codes:
                frames = [self._filter_bars(self._full_bars("day", c), start, end)
                          for c in codes]
                if len(frames) == 1:
                    return frames[0]
                return (pd.concat(frames, ignore_index=True)
                        .sort_values(["date", "code"]).reset_index(drop=True))
        return self._read_bars(code, freq, start, end)

    # ---------------- 池子 ----------------
    def universe(self, date: int) -> list[str]:
        """该日**可交易**的标的（有 bar 且 tradable）—— point-in-time 安全。"""
        dataset = self._dataset("day")
        columns = ["code"] + (["tradable"] if "tradable" in dataset.schema.names else [])
        tbl = dataset.to_table(columns=columns, filter=ds.field("date") == int(date))
        df = tbl.to_pandas()
        if "tradable" in df.columns:
            df = df[df["tradable"].fillna(True).astype(bool)]
        return sorted(pd.unique(df["code"]).tolist())

    # ---------------- 因子 ----------------
    def factor_frame(self, start: int | None = None, end: int | None = None,
                     code: str | Sequence[str] | None = None) -> pd.DataFrame:
        """读取逐日因子表（factors_daily）。不截断——策略请改走 AsOfView。"""
        f = self.paths.factors
        if not f.exists():
            return pd.DataFrame()
        cond = None
        if isinstance(code, str):
            cond = ds.field("code") == code
        elif code:
            cond = ds.field("code").isin(list(code))
        if start is not None:
            c = ds.field("date") >= int(start)
            cond = c if cond is None else (cond & c)
        if end is not None:
            c = ds.field("date") <= int(end)
            cond = c if cond is None else (cond & c)
        df = ds.dataset(f, format="parquet").to_table(filter=cond).to_pandas()
        return df.sort_values(["date", "code"]).reset_index(drop=True) if len(df) else df

    @staticmethod
    def _factor_from_bars(df: pd.DataFrame, name: str) -> pd.Series:
        """Compute a rolling factor from an already-sliced bar frame."""
        if df.empty:
            return pd.Series(dtype=float)
        if name in ("amt60", "amt_ma60"):
            return rolling_amt60(df).groupby(df["code"]).last()
        if name == "amp60":
            return rolling_amp60(df).groupby(df["code"]).last()
        raise KeyError(f"未知因子：{name}")

    def factor(self, name: str, as_of: int, start: int | None = None) -> pd.Series:
        """滚动因子。窗口只含 as_of 及之前，绝不越界。"""
        return self._factor_from_bars(self.bars(freq="day", start=start, end=as_of), name)

    # ---------------- 截断视图 ----------------
    def asof(self, date: int, lookback: int | None = None) -> "AsOfView":
        cal = self.calendar()
        value = int(date)
        idx = bisect_left(cal, value)
        if idx == len(cal) or cal[idx] != value:
            raise ValueError(f"{date} 不是交易日")
        return AsOfView(self, value, lookback=lookback)


class AsOfView:
    """只能看到 `as_of` 及之前、且在 `lookback` 窗口内的数据。越界即抛错。"""

    def __init__(self, ctx: DataContext, as_of: int, lookback: int | None = None) -> None:
        self._ctx = ctx
        self.as_of = int(as_of)
        self.lookback = None if lookback is None else max(0, int(lookback))
        if self.lookback is None:
            self._history_start: int | None = None
        else:
            cal = self._ctx.calendar()
            pos = bisect_right(cal, self.as_of)
            if self.lookback > 0 and pos:
                self._history_start = cal[max(0, pos - self.lookback)]
            else:
                self._history_start = self.as_of

    @property
    def history_start(self) -> int | None:
        """Earliest date exposed by this view, or None when unlimited."""
        return self._history_start

    def with_lookback(self, lookback: int | None) -> "AsOfView":
        """Return a copy of this view with a declared history window."""
        return AsOfView(self._ctx, self.as_of, lookback=lookback)

    def _bounded_start(self, start: int | None) -> int | None:
        if self._history_start is None:
            return start
        if start is None:
            return self._history_start
        if int(start) < self._history_start:
            raise HistoryLimitError(
                f"请求 start={start} 早于 lookback={self.lookback} 的窗口 "
                f"（最早 {self._history_start}）")
        return int(start)

    # ---------------- 行情 ----------------
    def bars(self, code: str | Sequence[str] | None = None, freq: str = "day",
             start: int | None = None, end: int | None = None) -> pd.DataFrame:
        if end is not None and end > self.as_of:
            raise LookAheadError(
                f"请求 end={end} 超过 as_of={self.as_of}；这是前视偏差")
        if start is not None and start > self.as_of:
            raise LookAheadError(f"请求 start={start} 超过 as_of={self.as_of}")
        start = self._bounded_start(start)
        return self._ctx.bars(code, freq=freq, start=start,
                              end=self.as_of if end is None else end)

    # ---------------- 池子 ----------------
    def universe(self) -> list[str]:
        """当日可交易标的。当日没有 bar 的（未上市/停牌/退市）不出现。"""
        return self._ctx.universe(self.as_of)

    def universe_prev(self) -> list[str]:
        prev = self._ctx.prev_trading_day(self.as_of)
        return self._ctx.universe(prev) if prev else []

    # ---------------- 因子 ----------------
    def factor(self, name: str) -> pd.Series:
        return self._ctx.factor(name, self.as_of, start=self._history_start)

    def factor_frame(self, name: str, start: int | None = None,
                     code: str | Sequence[str] | None = None) -> pd.DataFrame:
        """截至 as_of 的因子时间序列。start 可指定起点，end 恒为 as_of。"""
        start = self._bounded_start(start)
        df = self._ctx.factor_frame(start=start, end=self.as_of, code=code)
        if len(df) and name not in df.columns:
            raise KeyError(f"因子 {name} 不存在；可用：{[c for c in df.columns if c not in ('code','date')]}")
        return df

    def tick_bp(self, code: str, price: float) -> float:
        """一个 tick 相对于价格的 bp 数（D11 成本模型用）。"""
        inst = self._ctx.instrument(code)
        return inst.price_tick / price * 10000.0

    # ---------------- 元数据 ----------------
    def calendar(self) -> list[int]:
        return [d for d in self._ctx.calendar() if d <= self.as_of]

    def __repr__(self) -> str:
        suffix = "" if self.lookback is None else f", lookback={self.lookback}"
        return f"AsOfView(as_of={self.as_of}{suffix})"
