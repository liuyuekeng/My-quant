"""D3：DataContext / AsOfView —— 策略层的唯一数据入口。

核心约束
--------
**策略只能通过 `AsOfView` 看数据。** 它把"未来"物理上裁掉，
任何越过 `as_of` 的请求直接抛 `LookAheadError`，而不是静默返回。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd
import pyarrow.dataset as ds

from .store import CURATED, DAILY_PARQUET, META, MIN5_PARQUET


class LookAheadError(RuntimeError):
    """请求了 as_of 之后的数据 —— 前视偏差。"""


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
    """只读数据上下文。线程安全（每次查询独立读 parquet）。"""

    def __init__(self, root: Path | None = None) -> None:
        self._root = root or CURATED
        self._daily = DAILY_PARQUET
        self._min5 = MIN5_PARQUET
        self._meta = META
        self._cal: list[int] | None = None
        self._instruments: pd.DataFrame | None = None

    # ---------------- 打开 ----------------
    @classmethod
    def open(cls, root: Path | None = None) -> "DataContext":
        ctx = cls(root)
        if not ctx._daily.exists():
            raise FileNotFoundError(f"curated 数据不存在：{ctx._daily}，先跑 build_curated")
        return ctx

    @classmethod
    def open_snapshot(cls, snapshot_id: str) -> "DataContext":
        """按快照打开。**校验文件指纹**，对不上就报错，不静默返回当前数据。"""
        from .build import verify_snapshot

        verify_snapshot(snapshot_id)
        return cls.open()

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
        cal = [d for d in self.calendar() if d < date]
        return cal[-1] if cal else None

    # ---------------- 行情 ----------------
    def _dataset(self, freq: str):
        path = self._daily if freq == "day" else self._min5
        return ds.dataset(path, format="parquet", partitioning="hive")

    def bars(self, code: str | Sequence[str] | None = None, freq: str = "day",
             start: int | None = None, end: int | None = None) -> pd.DataFrame:
        """读取行情。**不截断**——策略请改走 AsOfView。"""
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

    # ---------------- 池子 ----------------
    def universe(self, date: int) -> list[str]:
        """该日**有 bar** 的标的 —— point-in-time 安全（当日可知）。"""
        tbl = self._dataset("day").to_table(
            columns=["code"], filter=ds.field("date") == int(date))
        return sorted(pd.unique(tbl.column("code").to_pandas()).tolist())

    # ---------------- 因子 ----------------
    def factor_frame(self, start: int | None = None, end: int | None = None,
                     code: str | Sequence[str] | None = None) -> pd.DataFrame:
        """读取逐日因子表（factors_daily）。不截断——策略请走 AsOfView。"""
        f = CURATED / "factors_daily.parquet"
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

    def factor(self, name: str, as_of: int) -> pd.Series:
        """滚动因子。窗口只含 as_of 及之前，绝不越界。"""
        lookback_days = 200
        df = self.bars(freq="day", end=as_of)
        if df.empty:
            return pd.Series(dtype=float)
        if name in ("amt60", "amt_ma60"):
            w = 60
            out = (df.sort_values("date").groupby("code")["amount"]
                     .rolling(w, min_periods=w // 2).mean().reset_index(level=0, drop=True))
            return out.groupby(df["code"]).last()
        if name in ("amp60",):
            df = df.assign(amp=(df["high"] - df["low"]) / df["close"])
            out = (df.sort_values("date").groupby("code")["amp"]
                     .rolling(60, min_periods=30).median().reset_index(level=0, drop=True))
            return out.groupby(df["code"]).last()
        raise KeyError(f"未知因子：{name}")

    # ---------------- 截断视图 ----------------
    def asof(self, date: int) -> "AsOfView":
        if date not in self.calendar():
            raise ValueError(f"{date} 不是交易日")
        return AsOfView(self, int(date))


class AsOfView:
    """只能看到 `as_of` 及之前的数据。越界即抛错。"""

    def __init__(self, ctx: DataContext, as_of: int) -> None:
        self._ctx = ctx
        self.as_of = int(as_of)

    # ---------------- 行情 ----------------
    def bars(self, code: str | Sequence[str] | None = None, freq: str = "day",
             start: int | None = None, end: int | None = None) -> pd.DataFrame:
        if end is not None and end > self.as_of:
            raise LookAheadError(
                f"请求 end={end} 超过 as_of={self.as_of}；这是前视偏差")
        if start is not None and start > self.as_of:
            raise LookAheadError(f"请求 start={start} 超过 as_of={self.as_of}")
        return self._ctx.bars(code, freq=freq, start=start, end=self.as_of if end is None else end)

    # ---------------- 池子 ----------------
    def universe(self) -> list[str]:
        """当日可交易标的。当日没有 bar 的（未上市/停牌/退市）不出现。"""
        return self._ctx.universe(self.as_of)

    def universe_prev(self) -> list[str]:
        prev = self._ctx.prev_trading_day(self.as_of)
        return self._ctx.universe(prev) if prev else []

    # ---------------- 因子 ----------------
    def factor(self, name: str) -> pd.Series:
        return self._ctx.factor(name, self.as_of)

    def factor_frame(self, name: str, start: int | None = None,
                     code: str | Sequence[str] | None = None) -> pd.DataFrame:
        """截至 as_of 的因子时间序列。start 可指定起点，end 恒为 as_of。"""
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
        return f"AsOfView(as_of={self.as_of})"
