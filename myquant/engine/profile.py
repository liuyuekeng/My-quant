"""市场规则抽象（D17）。

核心思想：**T+1 不是特例，是 `settlement_lag = 1`**。
同一份账本代码，换 profile 就切换市场，内核里不允许出现 `if market == "A股"`。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence, runtime_checkable

Side = str  # "buy" / "sell"


@dataclass(frozen=True)
class Fee:
    """一笔交易的总费用，分项便于归因。"""

    commission: float = 0.0
    tax: float = 0.0
    other: float = 0.0

    @property
    def total(self) -> float:
        return self.commission + self.tax + self.other


@runtime_checkable
class MarketProfile(Protocol):
    """内核只依赖这七个能力。新增市场 = 新增一个实现，不改内核。"""

    name: str

    def settlement_lag(self, code: str) -> int:
        """成交后需多少交易日才可卖。A股=1（T+1），美股/加密=0（T+0）。"""
        ...

    def lot_size(self, code: str) -> int:
        """最小交易单位。A股 100 份，美股 1 股。"""
        ...

    def price_tick(self, code: str) -> float:
        """最小价格变动。"""
        ...

    def price_limits(self, code: str, prev_close: float) -> tuple[float | None, float | None]:
        """当日涨跌停价。无限制返回 (None, None)。"""
        ...

    def sessions(self, date: int) -> list[tuple[int, int]]:
        """交易时段，HHMM 整数，如 [(930, 1130), (1300, 1500)]。"""
        ...

    def allows_short(self, code: str) -> bool:
        ...

    def fees(self, code: str, side: Side, notional: float) -> Fee:
        ...

    def is_trading_day(self, date: int) -> bool:
        ...


# ---------------------------------------------------------------------------
# A 股 ETF（首个真实实现）
# ---------------------------------------------------------------------------
class AStockETFProfile:
    """A 股场内 ETF 规则。

    已知近似（待 B-04 资产分类后收紧）：
    * 涨跌幅限制默认 10%，创业板/科创板相关按 20% —— 目前只能靠 override 传入，
      因为逐日、逐标的的限幅规则尚未入库。
    * T+0/T+1 由 ``settlement_lags`` 按代码配置；缺省按股票 ETF 的 T+1。
    * 费用按「万 0.5、免最低 5 元、ETF 免印花税、无过户费」计。
    """

    name = "A股ETF"

    def __init__(self, price_ticks: Mapping[str, float] | None = None,
                 limit_pct: Mapping[str, float] | None = None,
                 trading_days: Sequence[int] | None = None,
                 commission_bp: float = 0.5,
                 settlement_lags: Mapping[str, int] | None = None) -> None:
        self._ticks = dict(price_ticks or {})
        self._limits = dict(limit_pct or {})
        self._days = set(trading_days) if trading_days is not None else None
        self._commission = commission_bp / 10000.0
        self._settlement_lags = {str(code): int(lag)
                                 for code, lag in (settlement_lags or {}).items()}

    @classmethod
    def from_instruments(cls, instruments, trading_days=None,
                         commission_bp: float = 0.5,
                         settlement_lags: Mapping[str, int] | None = None) -> "AStockETFProfile":
        """从 meta/instruments 构造：带上真实的 price_tick 与涨跌停限幅。

        限幅来自官方「涨停价/昨收−1」，分 10% 与 20% 两档（科创/创业板相关 ETF）。
        可选的 ``settlement_lag`` 列用于区分 T+1 股票 ETF 与 T+0 的债券/黄金/
        跨境/货币/商品期货 ETF；缺省仍按 T+1。
        """
        ticks = dict(zip(instruments["code"], instruments["price_tick"]))
        limits = dict(zip(instruments["code"], instruments["limit_pct"]))
        lags = {str(code): int(lag) for code, lag in (settlement_lags or {}).items()}
        if "settlement_lag" in instruments.columns:
            for code, lag in zip(instruments["code"], instruments["settlement_lag"]):
                try:
                    lags[str(code)] = int(lag)
                except (TypeError, ValueError):
                    continue
        return cls(price_ticks=ticks, limit_pct=limits,
                   trading_days=trading_days, commission_bp=commission_bp,
                   settlement_lags=lags)

    # -- 结算 --
    def settlement_lag(self, code: str) -> int:
        return self._settlement_lags.get(code, 1)

    # -- 交易单位 --
    def lot_size(self, code: str) -> int:
        return 100

    def price_tick(self, code: str) -> float:
        return float(self._ticks.get(code, 0.001))

    # -- 涨跌停 --
    def price_limits(self, code: str, prev_close: float) -> tuple[float | None, float | None]:
        pct = float(self._limits.get(code, 0.10))
        tick = self.price_tick(code)
        hi = _round_to_tick(prev_close * (1 + pct), tick)
        lo = _round_to_tick(prev_close * (1 - pct), tick)
        # 交易所规则：若限价与前收盘价之差不足一个最小变动单位，取 ±1 tick。
        if hi - prev_close < tick - 1e-9:
            hi = round(prev_close + tick, 10)
        if prev_close - lo < tick - 1e-9:
            lo = round(prev_close - tick, 10)
        return lo, hi

    # -- 时段 / 日历 --
    def sessions(self, date: int) -> list[tuple[int, int]]:
        return [(930, 1130), (1300, 1500)]

    def is_trading_day(self, date: int) -> bool:
        return True if self._days is None else (int(date) in self._days)

    def allows_short(self, code: str) -> bool:
        return False

    # -- 费用 --
    def fees(self, code: str, side: Side, notional: float) -> Fee:
        return Fee(commission=abs(notional) * self._commission, tax=0.0, other=0.0)


# ---------------------------------------------------------------------------
# T+0 纸面市场（仅测试用，验证抽象是否够用）
# ---------------------------------------------------------------------------
class T0PaperProfile:
    """T+0、无涨跌停、24 小时、1 股一份、零费用。

    唯一用途：证明「切换 profile 内核零改动」。
    不接真实数据，不用于任何生产回测。
    """

    name = "T+0纸面"

    def settlement_lag(self, code: str) -> int:
        return 0                      # ← 当日可卖

    def lot_size(self, code: str) -> int:
        return 1

    def price_tick(self, code: str) -> float:
        return 0.01

    def price_limits(self, code: str, prev_close: float) -> tuple[float | None, float | None]:
        return None, None

    def sessions(self, date: int) -> list[tuple[int, int]]:
        return [(0, 2359)]

    def is_trading_day(self, date: int) -> bool:
        return True

    def allows_short(self, code: str) -> bool:
        return True

    def fees(self, code: str, side: Side, notional: float) -> Fee:
        return Fee()


# ---------------------------------------------------------------------------
def _round_to_tick(px: float, tick: float) -> float:
    """Round to the nearest tick (四舍五入), including exact half ticks."""
    if tick <= 0:
        return px
    n = px / tick
    return round(float(math.floor(n + 0.5 + 1e-9)) * tick, 10)
