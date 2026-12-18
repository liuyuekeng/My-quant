"""策略层止损/止盈（D16）。

为什么放在策略层
----------------
引擎级止损需要判断"bar 内是否触及止损价"，而 bar 内路径不可知 ——
这类假设系统性高估止损效果。放在策略层，止损只是"平仓目标"的一种，
与其它信号走同一条下单路径，没有特殊通道。

代价：止损按决策频率生效（日频就是次日），所以**必然有滑点**。
这里如实记录，并交给 `stop_slippage_stats` 度量。
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class StopRecord:
    code: str
    signal_date: int          # 触发止损的决策日
    trigger_px: float         # 触发时的参考价（策略看到的）
    reason: str               # stop / take_profit


class StopLossWrapper:
    """给任意策略加止损/止盈，不改原策略。

    通过 `on_fill` 跟踪真实成交价，计算持仓成本；触发时把该标的从目标里剔除。
    """

    def __init__(self, base, stop_pct: float = 0.05, take_pct: float | None = None) -> None:
        self.base = base
        self.stop_pct = stop_pct
        self.take_pct = take_pct
        self.name = f"{getattr(base, 'name', 'base')}+stop{stop_pct:.0%}"
        self._cost: dict[str, float] = {}
        self._qty: dict[str, int] = {}
        self.records: list[StopRecord] = []

    # 引擎在每笔成交后回调
    def on_fill(self, fill) -> None:
        q = self._qty.get(fill.code, 0)
        c = self._cost.get(fill.code, 0.0)
        if fill.side == "buy":
            new_q = q + fill.qty
            self._cost[fill.code] = (c * q + fill.price * fill.qty) / new_q if new_q else 0.0
            self._qty[fill.code] = new_q
        else:
            new_q = max(0, q - fill.qty)
            self._qty[fill.code] = new_q
            if new_q == 0:
                self._cost.pop(fill.code, None)
        # 让内层策略也能看到成交
        hook = getattr(self.base, "on_fill", None)
        if callable(hook):
            hook(fill)

    def lookback(self) -> int:
        base = self.base.lookback() if hasattr(self.base, "lookback") else 1
        # The wrapper itself reads a short recent-price window in _px().
        return max(int(base), 5)

    def _px(self, view, code: str) -> float | None:
        cal = view.calendar()
        if not cal:
            return None
        start = cal[max(0, len(cal) - 5)]        # 短日历也不会越界
        df = view.bars(code, start=start)
        return float(df["close"].iloc[-1]) if len(df) else None

    def targets(self, view):
        base_t = self.base.targets(view)
        if base_t is None:
            return None
        out = {}
        for code, w in base_t.items():
            px = self._px(view, code)
            cost = self._cost.get(code)
            if px is None or not cost or not self._qty.get(code):
                out[code] = w
                continue
            chg = px / cost - 1.0
            if chg <= -self.stop_pct:
                self.records.append(StopRecord(code, int(view.as_of), px, "stop"))
                continue
            if self.take_pct and chg >= self.take_pct:
                self.records.append(StopRecord(code, int(view.as_of), px, "take_profit"))
                continue
            out[code] = w
        # 已触发止损的持仓（base 里不再包含）也要显式清掉
        for code in list(self._qty):
            if self._qty[code] > 0 and code not in out and code not in base_t:
                out.pop(code, None)
        return out
