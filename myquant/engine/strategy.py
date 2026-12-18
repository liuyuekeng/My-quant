"""策略契约与参数空间（D5=C）。

`param_space()` 必须从 pydantic 模型**自动推导**，禁止手写字典 ——
手写漏一个参数，PBO 扫出来的"最优"其实是没被真正搜索过的空间，而且不会报错。
"""
from __future__ import annotations

from typing import Any, Protocol, Sequence, runtime_checkable

from pydantic import BaseModel


@runtime_checkable
class Strategy(Protocol):
    name: str
    params: BaseModel

    def lookback(self) -> int:
        """Declare the required history window (last N trading days, including as_of).

        The daily driver limits the AsOfView to this window; requesting older
        data raises HistoryLimitError.
        """
        ...

    def param_space(self) -> dict[str, list[Any]]:
        ...

    def targets(self, view) -> dict[str, float] | None:
        """Return target weights (0..1); None means "do not change"."""
        ...


def derive_param_space(model_cls: type[BaseModel], n: int = 5) -> dict[str, list[Any]]:
    """从 pydantic 模型推导候选值网格。

    规则：
      * bool        → [False, True]
      * Literal/枚举 → 全部取值
      * int/float   → 在 [ge, le] 区间内均分 n 点（无约束则只取默认值）
    """
    out: dict[str, list[Any]] = {}
    for name, fld in model_cls.model_fields.items():
        ann = fld.annotation
        default = fld.default
        meta = fld.metadata or []

        lo = hi = None
        multiple = None
        for m in meta:
            for attr, target in (("ge", "lo"), ("gt", "lo"), ("le", "hi"), ("lt", "hi"),
                                 ("multiple_of", "multiple")):
                if hasattr(m, attr):
                    val = getattr(m, attr)
                    if target == "lo":
                        lo = val
                    elif target == "hi":
                        hi = val
                    else:
                        multiple = val

        if ann is bool:
            out[name] = [False, True]
            continue
        if hasattr(ann, "__args__") and str(ann).startswith("typing.Literal"):
            out[name] = list(dict.fromkeys(ann.__args__))
            continue
        if ann in (int, float) and lo is not None and hi is not None:
            if ann is int:
                step = max(1, int(round((hi - lo) / max(n - 1, 1))))
                vals = list(range(int(lo), int(hi) + 1, step))[:n]
            else:
                vals = [round(lo + (hi - lo) * i / (n - 1), 6) for i in range(n)]
            out[name] = sorted(set(vals))
            continue
        out[name] = [default]
    return out


class SampleStrategy:
    """示例策略：等权持有给定标的，用于打通链路。"""

    name = "equal_weight"

    class Params(BaseModel):
        top_k: int = 5

    def __init__(self, code: str) -> None:
        self.params = self.Params()
        self._code = code

    def lookback(self) -> int:
        return 1

    def param_space(self) -> dict[str, list[Any]]:
        return derive_param_space(self.Params)

    def targets(self, view) -> dict[str, float]:
        return {self._code: 1.0}
