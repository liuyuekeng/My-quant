# 使用文档

## 0. 三条路

| 你想干什么 | 看哪节 |
|---|---|
| 接一个策略、跑一次回测 | §2 §3 |
| 做参数扫描 / 抗过拟合检验 | §5 |
| 换一份自己的数据 | [docs/data.md](data.md) |

## 1. 安装与数据

```bash
pip install -e .
export MYQUANT_DATA_ROOT=/path/to/data  # 不设则读 <repo>/data；旧变量 PA_DATA_ROOT 仍兼容
```

```python
from myquant.data import DataContext
ctx = DataContext.open()                # 缺 curated 会抛 FileNotFoundError
```

`DataContext` 默认按 code 缓存日线（最多 256 个 code；`0` 关闭、`None` 不设上限），同一对象内的参数扫描会共享
这份缓存；`AsOfView` 的 `as_of`/`lookback` 限制仍在内存切片阶段生效。缓存同时保存排序后的
`date` 数组，窄窗口用 `np.searchsorted` 定位后切片；数据根重建后调用 `ctx.clear_cache()`
或重新打开；`min5` 目前不走这份缓存。可用 `python -m benchmarks.read_cache` 复现基准
（包含 100 个标的、5 日窄窗口的对比）。

## 2. 写一个策略

框架只要求一个**鸭子类型**（`myquant/engine/strategy.py::Strategy`）：

```python
class MyStrategy:
    name = "my_strategy"                     # 名字

    def __init__(self, fast: int = 10, slow: int = 30):
        self.fast, self.slow = fast, slow

    def lookback(self) -> int:               # 声明窗口：最近 N 个交易日（含 as_of）
        return 60

    def param_space(self) -> dict:           # 参数空间（可选；Scanner 用）
        return {}

    def targets(self, view) -> dict[str, float]:
        """返回 {code: 目标权重}，权重 ∈ [0,1]，和 ≤ 1。"""
        return {"510300.SH": 1.0}
```

### `view`（`AsOfView`）能做什么

| 方法 | 返回 |
|---|---|
| `view.as_of` | 当日 `YYYYMMDD`（只能看到 ≤ 它） |
| `view.history_start` | lookback 允许的最早日期（未声明则为 `None`） |
| `view.bars(code, freq="day", start, end)` | 行情（`end` 必须 ≤ as_of，越界抛 `LookAheadError`；早于 lookback 窗口抛 `HistoryLimitError`） |
| `view.universe()` | 当日有 bar 且 `tradable` 的标的（PIT 安全） |
| `view.universe_prev()` | 前一交易日 |
| `view.factor(name)` | `amt60` / `amp60`（滚动，因果） |
| `view.factor_frame(name, start, code)` | 因子时间序列 |
| `view.calendar()` | ≤ as_of 的交易日 |
| `view.tick_bp(code, price)` | 一个 tick 的 bp |

### `targets` 的语义（**重要**）

| 返回 | 含义 |
|---|---|
| `{...}` | 目标权重（相对**总权益**）；不在 dict 里的持仓会被目标到 0 |
| `{}` | **清仓** |
| `None` | **不改变**（不生成订单） |

- 权重和 **必须 ≤ 1**，否则 `_build_orders` 抛 `ValueError`；负权重也会抛（long-only）。
- 权重不足 1 的部分是现金。**想要"空仓资金停泊"就显式给出篮子权重**：
  ```python
  return {"510300.SH": 0.4, "511010.SH": 0.42, "518880.SH": 0.18}
  ```
- 引擎每天按 `equity × w / price` 反算目标份额（整手），**先卖后买**、按代码排序。

> ⚠️ `{}` 与 `None` 的语义相反，最容易踩。

## 3. 跑回测

```python
from myquant.engine import AStockETFProfile
from myquant.engine.cost import CostModel
from myquant.engine.drivers import DailyDriver

prof = AStockETFProfile.from_instruments(ctx.instruments(), trading_days=ctx.calendar())
cost = CostModel(spread_ticks=0.5, slippage_ticks=0.5)      # 每边 1 tick + 佣金
drv  = DailyDriver(ctx, prof, cost, cash=1_000_000.0,
                   participation=0.10, fill_price="open")

res = drv.run(MyStrategy(), 20240102, 20241231)
```

`DailyDriver` 时序（每根日线）：

1. 应用当日公司行为（拆分改份额 / 分红进现金）
2. 执行**昨日**订单（用今日 `open`；`fill_price="close"` 时用 `close`）
3. 收盘估值（原始价）
4. 用 `view.as_of = 今日` 生成**明日**订单

`res`（`BacktestResult`）：

| 字段 | 内容 |
|---|---|
| `equity` | `date, equity, cash, n_pos` |
| `fills` | `code, side, date, qty, price, notional, fee, tag` |
| `rejected` | `code, date, side, qty, reason` |
| `turnover` | 成交额（单边合计） |
| `fees` | 费用合计 |
| `actions` | 公司行为事件（供 `round_trips(..., actions=...)` 使用） |

**成本模型**：`exec_price = reference ± (spread_ticks + slippage_ticks)×tick`（reference 为 `fill_price` 选定的 open/close），对齐 tick 网格（不利方向）；
`fees` 由 profile 给（ETF 佣金默认 0.5bp/边）。`CostModel(impact_coef=…)` 可开冲击项。

## 4. 评价

```python
from myquant.metrics.performance import summary
from myquant.metrics.trades import round_trips, trade_stats
from myquant.metrics.report import write

eq = res.equity.set_index("date")["equity"]
m  = summary(eq)                    # cagr, ann_return, ann_vol, sharpe, sortino,
                                    # calmar, max_drawdown, ulcer, var95, cvar95
trips = round_trips(res.fills, actions=res.actions)
ts    = trade_stats(trips)
write("report.html", res.equity, trips, {"strategy": "my_strategy"})
```

`summary` 的 `PPY` 默认 **252**（A 股约 242，可传 `ppy=242`）。
`round_trips` 传入 `actions=res.actions` 时会按拆分/分红调整；`holding_days` 是日历天。

## 5. 验证 / 抗过拟合

```python
from myquant.validation.splits import walk_forward_splits, purged_kfold_splits, cpcv_splits
from myquant.validation.overfit import (probabilistic_sharpe, deflated_sharpe,
                                   min_track_record_length, probability_of_backtest_overfitting)
from myquant.validation.significance import newey_west_tstat, white_reality_check, spa_test
from myquant.validation.probe import permutation_test, check_lookahead

from myquant.engine.scanner import Scanner

# 参数扫描 → 收益矩阵（PBO 的输入）
grid = {"fast": [10, 20], "slow": [40, 60]}
sc = Scanner(ctx, prof, cost, cash=1_000_000.0).scan(
        lambda p: MyStrategy(**p), grid, 20220101, 20241231)
# sc.returns → T×N 收益矩阵； sc.metrics → 每配置绩效
# 然后：
#   probability_of_backtest_overfitting(sc.returns.values)
#   deflated_sharpe(sc.returns.iloc[:, k], n_trials=N)
#   newey_west_tstat(sc.returns)
```

| 模块 | 作用 |
|---|---|
| `validation/splits` | Walk-Forward / Purged K-Fold / CPCV |
| `validation/overfit` | PSR / DSR / MinTRL / PBO |
| `validation/significance` | Newey-West t / White RC / Hansen SPA |
| `validation/probe` | 随机化对照（`PermutedSignal`）+ 前视探针（`PerturbedContext`） |
| `validation/intraday_checks` | 成本压力、beta 泄漏 |
| `validation/registry` | `TrialRegistry` 试验台账（DSR 的 N） |

## 6. 组合与执行

```python
from myquant.portfolio.combo import (equal_weights, inverse_vol_weights, erc_weights,
                                correlation_filter, portfolio_returns, diversification_ratio)
from myquant.portfolio.ordersheet import build_order_sheet
from myquant.portfolio.paper import PaperBook, tracking_error
```

`build_order_sheet(target_weights, prices, equity, cash, current_qty, available_qty,
profile, cost)` → 可执行的买卖清单（整手取整、可用量约束、现金约束、**先卖后买**）。

## 7. CLI

```bash
python -m myquant.cli data status                 # 数据新鲜度
python -m myquant.cli run --code 510300.SH        # 跑一次（内置示例策略）
python -m myquant.cli run --snapshot snap-20261210  # 用不可变快照跑
python -m myquant.cli scan                        # 参数扫描 + 过拟合检验
python -m myquant.cli list                        # 历史运行
```

## 8. 注意（踩过的坑）

1. **`{}` vs `None`**：清仓 vs 不改变，语义相反。
2. **权重和 > 1** → 直接报错（旧版会"现金不足"静默缩量）。
3. **订单执行顺序**已固定：universe 排序 + **先卖后买**（否则结果依赖 set/dict 顺序）。
4. **卖出允许零股**（拆分残股），买入必须整手。
5. **`AsOfView` 不是强制的**：策略拿到 `ctx` 仍可直接 `ctx.bars(...)` 全量预载。
   要拿"保证"，只能自己不去碰 `ctx`；框架提供的是 `view` 这个**方便的正确入口**，不是沙箱。
6. **`instruments` 的 `amt60/amp60/px` 是最新快照**，历史回测别用。
7. **`adj_*` 用今天的因子算的** → 含未来拆分信息（重述）；幸存者也无法从数据里还原。
8. `summary()` 年化基准 `PPY=252`，A 股常用 242。
9. 无数据时 `DataContext.open()` 直接报错（不静默返回空表）。
10. A 股 ETF 不全是 T+1：`instruments.settlement_lag=0` 表示 T+0（债券/黄金/跨境/货币/商品期货 ETF），缺省按 T+1。
