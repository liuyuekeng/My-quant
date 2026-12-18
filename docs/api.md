# 接口清单（按模块）

`myquant/` 下共 6 层；下面是每层的主要公开接口（签名以源码为准）。

## `myquant.data` — 数据层

### `myquant.data.context`

| 对象 | 说明 |
|---|---|
| `DataContext.open(root=None, max_cached_codes=256)` | 打开默认数据根（`MYQUANT_DATA_ROOT`，兼容 `PA_DATA_ROOT`）；缺 curated 抛 `FileNotFoundError`；默认缓存 256 个 code 的日线（`0` 关闭，`None` 不设上限） |
| `DataContext.open_snapshot(snapshot_id, root=None, max_cached_codes=256)` | 校验指纹并打开快照自己的 `data/` 数据树；`ctx.snapshot_id` 记录快照 ID |
| `ctx.calendar() → list[int]` | 交易日 |
| `ctx.instruments() → DataFrame` | 标的元数据 |
| `ctx.instrument(code) → Instrument` | 单只（`code/symbol/price_tick/list_day`） |
| `ctx.bars(code=None, freq="day", start=None, end=None) → DataFrame` | 行情（**不截断**） |
| `ctx.universe(date) → list[str]` | 当日有 bar 且 `tradable` 的标的（PIT 安全） |
| `ctx.factor(name, as_of, start=None) → Series` | `amt60` / `amp60`（滚动） |
| `ctx.factor_frame(start=None, end=None, code=None) → DataFrame` | 读取 `factors_daily` |
| `ctx.asof(date, lookback=None) → AsOfView` | **截断视图**；可声明历史窗口 |
| `ctx.cache_info()` | 日线缓存统计（命中/未命中/已缓存 code 数） |
| `ctx.clear_cache()` | 清空 bar/元数据缓存；live 数据重建后调用 |

**`AsOfView`**：`as_of`、`history_start`、`with_lookback()`、`bars()`、`universe()`、`universe_prev()`、`factor()`、`factor_frame()`、
`calendar()`、`tick_bp(code, price)`。请求 `end > as_of` 抛 `LookAheadError`；请求声明的 `lookback` 窗口之前的数据抛 `HistoryLimitError`。

`Instrument` / `LookAheadError` / `HistoryLimitError` 同模块导出。

### `myquant.data.store`

`DataPaths`、`default_paths()`（`MYQUANT_DATA_ROOT`，兼容 `PA_DATA_ROOT`）；旧的 `RAW / CURATED / META / SNAP` 仅作兼容、
`BAR_COLS`、`DAILY_PARQUET`、`MIN5_PARQUET`、`QUALITY_FILE`、`atomic_write()`。

### `myquant.data.screen`

| 对象 | 说明 |
|---|---|
| `ScreenPolicy` | 筛选假设（`capture_floor`、`safety`、`min_trades`、`order_notional`、`participation`、`bar_share`、`bars_per_day`、`lookback_days`…）|
| `build_candidates(ctx, lookback_days=250)` | 计算机会 / 成本 |
| `screen(ctx, policy, opportunity_col=…)` | 返回 `ScreenResult`（带**逐条判定理由**） |
| `refine_history(res, ctx, min_days, …)` | 对幸存者做真实覆盖校验 |
| `report(res, …)` / `save(res, path=None)` | 文本报告 / 落盘 |

### `myquant.data.build` — 构建流水线

`build_calendar`、`build_instruments`、`build_adj_factor`、`build_fund_share`、`build_nav`、
`build_nav_factor`、`build_curated_daily`、`build_curated_min5`、`build_factors_daily`、
`rebuild_curated`、`make_snapshot(root=None)`、`check_nav_factor_drift(root=None)`、`verify_snapshot(root=None)`、`run_quality`、
`run_quality_min5`。

### `myquant.data.splits` — 份额折算/分红事件识别

`Policy`、`detect_price_jumps`、`confirm_with_shares`、`build_factor`、`summarize`。

## `myquant.engine` — 回测内核

### `myquant.engine.profile`

| 对象 | 说明 |
|---|---|
| `Fee` | `commission/tax/other`，`.total` |
| `MarketProfile` | 市场规则协议（`settlement_lag`/`lot_size`/`price_tick`/`price_limits`/`fees`…）|
| `AStockETFProfile.from_instruments(instruments, trading_days, commission_bp=0.5, settlement_lags=None)` | A 股 ETF 实现（100 份/手、印花税 0；支持按标的配置 T+0/T+1）|
| `T0PaperProfile` | 仅测试用的 T+0 纸面市场 |

### `myquant.engine.ledger`

`Ledger(cash, profile)`：`buy` / `sell` / `available` / `qty` / `equity` / `apply_action(s)` /
`positions` / `fills` / `rejected` / `dividends` / `check_invariant`。lot 级、FIFO 可用性、移动加权成本。

### `myquant.engine.order`

`Order(code, side, qty, kind="market", limit=None, tif=1, tag="")`、`OrderBook`（同一 bar 同一标的一单）、
`FillResult`、`try_fill(order, bar, profile, cost, prev_close, participation=0.1, mode="touch", fill_price="open")`。
**卖出允许零股；买入必须整手。**

### `myquant.engine.cost`

`CostModel(spread_ticks=0.5, slippage_ticks=0.5, impact_coef=0.0, extra_slippage_bp=0.0)`：
`exec_price(...)`（tick 网格、不利方向取整）、`fees(...)`、`total(...)`；`round_trip_cost_bp(tick_bp, commission_bp)`。

### `myquant.engine.rules`

`Bar(code, date, open, high, low, close, volume, amount, tradable=True)`、`reject_reason(bar, side, profile, prev_close)`
（停牌 / 不可交易 / 涨跌停）、`max_qty_by_liquidity(bar, price, participation)`。

### `myquant.engine.actions`

`load_actions(calendar, paths=None)` → `{code: {date: [(kind, ratio, cash_per_share)]}}`（kind = `split` / `dividend`）。

### `myquant.engine.strategy`

`Strategy`（Protocol：`name`、`params`、`lookback()`、`param_space()`、`targets(view)`；`lookback()` 会限制传给策略的 `AsOfView` 历史窗口）、
`derive_param_space(model_cls, n=5)`（从 pydantic 模型推导参数网格）、`SampleStrategy`（示例）。

### `myquant.engine.drivers`

| 对象 | 说明 |
|---|---|
| `DailyDriver(ctx, profile, cost=None, cash=1e6, participation=0.1, fill_price="open", fill_mode="touch", share_cache=None)` | 日频驱动（`fill_price` 可选 `open`/`close`） |
| `.run(strategy, start, end) → BacktestResult` | `equity / fills / rejected / turnover / fees / actions` |
| `IntradayDriver(ctx, profile, cost=None, code=…, base_qty=0, participation=0.1, no_new_after=1430, stop_model="trigger", …)` | 日内 BaseHold-T 驱动（使用日线昨收/`tradable` 做涨跌停与停牌检查，并按 profile 结算延迟限制当日可卖底仓） |
| `StopOrder` | 触价单（在 `myquant.engine.drivers.intraday`） |

### `myquant.engine.scanner`

`Scanner(ctx, profile, cost, cash, fill_price).scan(factory, grid, start, end, workers=1) → ScanResult`
（`returns` T×N、`metrics`、`grid`）；`expand_grid`、`sensitivity_table`、`peak_fragility`。

### `myquant.engine.risk`

`StopLossWrapper`（策略层止损/止盈）、`StopRecord`。

## `myquant.metrics` — 评价

- `performance`：`to_returns`、`ann_return`、`cagr`、`ann_vol`、`sharpe`、`downside_vol`、`sortino`、
  `drawdown_series`、`max_drawdown`、`max_drawdown_duration`、`calmar`、`ulcer`、`var_cvar`、`summary`
- `trades`：`RoundTrip`、`round_trips(fills, actions=None)`（传入 `actions` 时按拆分/分红调整）、`trade_stats(trips)`
- `intraday`：`t_round_trips`、`excursions`、`by_session`、`exposure_stats`、`t_summary`
- `risk`：`stop_slippage`
- `report`：`render`、`write(path, equity, trades=None, meta=None)`（自包含 HTML/SVG）

## `myquant.validation` — 验证

| 模块 | 接口 |
|---|---|
| `splits` | `walk_forward_splits`、`purged_kfold_splits`、`cpcv_splits`、`n_paths` |
| `overfit` | `probabilistic_sharpe`、`deflated_sharpe`、`min_track_record_length`、`probability_of_backtest_overfitting`、`bh_fdr` |
| `significance` | `newey_west_tstat`、`white_reality_check`、`spa_test` |
| `probe` | `PermutedSignal`、`permutation_test`、`p_value_vs_random`、`PerturbedContext`、`check_lookahead` |
| `intraday_checks` | `cost_stress`、`cost_verdict`、`beta_leakage`、`capture_gate`、`daily_gate` |
| `registry` | `TrialRegistry`、`config_hash` |

## `myquant.portfolio` — 组合与执行

- `combo`：`equal_weights`、`inverse_vol_weights`、`erc_weights`、`correlation_filter`、
  `portfolio_returns`、`diversification_ratio`
- `ordersheet`：`build_order_sheet(target_weights, prices, equity, cash, current_qty, available_qty, profile, cost, min_trade_notional=0.0)`、`OrderSheet`
- `paper`：`PaperBook`、`PaperTrade`、`tracking_error`

## `myquant.runs`

`new_run_id`、`save`、`load`、`list_runs`（落盘 `runs/<run_id>/{equity,trades,meta}`；CLI 的 meta 含 `data_root`、`snapshot`、`config`、`config_hash`、`commit`、`generated_at`）。

## `myquant.cli`

`python -m myquant.cli {data status | run | scan | list}`；`run`/`scan` 支持 `--snapshot <id>`。
