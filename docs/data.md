# 数据契约

框架只读 **Parquet**。目录固定为四层，但**内容可以是你自己的数据**。

## 目录

```
<DATA_ROOT>/
├── raw/                原始落地（只追加，永不改写）—— 可选
│   ├── daily/<code>.parquet
│   ├── min5/<code>__<year>.parquet
│   └── universe.parquet
├── meta/
│   ├── calendar.parquet
│   ├── instruments.parquet
│   ├── nav_adj.parquet
│   ├── nav_factor.parquet
│   ├── adj_factor.parquet
│   └── fund_share.parquet
├── curated/
│   ├── bars_daily/year=YYYY.parquet      （hive 分区）
│   ├── bars_min5/year=YYYY.parquet
│   ├── factors_daily.parquet
│   └── _quality*.parquet
└── snapshots/snap-*/
    ├── manifest.json        # sha256 清单
    └── data/               # 不可变数据树（硬链接或副本）
```

**根目录**默认是 `<repo>/data`；也可用环境变量 `MYQUANT_DATA_ROOT` 指定（旧变量 `PA_DATA_ROOT` 仍兼容）：

```bash
export MYQUANT_DATA_ROOT=/data/my-etf-data
```

`DataContext` 默认按 code 缓存日线（最多 256 个 code；`0` 关闭、`None` 不设上限），并在缓存条目中保存
排序后的 `date` 数组，窄窗口切片用 `np.searchsorted` 定位；这只是读取优化，不会放宽
`AsOfView` 的 `as_of`/`lookback` 边界。live 数据重建后调用 `ctx.clear_cache()` 或重新打开，
或直接使用不可变快照。

## 必需 / 可选

| 文件 | 必需性 | 用途 |
|---|---|---|
| `meta/calendar.parquet` | **必需** | 交易日历（`DataContext.calendar()`） |
| `meta/instruments.parquet` | **必需** | 标的元数据（`price_tick` / `limit_pct` / `list_day`） |
| `curated/bars_daily/` | **必需** | 日线行情（回测主表） |
| `meta/nav_adj.parquet` | 强烈建议 | 分红 / 份额折算 → 公司行为（否则除权日净值假跌） |
| `curated/bars_min5/` | 日内才需要 | 5 分钟行情（`tradable` 以日线为准） |
| `curated/factors_daily.parquet` | 筛选才需要 | `amp60` / `amt60` / `tick_bp` |
| `meta/nav_factor.parquet` | 构建时用 | NAV 复权因子（`build_nav_factor`） |
| `raw/` | 构建时用 | 原始数据 |

## 表结构

### `meta/calendar.parquet`

| 列 | 类型 | 含义 |
|---|---|---|
| `date` | int64 | 交易日，`YYYYMMDD` |

### `meta/instruments.parquet`

| 列 | 类型 | 含义 |
|---|---|---|
| `code` | str | 代码，如 `510300.SH` / `159915.SZ` |
| `symbol` | str | 名称 |
| `security_status` | str | 状态（空串 = 正常） |
| `price_tick` | float | 最小变动价位（ETF 通常 0.001） |
| `list_day` | int | 上市日 `YYYYMMDD` |
| `pre_close` | float | 参考昨收 |
| `high_limited` / `low_limited` | float | 涨跌停价（快照） |
| `limit_pct` | float | 涨跌幅限制（0.1 / 0.2） |
| `settlement_lag` | int | 可选：0 = T+0（债券/黄金/跨境/货币/商品期货 ETF），1 = T+1（默认） |
| `amt60` / `amp60` / `px` | float | **最新快照**的成交额/振幅/价格（⚠️ 见「前视」一节） |
| `data_start` | date | 数据起始日 |

`AStockETFProfile.from_instruments(...)` 读取 `price_tick`、`limit_pct`，以及可选的
`settlement_lag`（缺省按 T+1）。

### `curated/bars_daily/year=YYYY.parquet`

按年 hive 分区（同目录下 `year=2013.parquet` …）。列：

| 列 | 类型 | 含义 |
|---|---|---|
| `code` | str | 代码 |
| `date` | int64 | `YYYYMMDD` |
| `ts` | datetime64 | 时间戳 |
| `open` `high` `low` `close` | float | **原始价**（未复权） |
| `volume` | int64 | 成交量（份） |
| `amount` | float | 成交额（元） |
| `nav_factor` | float | NAV 复权因子 |
| `total_factor` | float | 总复权因子（`adj_* = raw × total_factor`） |
| `adj_factor` | float | 复权因子（留存列） |
| `split_mult` | float | 份额折算倍数 |
| `adj_open` `adj_high` `adj_low` `adj_close` | float | **后复权价** |
| `tradable` | bool | 当日可交易标志 |

**口径**：
- 成交/估值用**原始价** `open/high/low/close`；
- 复权价 `adj_*` 只用于**算信号 / 做研究统计**（含分红再投资）；
- `total_factor` 来自 NAV 因子（或 `split_mult` 兜底）；
- `tradable=False` 的行表示停牌/异常，撮合会拒单。

### `curated/bars_min5/year=YYYY.parquet`

包含 `date`、价格/成交量、`total_factor` 与 `adj_*` 列，按 `ts`（5 分钟 timestamp）排序、按年分区；
不产出 `nav_factor`、`split_mult`、`adj_factor` 与 `tradable`。日内检查的 `tradable` 取日线。

### `curated/factors_daily.parquet`

| 列 | 类型 | 含义 |
|---|---|---|
| `code` | str | 代码 |
| `date` | int64 | `YYYYMMDD` |
| `L_t` | float | 日内路径长度（bp；排除隔夜跳空，优先用 `adj_close`） |
| `amt60` | float | 60 日均成交额（rolling mean，至少 20 日） |
| `amp60` | float | 60 日振幅中位数 `(high−low)/close`（rolling median，至少 20 日） |
| `tick_bp` | float | `tick/close × 1e4` |
| `close` | float | 收盘价（原始） |

### `meta/nav_adj.parquet`（公司行为来源）

| 列 | 含义 |
|---|---|
| `code` `date` | 主键 |
| `nav_adj` | 复权净值 |
| `is_ex_div` | 是否除权除息 |
| `accum_dist` | 累计分红（由因子变化推导送股/分红） |

`myquant/engine/actions.py::load_actions` 从这里**重建事件**：`accum_dist` 增加 → 分红（现金），
`nav_adj` 突变 → 份额折算（次日生效）。

### `meta/nav_factor.parquet`

| 列 | 含义 |
|---|---|
| `code` | 代码 |
| `eff_date` | 生效日 |
| `factor` | 复权因子（阶梯） |

### `meta/fund_share.parquet`（可选）

份额变动表（`FUND_SHARE` / `CHANGE_DATE` / `TOTAL_SHARE` …）——只有研究规模时用。

### `raw/`

原始落地（只追加，可重建 curated）。若你要**自行更新**，提供：

```
raw/daily/<code>.parquet                      列：code, kline_time, open, high, low, close, volume, amount
raw/min5/<code>__<year>.parquet                同上（kline_time 为 5 分钟时间戳）
raw/universe.parquet                          列：code, amt60, amp60, px, last, data_start, rank
```

## 复权口径

```
adj_open/high/low/close = open/high/low/close × total_factor
total_factor  ← nav_factor（来自 NAV）/ split_mult（份额折算）
```

- 涨跌停、成交价、估值：**原始价**；
- 信号、统计：**`adj_*`**；
- 公司行为（分红/拆分）由 `nav_adj` 重建（`myquant/engine/actions.py`），
  引擎的账本据此调整份额 / 现金 —— **不要再用 `adj_*` 去算成交和估值**，否则分红算两次。

## 如何提供自己的数据（三条路）

### A. 直接准备 curated（最省事）

只准备 `meta/calendar`、`meta/instruments`、`curated/bars_daily`（含 `adj_*`、`tradable`）即可跑；

```python
ctx = DataContext.open()         # 读 MYQUANT_DATA_ROOT（或 PA_DATA_ROOT）
```

（要算池子，再加 `curated/factors_daily`；要日内，再加 `bars_min5`；要公司行为，加 `meta/nav_adj`。）

### B. 走构建流水线

`myquant.data.build` 把 raw → meta / curated 全离线跑完（不碰接口）：

```python
from myquant.data import build

build.build_calendar()          # raw/ → meta/calendar
build.build_curated_daily()     # raw/daily → curated/bars_daily（+ 因子/质量门禁）
build.build_factors_daily()     # curated.bars_daily → factors_daily
build.rebuild_curated()         # 日线 + 5min + 因子（全量重建）
build.make_snapshot()           # 生成不可变数据树 + manifest
```

### C. 快照

`make_snapshot()` 把当前元数据与 curated 数据硬链接（文件系统不支持时复制）
到 `snapshots/snap-*/data/`，并写 `manifest.json`。之后重建 live 数据不会改动
快照里的 inode，因此 `open_snapshot` 读的是真正固定的历史数据，而不是当前数据。

```python
DataContext.open_snapshot("snap-20261210")   # 校验指纹并打开快照自己的 data/
```

旧格式（只有 manifest、没有 `data/`）的快照需要重新生成；`open_snapshot` 会明确报错。

## 前视（重要）

**框架无法把数据变成"point-in-time"。** 请知晓：

| 项 | 说明 |
|---|---|
| `adj_*` | 用**今天的**复权因子算 → 历史价里含以后才发生的拆分信息（重述） |
| `instruments` 的 `amt60`/`amp60`/`px` | **最新快照** —— 历史任何一天用它 = 前视 |
| 标的池 | 通常是**今天还在**的标的 → 幸存者偏差（退市的不在） |
| `universe(as_of)` | 当日有 bar 且 `tradable` 的标的（**这一项是 PIT 安全的**） |
| `AsOfView` | `end > as_of` 抛 `LookAheadError`；超过 `lookback` 窗口的历史抛 `HistoryLimitError`，但**只对走 view 的调用生效** |

严格的"无前视"需要 **point-in-time 原始数据**（当时的复权因子、退市名单、成分），
本框架不提供；只能靠纪律 + 探针（`myquant.validation.probe`）降风险。
