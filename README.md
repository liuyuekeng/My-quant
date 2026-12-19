# My Quant

**My Quant** — A 股场内 ETF 的回测 / 验证框架（纯代码库；**不含数据、不含策略实现**）。

```
数据层      AsOfView 前视守卫 · DataContext · 构建/筛选/切分
回测引擎    lot 级账本 · T+0/T+1 · tick 网格成本 · 涨跌停/停牌/参与率 · 双驱动
评价       绩效指标 · 按笔统计 · 月表 · 自包含 HTML 报告
验证       切分（WF/PurgedKF/CPCV）· 过拟合（PSR/DSR/PBO）· 显著性 · 前视探针 · 试验台账
组合执行   权重方案 · 下单清单（整手/可用量/现金约束）· 纸面跟踪
```

## 安装

```bash
pip install -e .            # 或 pip install -r requirements.txt 后源码使用
```

依赖：`pandas numpy pyarrow pydantic scipy`（Python ≥ 3.11）。

## 数据（不随库分发）

框架只读 Parquet，**任何符合契约的数据集都可以**。
默认读 `<repo>/data`，或用环境变量指向别处：

```bash
export MYQUANT_DATA_ROOT=/path/to/your/data   # 旧变量 PA_DATA_ROOT 仍兼容
```

目录结构与每张表的字段见 [docs/data.md](docs/data.md)。

## 最小示例

```python
from myquant.data import DataContext
from myquant.engine import AStockETFProfile
from myquant.engine.cost import CostModel
from myquant.engine.drivers import DailyDriver

class AlwaysHold:
    """示例：满仓持有单只 ETF（只是为了展示协议，不是研究结论）。"""
    name = "example"
    def lookback(self): return 1
    def param_space(self): return {}
    def targets(self, view): return {"510300.SH": 1.0}

ctx = DataContext.open()
prof = AStockETFProfile.from_instruments(ctx.instruments(), trading_days=ctx.calendar())
res = DailyDriver(ctx, prof, CostModel(), cash=1_000_000.0).run(AlwaysHold(), 20240102, 20241231)

print(res.equity.tail())          # date, equity, cash, n_pos
print(res.fills.head())           # 成交明细
print(res.rejected.head())        # 拒单明细（原因）
```

## 目录结构

```
myquant/
├── data/         数据层：store / context（AsOfView）/ build / screen / splits
├── engine/       回测内核：profile / ledger / order / cost / rules / actions /
│                 risk / strategy / scanner / parallel / drivers
├── metrics/      评价：performance / trades / intraday / risk / report
├── validation/   验证：splits / overfit / significance / probe / intraday_checks / registry
├── portfolio/    组合与执行：combo / ordersheet / paper
├── cli.py        命令行（data status / run / scan / list）
├── runs.py       运行存档
└── screen_policies.py  筛选政策的集中声明
tests/            基于合成数据的单元/回归测试（不需要真实数据）
benchmarks/       读取缓存与窄窗口切片基准（python -m benchmarks.read_cache）
docs/             usage.md · data.md · api.md
```

## 文档

| 文档 | 内容 |
|---|---|
| [docs/usage.md](docs/usage.md) | 怎么用：接策略、跑回测、做验证、接数据 |
| [docs/data.md](docs/data.md) | 数据契约：目录、字段、复权口径、如何提供数据 |
| [docs/api.md](docs/api.md) | 接口清单（按模块） |

## 测试

```bash
pytest -q          # 纯单元测试，不依赖真实数据；empyrical 为可选交叉验证依赖
```

`tests/` 自带合成数据回归测试；真实行情/完整数据上的集成测试未随库分发，
在接好数据后可自行按同样方式补充。

## 不在本库内

- **策略实现**（只保留 `myquant.engine.strategy.Strategy` 协议与 `SampleStrategy` 模板）
- **数据**（任何 `.parquet` 都不入库）
- 研究文档、回测结果、报告

## 免责声明

仅供研究与教育用途，不构成投资建议。回测结果不代表未来收益。
