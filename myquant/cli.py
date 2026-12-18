"""命令行入口：python -m myquant.cli <command>

设计原则：帮助信息自解释、错误提示可执行、配置错误立即报出。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd


# ------------------------------------------------------------------ 策略
class MAStrategy:
    """内置示例策略：MA(fast/slow) 择时，满仓或空仓。

    The strategy reads only through the as-of view; it never preloads the full
    price history.  `lookback` tells the engine how much history it needs.
    """

    name = "ma"

    def __init__(self, code: str, fast: int, slow: int):
        self.code, self.fast, self.slow = code, fast, slow

    def lookback(self) -> int:
        return self.slow + 1

    def targets(self, view):
        d = view.bars(self.code)
        if len(d) < self.slow + 1:
            return None
        w = d.sort_values("date")["adj_close"].to_numpy()
        return {self.code: 1.0} if w[-self.fast:].mean() > w[-self.slow:].mean() else {}


def _ctx(snapshot=None):
    from myquant.data import DataContext
    return DataContext.open_snapshot(snapshot) if snapshot else DataContext.open()


def _driver(ctx, cash=1_000_000.0):
    from myquant.engine import AStockETFProfile
    from myquant.engine.cost import CostModel
    from myquant.engine.drivers import DailyDriver
    prof = AStockETFProfile.from_instruments(ctx.instruments(),
                                             trading_days=ctx.calendar())
    return DailyDriver(ctx, prof, CostModel(spread_ticks=0.5, slippage_ticks=0.5),
                       cash=cash, fill_price="open")


# ------------------------------------------------------------------ 命令
def cmd_data_status(args) -> int:
    ctx = _ctx()
    cal = ctx.calendar()
    inst = ctx.instruments()
    daily = ctx.bars(start=cal[-1], end=cal[-1])
    print(f"交易日历      {len(cal)} 天，{cal[0]} ~ {cal[-1]}")
    print(f"标的数        {len(inst)} 只（price_tick={inst.price_tick.unique().tolist()}）")
    print(f"最新交易日     {cal[-1]}，当日有 bar {daily['code'].nunique()} 只")
    snaps = sorted(ctx.paths.snapshots.glob("snap-*"))
    print(f"快照数        {len(snaps)}，最新 {snaps[-1].name if snaps else '—'}")
    trust = Path("runs")
    print(f"运行存档      {len(list(trust.glob('run-*'))) if trust.exists() else 0} 个")
    return 0


def cmd_run(args) -> int:
    from myquant.metrics.report import write as write_report
    from myquant.metrics.trades import round_trips, trade_stats
    from myquant.metrics.performance import summary
    from myquant.validation.registry import config_hash
    from myquant import runs

    ctx = _ctx(args.snapshot)
    if args.fast >= args.slow:
        print(f"参数非法：fast({args.fast}) 必须小于 slow({args.slow})", file=sys.stderr)
        return 2
    strat = MAStrategy(args.code, args.fast, args.slow)
    res = _driver(ctx, args.cash).run(strat, args.start, args.end)

    eq = res.equity
    m = summary(eq.set_index("date")["equity"])
    trips = round_trips(res.fills, actions=res.actions)
    ts = trade_stats(trips)
    run_id = args.run_id or runs.new_run_id()
    config = {"strategy": "ma", "code": args.code, "fast": args.fast,
              "slow": args.slow, "start": args.start, "end": args.end,
              "cash": args.cash, "snapshot": ctx.snapshot_id}
    meta = {"strategy": f"ma{args.fast}/{args.slow} {args.code}",
            "code": args.code, "start": args.start, "end": args.end,
            "fast": args.fast, "slow": args.slow, "cash": args.cash,
            "data_root": str(ctx.root), "snapshot": ctx.snapshot_id,
            "config": config, "config_hash": config_hash(config),
            "commit": runs.git_commit(),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "metrics": {k: float(v) for k, v in m.items() if isinstance(v, (int, float))},
            "trades": {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in ts.items()}}
    d = runs.save(run_id, eq, res.fills, meta)
    if args.report:
        p = write_report(Path(d) / "report.html", eq, trips, meta)
        print(f"报告  {p}")
    print(f"run   {run_id}")
    print(f"  年化 {m['cagr']:.2%} | Sharpe {m['sharpe']:.3f} | MaxDD {m['max_drawdown']:.2%}")
    print(f"  成交 {len(res.fills)} 笔 | 回合 {len(trips)} | 费用 {res.fees:,.0f}")
    return 0


def cmd_list(args) -> int:
    from myquant import runs
    df = runs.list_runs()
    if df.empty:
        print("还没有运行记录。先跑：myquant run --code 510300.SH")
        return 0
    print(df.head(args.limit).to_string(index=False))
    return 0


def cmd_scan(args) -> int:
    from myquant.engine.scanner import Scanner, peak_fragility, sensitivity_table
    from myquant.engine import AStockETFProfile
    from myquant.engine.cost import CostModel
    from myquant.validation import (deflated_sharpe, probability_of_backtest_overfitting)
    from myquant.validation.registry import TrialRegistry

    ctx = _ctx(args.snapshot)
    prof = AStockETFProfile.from_instruments(ctx.instruments(),
                                             trading_days=ctx.calendar())
    sc = Scanner(ctx, prof, CostModel(spread_ticks=0.5, slippage_ticks=0.5),
                 cash=args.cash)
    grid = {"fast": args.fast, "slow": args.slow}
    bad = [g for g in __import__("itertools").product(args.fast, args.slow) if g[0] >= g[1]]
    if bad:
        print(f"跳过退化组合 {len(bad)} 个（fast ≥ slow 会永不交易）：{bad[:3]}...")
    t0 = time.time()
    res = sc.scan(lambda p: MAStrategy(args.code, p["fast"], p["slow"]),
                  grid, args.start, args.end,
                  invalid=lambda p: p["fast"] >= p["slow"])
    best = res.best("sharpe")
    pbo = probability_of_backtest_overfitting(res.returns.to_numpy(),
                                              n_blocks=8, max_combos=500)
    reg = TrialRegistry()
    trial_config = {"code": args.code, "start": args.start, "end": args.end,
                    "cash": args.cash, "snapshot": ctx.snapshot_id}
    for i, g in enumerate(res.grid):
        reg.log({**trial_config, **g}, {"sharpe": float(res.metrics.iloc[i]["sharpe"])},
                strategy=f"ma-{args.code}")
    N = reg.n_trials(f"ma-{args.code}")
    dsr = deflated_sharpe(res.returns[best["_id"]].dropna().to_numpy(), n_trials=N)
    tab = sensitivity_table(res.metrics, res.grid, "fast", "slow", "sharpe")

    print(f"配置 {res.n_configs} 个，耗时 {time.time()-t0:.1f}s")
    print(f"最优 fast={best['fast']} slow={best['slow']} Sharpe={best['sharpe']:.3f}")
    print(f"PBO = {pbo['pbo']:.2f}（>0.5 判死）")
    print(f"尝试次数 N={N} → DSR = {dsr:.3f}（<0.95 判死）")
    print(f"孤峰度 = {peak_fragility(tab):.2f}（0=高原，1=孤峰）")
    print("\n敏感性（Sharpe）:")
    print(tab.round(3).to_string())
    verdict = "可行" if (pbo["pbo"] < 0.5 and dsr > 0.95) else "判死"
    print(f"\n结论：{verdict}")
    return 0


# ------------------------------------------------------------------ 入口
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="myquant", description="ETF 策略研究工作台")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("data", help="数据相关")
    ssub = s.add_subparsers(dest="sub", required=True)
    ssub.add_parser("status", help="数据新鲜度与覆盖").set_defaults(func=cmd_data_status)

    r = sub.add_parser("run", help="跑一次回测")
    r.add_argument("--code", default="510300.SH")
    r.add_argument("--fast", type=int, default=10)
    r.add_argument("--slow", type=int, default=30)
    r.add_argument("--start", type=int, default=20200102)
    r.add_argument("--end", type=int, default=20231229)
    r.add_argument("--cash", type=float, default=1_000_000.0)
    r.add_argument("--run-id", default=None)
    r.add_argument("--snapshot", default=None, help="使用某个不可变快照")
    r.add_argument("--report", action="store_true", help="同时生成 HTML 报告")
    r.set_defaults(func=cmd_run)

    sc = sub.add_parser("scan", help="参数扫描 + 过拟合检验")
    sc.add_argument("--code", default="510300.SH")
    sc.add_argument("--fast", type=int, nargs="+", default=[5, 10, 20])
    sc.add_argument("--slow", type=int, nargs="+", default=[30, 60, 120])
    sc.add_argument("--start", type=int, default=20200102)
    sc.add_argument("--end", type=int, default=20231229)
    sc.add_argument("--cash", type=float, default=1_000_000.0)
    sc.add_argument("--snapshot", default=None, help="使用某个不可变快照")
    sc.set_defaults(func=cmd_scan)

    l = sub.add_parser("list", help="列出历史运行")
    l.add_argument("--limit", type=int, default=20)
    l.set_defaults(func=cmd_list)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except FileNotFoundError as e:
        print(f"数据不可用：{e}", file=sys.stderr)
        return 3
    except Exception as e:  # noqa: BLE001
        print(f"错误：{type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
