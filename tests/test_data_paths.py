"""Data-root injection, immutable snapshots, and lookback-limited views."""
from __future__ import annotations

import pytest

from myquant.data import DataContext, HistoryLimitError
from myquant.data.build import make_snapshot, verify_snapshot
from myquant.data.store import default_paths
from myquant.engine import AStockETFProfile
from myquant.engine.actions import load_actions
from myquant.engine.cost import CostModel
from myquant.engine.drivers.daily import DailyDriver

DATES = [20240102, 20240103, 20240104, 20240105]


def test_custom_root_is_honoured(data_root):
    ctx = DataContext.open(data_root)
    assert ctx.root == data_root.resolve()
    assert ctx.calendar() == DATES
    assert ctx.bars("X")["close"].tolist() == [10.0, 10.1, 10.2, 10.3]


def test_default_paths_reads_environment_dynamically(monkeypatch, data_root):
    monkeypatch.delenv("PA_DATA_ROOT", raising=False)
    monkeypatch.setenv("MYQUANT_DATA_ROOT", str(data_root))
    assert default_paths().root == data_root.resolve()
    assert DataContext.open().root == data_root.resolve()


def test_snapshot_is_isolated_and_keeps_old_actions(data_root, write_data):
    sid = "snap-v1"
    manifest = make_snapshot(sid, root=data_root)
    assert "meta/nav_adj.parquet" in {f["path"] for f in manifest["files"]}

    # Simulate a rebuild using atomic replacement; snapshot hard links must not
    # follow the new inode.
    write_data(data_root, closes=[20.0] * len(DATES),
               nav_adj=[1.0, 1.1, 1.1, 1.1], accum_dist=[0.0, 0.1, 0.0, 0.0])

    current = DataContext.open(data_root)
    snap = DataContext.open_snapshot(sid, root=data_root)
    assert current.snapshot_id is None
    assert snap.snapshot_id == sid
    assert current.bars("X")["close"].tolist() == [20.0] * len(DATES)
    assert snap.bars("X")["close"].tolist() == [10.0, 10.1, 10.2, 10.3]
    assert verify_snapshot(sid, root=data_root)["snapshot_id"] == sid

    current_actions = load_actions(current.calendar(), paths=current.paths)
    snap_actions = load_actions(snap.calendar(), paths=snap.paths)
    assert 20240103 in current_actions["X"]
    assert snap_actions == {}


def test_asof_view_lookback_is_enforced(data_root):
    ctx = DataContext.open(data_root)
    view = ctx.asof(20240104, lookback=2)
    assert view.history_start == 20240103
    assert view.bars()["date"].tolist() == [20240103, 20240104]
    with pytest.raises(HistoryLimitError):
        view.bars(start=20240102)
    # No declaration means the historical window is unchanged.
    assert ctx.asof(20240104).bars()["date"].tolist() == [20240102, 20240103, 20240104]


def test_daily_driver_passes_strategy_lookback_to_view(data_root):
    seen = []

    class Bounded:
        name = "bounded"

        def lookback(self):
            return 2

        def targets(self, view):
            seen.append((view.as_of, view.lookback, view.history_start))
            return None

    ctx = DataContext.open(data_root)
    profile = AStockETFProfile.from_instruments(ctx.instruments(),
                                                trading_days=ctx.calendar())
    driver = DailyDriver(ctx, profile, CostModel(spread_ticks=0, slippage_ticks=0))
    driver.run(Bounded(), DATES[0], DATES[-1])
    # The driver asks for targets on every day except the final one.
    assert seen == [(20240102, 2, 20240102), (20240103, 2, 20240102),
                    (20240104, 2, 20240103)]
