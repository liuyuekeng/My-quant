"""Look-ahead probe coverage and perturbed-context behavior."""
from __future__ import annotations

from myquant.data import DataContext
from myquant.validation.probe import PerturbedContext, check_lookahead


class Leaky:
    def __init__(self, ctx):
        self.bars = ctx.bars("X")            # deliberately bypasses the view

    def targets(self, view):
        future = self.bars[self.bars["date"] > view.as_of]
        return {"X": 1.0 if float(future["close"].mean()) > 15.0 else 0.0}


class Safe:
    def __init__(self, ctx):
        pass

    def lookback(self):
        return 2

    def targets(self, view):
        d = view.bars("X")
        return {"X": 1.0 if float(d["close"].iloc[-1]) > 10.05 else 0.0}


def test_perturbed_context_changes_all_future_facing_fields(data_root):
    ctx = DataContext.open(data_root)
    clean = ctx.bars("X")
    clean_factors = ctx.factor_frame(code="X")
    clean_inst = ctx.instruments()

    p = PerturbedContext(ctx, 20240103, seed=1)
    dirty = p.bars("X")
    dirty_factors = p.factor_frame(code="X")
    dirty_inst = p.instruments()

    past = clean["date"] <= 20240103
    future = clean["date"] > 20240103
    assert dirty.loc[past, "close"].tolist() == clean.loc[past, "close"].tolist()
    assert not dirty.loc[future, "close"].equals(clean.loc[future, "close"])
    assert dirty.loc[future, "volume"].mean() > clean.loc[future, "volume"].mean()

    fpast = clean_factors["date"] <= 20240103
    ffuture = clean_factors["date"] > 20240103
    assert dirty_factors.loc[fpast, "L_t"].tolist() == clean_factors.loc[fpast, "L_t"].tolist()
    assert dirty_factors.loc[ffuture, "L_t"].mean() > clean_factors.loc[ffuture, "L_t"].mean()

    assert dirty_inst["amt60"].iloc[0] > clean_inst["amt60"].iloc[0]
    assert p.universe(20240103) == ctx.universe(20240103)
    assert p.universe(20240105) != ctx.universe(20240105)


def test_check_lookahead_detects_full_history_and_accepts_view_strategy(data_root):
    ctx = DataContext.open(data_root)
    leaks = check_lookahead(Leaky, ctx, [20240103], "X")
    assert len(leaks) == 1
    assert leaks[0]["cutoff"] == 20240103
    assert check_lookahead(Safe, ctx, [20240103], "X") == []
