"""日内三道检验（D11）：成本压力、beta 泄漏、捕获率红线。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from myquant.validation.intraday_checks import (beta_leakage, capture_gate,
                                           cost_verdict, cost_stress)


def test_cost_verdict_pass_drawdown():
    st = pd.DataFrame({"cost_mult": [1.0, 2.0, 3.0],
                       "t_pnl": [100_000, 20_000, -5_000],
                       "fees": [1_000, 2_000, 3_000]})
    v = cost_verdict(st, base_value=1_000_000, days=250)
    assert v["passes_times2"] is True
    assert v["passes_times3"] is True
    assert v["verdict"] == "pass"


def test_cost_verdict_fails_when_times2_negative():
    st = pd.DataFrame({"cost_mult": [1.0, 2.0],
                       "t_pnl": [50_000, -10_000], "fees": [1_000, 2_000]})
    v = cost_verdict(st, base_value=1_000_000, days=250)
    assert v["passes_times2"] is False
    assert v["verdict"] == "fail"


def test_beta_leakage_clean():
    rng = np.random.default_rng(0)
    n = 200
    idx = range(n)
    ret = pd.Series(rng.normal(0, 0.01, n), index=idx)
    pnl = pd.Series(rng.normal(0, 100, n), index=idx)      # 与收益独立
    out = beta_leakage(pnl, ret)
    assert out["leak"] is False


def test_beta_leakage_detects_disguised_beta():
    rng = np.random.default_rng(1)
    n = 300
    idx = range(n)
    ret = pd.Series(rng.normal(0, 0.01, n), index=idx)
    pnl = ret * 1e6 + pd.Series(rng.normal(0, 100, n), index=idx)   # 明显同向
    out = beta_leakage(pnl, ret)
    assert out["leak"] is True
    assert "非纯 T" in out["verdict"]


def test_capture_gate_red_card():
    assert capture_gate(0.10)["verdict"] == "pass"
    assert capture_gate(0.80)["verdict"] == "red_card"
