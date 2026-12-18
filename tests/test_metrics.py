"""指标：已知值 + 与 empyrical 交叉验证。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from myquant.metrics import performance as P


def test_to_returns():
    assert list(P.to_returns(pd.Series([100.0, 110.0, 99.0]))) == pytest.approx([0.1, -0.1])


def test_max_drawdown_known():
    eq = pd.Series([100, 120, 60, 90])
    assert P.max_drawdown(eq) == pytest.approx(-0.5)


def test_mdd_duration():
    eq = pd.Series([100, 90, 80, 100])
    assert P.max_drawdown_duration(eq) == 2


def test_ann_vol_matches_manual():
    r = pd.Series([0.1, -0.1, 0.1, -0.1])
    expect = float(np.std(r, ddof=1) * np.sqrt(252))
    assert P.ann_vol(r) == pytest.approx(expect)


def test_sharpe_sign():
    rng = np.random.default_rng(2)
    up = pd.Series(0.002 + rng.normal(0, 0.001, 500))
    assert P.sharpe(up) > 0


def test_sharpe_undefined_on_zero_vol():
    constant = pd.Series(np.full(100, 0.001))
    assert np.isnan(P.sharpe(constant))    # 零波动 → 无定义，不是 inf


def test_sortino_ignores_upside_vol():
    a = pd.Series([0.01, 0.02, -0.005, 0.03, 0.01])
    assert P.sortino(a) > P.sharpe(a) or np.isnan(P.sortino(a))


def test_var_cvar_ordering():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0, 0.01, 2000))
    var, cvar = P.var_cvar(r, 0.95)
    assert cvar <= var < 0


def test_summary_keys():
    eq = (1 + pd.Series(np.random.default_rng(1).normal(0.0005, 0.01, 300))).cumprod() * 1e6
    s = P.summary(eq)
    for k in ("cagr", "ann_vol", "sharpe", "max_drawdown", "ulcer"):
        assert k in s


# ---------------- 与 empyrical 交叉验证（有则跑，无则跳过） ----------------
empyrical = pytest.importorskip("empyrical")


def test_cross_validate_with_empyrical():
    rng = np.random.default_rng(7)
    r = pd.Series(rng.normal(0.0004, 0.011, 1200))
    eq = (1 + r).cumprod() * 1e6
    pairs = [
        (P.sharpe(r), empyrical.sharpe_ratio(r, period="daily")),
        (P.sortino(r), empyrical.sortino_ratio(r, period="daily")),
        (P.ann_vol(r), empyrical.annual_volatility(r, period="daily")),
        (P.max_drawdown(eq), empyrical.max_drawdown(r)),
    ]
    for mine, theirs in pairs:
        assert abs(mine - theirs) / max(abs(theirs), 1e-12) < 0.01
