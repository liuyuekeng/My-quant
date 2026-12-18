"""各策略族的筛选政策（集中声明，便于审计与复用）。

每个政策里的数字都是**研究假设**，必须能被追问"为什么是这个值"。
改任何一个都要在实验记录里写明理由。
"""
from __future__ import annotations

from .data.screen import ScreenPolicy

# 日内 5min 策略（ORB 等）：机会 = 日内振幅
INTRADAY_5M = ScreenPolicy(
    name="intraday-5m",
    capture_floor=0.15,
    safety=1.0,
    min_trades=300,
    trades_per_day=0.5,
    order_notional=200_000,
    participation=0.10,
    bar_share=0.50,
    lookback_days=250,
)

# 日频策略：机会 = 日均绝对收益
DAILY = ScreenPolicy(
    name="daily",
    capture_floor=0.05,
    safety=1.0,
    min_trades=200,
    trades_per_day=0.1,
    order_notional=200_000,
    participation=0.10,
    bar_share=1.0,
    lookback_days=250,
)

POLICIES = {p.name: p for p in (INTRADAY_5M, DAILY)}
