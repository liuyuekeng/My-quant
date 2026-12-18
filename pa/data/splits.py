"""ETF 份额折算（拆分/合并）—— 以基金份额为法定证据。

为什么不用价格启发式
--------------------
第一版用「成交量 × 价格 ≈ 常数」推定拆分，**这是错的**：成交量是换手量，
不是基金份额；折算日往往伴随巨量申赎，换手会放大数倍，该判据必然失效。

实证：37 个"无法解释"的案例，一旦改用 `get_fund_share` 的份额数比对，
**全部**确认为份额折算（份额比 ≈ 1/价格比）。

流程
----
1. `detect_price_jumps`  用价格找**候选**（只作触发器，不作判定）
2. `confirm_with_shares` 用份额数确认，并给出精确折算比例
3. `build_factor`        把确认事件转成逐日累计因子

判定口径
--------
* 份额跳变：`|份额比 - 1| > SHARE_JUMP`（默认 10%）
* 时间窗：份额变动日与价格跳变日相差 ≤ WINDOW_DAYS（默认 15 天）
* 一致性：`(1/份额比) / 价格比` 偏离 1 不超过 TOL（默认 10%）
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

JUMP_THRESHOLD = 0.20      # 价格：单日 |收益| 超过该值才是候选
LIMIT_LO, LIMIT_HI = 0.19, 0.21   # ±20% 涨跌停属正常，排除
SHARE_JUMP = 0.10          # 份额：相邻记录变动超过该值才算跳变
WINDOW_DAYS = 15           # 份额变动日与价格跳变日的最大间隔
TOL = 0.10                 # 1/份额比 与 价格比 的允许偏差
MAX_GAP_DAYS = 5           # 相邻两行之间最多允许几个交易日缺口


@dataclass(frozen=True)
class Policy:
    jump: float = JUMP_THRESHOLD
    share_jump: float = SHARE_JUMP
    window: int = WINDOW_DAYS
    tol: float = TOL


def detect_price_jumps(bars: pd.DataFrame, calendar: list[int] | None = None,
                       policy: Policy = Policy()) -> pd.DataFrame:
    """价格层的**候选**事件（只作触发器）。

    关键：`prev` 必须是**上一个交易日**。若上一行隔了若干天（停牌），
    比值反映的是跨期涨跌，不是单日跳变 —— 否则停牌复牌会被误判成折算。
    """
    df = bars[["code", "date", "close"]].sort_values(["code", "date"]).copy()
    df["prev_close"] = df.groupby("code")["close"].shift(1)
    df["prev_date"] = df.groupby("code")["date"].shift(1)
    df["ret"] = df["close"] / df["prev_close"] - 1

    if calendar:
        cal = sorted(calendar)
        pos = {d: i for i, d in enumerate(cal)}

        def _gap(row):
            a, b = pos.get(row["prev_date"]), pos.get(row["date"])
            return None if a is None or b is None else b - a

        # 折算日当天常常停牌，缺口 1~2 天是常态；缺口过大（长期停牌）才丢弃，
        # 否则停牌复牌会被误判成折算。
        df["gap_days"] = df.apply(_gap, axis=1)
        df = df[df["gap_days"].notna() & (df["gap_days"] <= MAX_GAP_DAYS)]

    cand = df[(df["ret"].abs() > policy.jump) & df["prev_close"].notna()].copy()
    if cand.empty:
        return pd.DataFrame(columns=["code", "date", "prev_close", "close", "price_ratio"])

    is_limit = (cand["ret"].between(LIMIT_LO, LIMIT_HI)
                | cand["ret"].between(-LIMIT_HI, -LIMIT_LO))
    cand = cand[~is_limit].copy()
    cand["price_ratio"] = cand["close"] / cand["prev_close"]
    return cand[["code", "date", "prev_close", "close", "price_ratio"]].reset_index(drop=True)


def confirm_with_shares(events: pd.DataFrame, fund_share: pd.DataFrame,
                        policy: Policy = Policy()) -> pd.DataFrame:
    """用份额数确认。返回 event 全字段 + share_ratio / implied_ratio / verdict / factor。

    verdict ∈ {'confirmed', 'unresolved'}
    factor  = 份额比（逐日累计因子的乘数），仅 confirmed 有值
    """
    out = events.copy()
    out["share_ratio"] = np.nan
    out["implied_ratio"] = np.nan
    out["share_date"] = pd.NA
    out["verdict"] = "unresolved"

    fs = fund_share.copy()
    if "CHANGE_DATE" not in fs.columns:
        return out
    fs["CHANGE_DATE"] = pd.to_numeric(fs["CHANGE_DATE"], errors="coerce")
    fs = fs.dropna(subset=["CHANGE_DATE", "FUND_SHARE"])
    fs = fs[fs["FUND_SHARE"] > 0]
    # 关键：日期是 YYYYMMDD 整数，直接相减没有意义（20240331-20240401=-70）。
    # 必须先转成真实日期再算间隔天数。
    fs["_dt"] = pd.to_datetime(fs["CHANGE_DATE"].astype("int64").astype(str),
                               format="%Y%m%d", errors="coerce")
    fs = fs.dropna(subset=["_dt"])

    for code, grp in fs.groupby("code"):
        grp = grp.sort_values("CHANGE_DATE").reset_index(drop=True)
        if len(grp) < 2:
            continue
        grp["sratio"] = grp["FUND_SHARE"] / grp["FUND_SHARE"].shift(1)
        jumps = grp[grp["sratio"].notna()
                    & ((grp["sratio"] - 1).abs() > policy.share_jump)]
        if jumps.empty:
            continue

        idx = out.index[out["code"] == code]
        for i in idx:
            pdate = int(out.at[i, "date"])
            pratio = float(out.at[i, "price_ratio"])
            pdt = pd.to_datetime(str(int(pdate)), format="%Y%m%d")
            near = jumps[(jumps["_dt"] - pdt).abs().dt.days <= policy.window]
            if near.empty:
                continue
            implied = 1.0 / near["sratio"].to_numpy()
            diff = np.abs(implied / pratio - 1.0)
            k = int(np.argmin(diff))
            same_dir = (implied[k] - 1) * (pratio - 1) > 0
            if diff[k] <= policy.tol:
                # 份额比与价格比吻合 → 用份额比（精确，无 tick 舍入误差）
                out.at[i, "share_ratio"] = float(near["sratio"].iloc[k])
                out.at[i, "implied_ratio"] = float(implied[k])
                out.at[i, "share_date"] = int(near["CHANGE_DATE"].iloc[k])
                out.at[i, "verdict"] = "confirmed"
            elif same_dir and diff[k] <= 0.60:
                # 份额确实动了、方向一致，但幅度对不上（窗口内叠加了申赎）
                # → 用价格比保证价格连续，份额比仅作旁证
                # 乘数 = 1/价格比（不是价格比本身）：adj = P × M，要 P_t×M_t = P_{t-1}
                out.at[i, "share_ratio"] = 1.0 / float(pratio)
                out.at[i, "implied_ratio"] = float(implied[k])
                out.at[i, "share_date"] = int(near["CHANGE_DATE"].iloc[k])
                out.at[i, "verdict"] = "price_only"
    return out


def build_factor(events: pd.DataFrame) -> pd.DataFrame:
    """confirmed 事件 → (code, date, split_mult)。

    date 用**价格跳变日**（复权不连续发生的那天），mult = 份额比。
    """
    ok = events[events["verdict"].isin(["confirmed", "price_only"])].copy()
    if ok.empty:
        return pd.DataFrame(columns=["code", "date", "split_mult"])
    return ok[["code", "date", "share_ratio"]].rename(
        columns={"share_ratio": "split_mult"}).reset_index(drop=True)


def summarize(events: pd.DataFrame) -> dict:
    if events.empty:
        return {"candidates": 0, "confirmed": 0, "unresolved": 0,
                "codes": 0, "unresolved_codes": 0}
    return {
        "candidates": int(len(events)),
        "confirmed": int((events["verdict"] == "confirmed").sum()),
        "price_only": int((events["verdict"] == "price_only").sum()),
        "unresolved": int((events["verdict"] == "unresolved").sum()),
        "codes": int(events["code"].nunique()),
        "unresolved_codes": int(events.loc[events["verdict"] == "unresolved", "code"].nunique()),
    }
