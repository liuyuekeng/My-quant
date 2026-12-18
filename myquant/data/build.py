"""D1 / D2 / D4 构建器：raw → meta / curated。

设计约束（来自 docs/04-data-foundation.md）
------------------------------------------
* raw 只读，绝不改写
* curated 存「原始价 + 复权因子 + 后复权价」，不存前复权
* 所有写盘走 atomic_write
"""
from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .factors import rolling_amp60, rolling_amt60
from .store import DataPaths, atomic_write, default_paths

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))


def _tick(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ D1 meta
def build_calendar() -> pd.DataFrame:
    """交易日历。优先用本地已缓存，缺了再走接口。"""
    paths = default_paths()
    import adclient

    f = paths.meta / "calendar.parquet"
    try:
        cal = adclient.calendar(use_cache=False)
        df = pd.DataFrame({"date": [int(x) for x in cal["date"].tolist()]})
    except Exception as e:
        if not f.exists():
            raise
        _tick(f"取日历失败（{type(e).__name__}），用本地缓存")
        df = pd.read_parquet(f)
    atomic_write(df, f)
    _tick(f"calendar: {len(df)} 个交易日，{df.date.iloc[0]} ~ {df.date.iloc[-1]}")
    return df


def build_instruments() -> pd.DataFrame:
    """标的主数据。price_tick / list_day 直接来自官方 code_info。"""
    paths = default_paths()
    import adclient

    info = adclient.code_info("EXTRA_ETF")
    info = info.rename(columns={"code_market": "code"})

    uni_f = paths.raw / "universe.parquet"
    if uni_f.exists():
        uni = pd.read_parquet(uni_f)
        info = info.merge(uni[["code", "amt60", "amp60", "px", "data_start"]],
                          on="code", how="left")

    info["list_day"] = pd.to_numeric(info.get("list_day"), errors="coerce")

    # 涨跌幅限制：由官方「涨停价 / 昨收 − 1」反推，只保留 10% / 20% 两档。
    # 限幅是标的所在板块的**稳定属性**，用当日快照反推历史并不构成持续前视，
    # 但必须登记为"由快照推断"，不是逐日精确值。
    if "high_limited" in info.columns and "pre_close" in info.columns:
        pct = (pd.to_numeric(info["high_limited"], errors="coerce")
               / pd.to_numeric(info["pre_close"], errors="coerce") - 1.0)
        info["limit_pct"] = pct.round(2).clip(0.05, 0.30)
        info["limit_pct"] = info["limit_pct"].fillna(0.10)
    else:
        info["limit_pct"] = 0.10

    keep = ["code", "symbol", "security_status", "price_tick", "list_day",
            "pre_close", "high_limited", "low_limited", "limit_pct",
            "settlement_lag", "amt60", "amp60", "px", "data_start"]
    info = info[[c for c in keep if c in info.columns]]
    atomic_write(info, paths.meta / "instruments.parquet")
    _tick(f"instruments: {len(info)} 只，price_tick={info.price_tick.unique().tolist()}")
    return info


def build_adj_factor(batch: int = 200) -> pd.DataFrame:
    """复权因子。注意：这是「后复权」口径，按 code 列展开成长表。"""
    paths = default_paths()
    import adclient

    codes = pd.read_parquet(paths.meta / "instruments.parquet")["code"].tolist()
    parts: list[pd.DataFrame] = []
    for i in range(0, len(codes), batch):
        chunk = codes[i:i + batch]
        try:
            wide = adclient.adj(chunk)
        except Exception as e:
            _tick(f"  adj_factor 批次 {i} 失败：{type(e).__name__}: {e}")
            raise
        # wide: index=日期（或 reset 后的首列）, columns=各 code
        wide = wide.copy()
        first = wide.columns[0]
        if not isinstance(wide.index, pd.DatetimeIndex) and "index" in wide.columns:
            wide = wide.set_index("index")
        if not isinstance(wide.index, pd.DatetimeIndex):
            wide = wide.set_index(first)
        # 列名随 pandas 版本会变（index/level_0），按位置重命名最稳
        long = wide.stack().rename("adj_factor").reset_index()
        long.columns = ["date", "code", "adj_factor"]
        long["date"] = pd.to_datetime(long["date"]).dt.strftime("%Y%m%d").astype(int)
        parts.append(long)
        _tick(f"  adj_factor {min(i+batch, len(codes))}/{len(codes)}")
        time.sleep(0.5)

    out = pd.concat(parts, ignore_index=True)

    # 只保留上市日之后的行：接口返回的是 1990 起的全历史稠密序列，
    # 1737 只 × 8782 天 ≈ 1500 万行，绝大部分是「上市前恒为 1.0」的噪声。
    inst = pd.read_parquet(paths.meta / "instruments.parquet")[["code", "list_day"]]
    out = out.merge(inst, on="code", how="left")
    keep = out["list_day"].isna() | (out["date"] >= out["list_day"].fillna(0))
    out = out[keep].drop(columns=["list_day"]).reset_index(drop=True)

    atomic_write(out, paths.meta / "adj_factor.parquet")
    _tick(f"adj_factor: {len(out):,} 行，{out.code.nunique()} 只"
          f"（已按上市日裁剪）")
    return out


def build_fund_share(batch: int = 20) -> pd.DataFrame:
    """基金份额（折算的法定证据）。

    只拉「价格出现过 >20% 跳变」的候选代码 —— 全池 1737 只没必要。
    """
    paths = default_paths()
    import adclient

    ev_f = paths.curated / "_split_events.parquet"
    if not ev_f.exists():
        raise SystemExit("缺少 _split_events.parquet，先跑一次 curated + 质检")
    codes = sorted(pd.read_parquet(ev_f)["code"].unique().tolist())
    _tick(f"fund_share：候选 {len(codes)} 只")

    parts = []
    for i in range(0, len(codes), batch):
        chunk = codes[i:i + batch]
        d = adclient.query("fund_share", {"code_list": chunk})
        d["CHANGE_DATE"] = pd.to_numeric(d["CHANGE_DATE"], errors="coerce")
        parts.append(d)
        _tick(f"  {min(i+batch, len(codes))}/{len(codes)}")
        time.sleep(0.5)

    out = pd.concat(parts, ignore_index=True)
    out = out.drop(columns=[c for c in ("index",) if c in out.columns])
    atomic_write(out, paths.meta / "fund_share.parquet")
    _tick(f"fund_share: {len(out):,} 行，{out.code.nunique()} 只")
    return out


def build_nav(batch: int = 20, limit: int | None = None) -> pd.DataFrame:
    """基金净值与**权威复权因子** NAV_ADJ_FACTOR。

    官方 get_adj_factor 对 ETF 恒返回 1.0（实测 159.8 万行全是 1.0），完全无效。
    `fund_nav.NAV_ADJ_FACTOR` 同时覆盖分红与份额折算：
      510030 折算 0.342326 → 2.738608 (×8.000)
      510500 合并 1.000000 → 0.280325 (×0.280)
      512690 分红 2.000000 → 2.719794 (×1.360, ACCUM_UNIT_DIST=0.35)
    """
    paths = default_paths()
    import adclient

    codes = pd.read_parquet(paths.meta / "instruments.parquet")["code"].tolist()
    if limit:
        codes = codes[:limit]
    _tick(f"fund_nav：{len(codes)} 只，每批 {batch}")

    parts: list[pd.DataFrame] = []
    for i in range(0, len(codes), batch):
        chunk = codes[i:i + batch]
        try:
            d = adclient.query("fund_nav", {"code_list": chunk})
        except Exception as e:
            _tick(f"  ❌ 批次 {i}: {type(e).__name__}: {e}")
            raise
        if len(d):
            d = d[["code", "PRICE_DATE", "NAV_ADJ_FACTOR", "IS_EX_DIVIDEND_DATE",
                   "ACCUM_UNIT_DIST"]].copy()
            d.columns = ["code", "date", "nav_adj", "is_ex_div", "accum_dist"]
            d["date"] = pd.to_numeric(d["date"], errors="coerce")
            d = d.dropna(subset=["date"])
            d["date"] = d["date"].astype("int64")
            parts.append(d)
        if (i // batch) % 10 == 0:
            _tick(f"  {min(i+batch, len(codes))}/{len(codes)}")
        time.sleep(0.3)

    out = pd.concat(parts, ignore_index=True).drop_duplicates(["code", "date"])
    out = out.sort_values(["code", "date"]).reset_index(drop=True)
    atomic_write(out, paths.meta / "nav_adj.parquet")
    _tick(f"nav_adj: {len(out):,} 行，{out.code.nunique()} 只，"
          f"日期 {out.date.min()} ~ {out.date.max()}")
    return out


def build_nav_factor() -> pd.DataFrame:
    """把 NAV_ADJ_FACTOR 转换成「生效日 → 因子」的稀疏表。

    为什么不能直接用 nav_adj 的日期
    ------------------------------
    实测两种事件的生效时点不同：
      * 现金分红：accum_dist 增加，**当日**生效（512690 2021-12-31）
      * 份额折算：accum_dist 不变，**次日**才反映到价格（159220 2025-11-07→11-10）
    直接按 nav 日期套用会让折算错位一天，产生假 +100% / −49% 的跳变。
    """
    paths = default_paths()
    nav_f = paths.meta / "nav_adj.parquet"
    if not nav_f.exists():
        raise SystemExit("缺少 nav_adj.parquet")
    nav = pd.read_parquet(nav_f)
    cal = [int(x) for x in pd.read_parquet(paths.meta / "calendar.parquet")["date"]]
    cal = sorted(cal)
    next_td = {d: cal[i + 1] for i, d in enumerate(cal[:-1])}

    rows = []
    for code, g in nav.groupby("code"):
        g = g.sort_values("date").reset_index(drop=True)
        if g.empty:
            continue
        rows.append((code, int(g.loc[0, "date"]), float(g.loc[0, "nav_adj"])))
        for i in range(1, len(g)):
            prev, cur = g.loc[i - 1], g.loc[i]
            if float(cur.nav_adj) == float(prev.nav_adj):
                continue
            d = int(cur.date)
            cash = float(cur.accum_dist or 0) != float(prev.accum_dist or 0)
            eff = d if cash else int(next_td.get(d, d))
            rows.append((code, eff, float(cur.nav_adj)))

    out = pd.DataFrame(rows, columns=["code", "eff_date", "factor"])
    out = out.drop_duplicates(["code", "eff_date"], keep="last").sort_values(
        ["code", "eff_date"]).reset_index(drop=True)
    atomic_write(out, paths.meta / "nav_factor.parquet")
    _tick(f"nav_factor: {len(out):,} 个变更点，{out.code.nunique()} 只")
    return out


# ------------------------------------------------------------------ D2 curated
def build_curated_daily() -> pd.DataFrame:
    """raw/daily → curated/bars_daily（按年分区）+ 质量门禁结果。"""
    paths = default_paths()
    files = sorted((paths.raw / "daily").glob("*.parquet"))
    if not files:
        raise SystemExit("raw/daily 为空，先跑 bulk.py daily")
    _tick(f"curated daily：读取 {len(files)} 个 raw 文件")

    frames = []
    for k, f in enumerate(files):
        d = pd.read_parquet(f)
        d = d.rename(columns={"kline_time": "ts"})
        d["code"] = d["code"].astype(str)
        d["ts"] = pd.to_datetime(d["ts"])
        d["date"] = d["ts"].dt.strftime("%Y%m%d").astype(int)
        d["tradable"] = (d["volume"] > 0) & d["close"].notna()
        frames.append(d)
        if (k + 1) % 500 == 0:
            _tick(f"  读取 {k+1}/{len(files)}")

    df = pd.concat(frames, ignore_index=True)
    _tick(f"  合并后 {len(df):,} 行")

    # 复权：后复权因子 as-of。缺失的因子填 1.0（新股无分红）
    adjf = paths.meta / "adj_factor.parquet"
    if adjf.exists():
        a = pd.read_parquet(adjf)
        df = df.merge(a, on=["code", "date"], how="left")
    if "adj_factor" not in df.columns:
        df["adj_factor"] = 1.0
    df["adj_factor"] = df["adj_factor"].fillna(1.0)

    # 份额折算因子：官方 adj_factor 不覆盖拆分，用 fund_share 确认的事件补齐。
    # 事件锚在**价格跳变日**，从该日起乘上份额比。
    ev_f = paths.curated / "_split_events.parquet"
    df["split_mult"] = 1.0
    if ev_f.exists():
        ev = pd.read_parquet(ev_f)
        fac = (ev[ev["verdict"].isin(["confirmed", "price_only"])][["code", "date", "share_ratio"]]
               .rename(columns={"share_ratio": "ev_mult"}))
        if len(fac):
            df = df.merge(fac, on=["code", "date"], how="left")
            df = df.sort_values(["code", "date"])
            df["ev_mult"] = df["ev_mult"].fillna(1.0)
            df["split_mult"] = (df.groupby("code")["ev_mult"]
                                  .transform(lambda x: x.cumprod()))
            df = df.drop(columns=["ev_mult"])
            _tick(f"  折算因子：{len(fac)} 个事件已应用")

    # ---- 权威复权因子：NAV_ADJ_FACTOR（覆盖分红 + 份额折算）----
    # 官方 adj_factor 对 ETF 恒为 1.0，不能用；份额折算只是它的一个子集。
    nav_f = paths.meta / "nav_factor.parquet"
    if nav_f.exists():
        nf = pd.read_parquet(nav_f).sort_values("eff_date")
        nav_codes = set(nf["code"].unique())
        df = df.sort_values("date")
        df = pd.merge_asof(df, nf, left_on="date", right_on="eff_date",
                           by="code", direction="backward")
        df = df.sort_values(["code", "date"])
        first = df.groupby("code")["factor"].transform("first")
        df["nav_factor"] = (df["factor"] / first).fillna(1.0)
        df["total_factor"] = df["nav_factor"]
        # 无净值数据的标的：回退到份额折算因子
        miss = ~df["code"].isin(nav_codes)
        if miss.any():
            df.loc[miss, "total_factor"] = df.loc[miss, "split_mult"]
            _tick(f"  无 NAV 数据、回退到折算因子的标的：{df.loc[miss,'code'].nunique()} 只")
        _tick(f"  复权因子来源：NAV_ADJ_FACTOR（{len(nav_codes)} 只，已按事件类型校正生效日）")
    else:
        df["nav_adj"] = 1.0
        df["nav_factor"] = 1.0
        df["total_factor"] = df["split_mult"]
    for c in ("open", "high", "low", "close"):
        df[f"adj_{c}"] = df[c] * df["total_factor"]

    df = df.sort_values(["date", "code"]).reset_index(drop=True)
    keep = ["code", "date", "ts", "open", "high", "low", "close", "volume",
            "amount", "nav_factor", "total_factor", "adj_factor", "split_mult",
            "adj_open", "adj_high", "adj_low", "adj_close", "tradable"]
    df = df[keep]

    paths.daily.mkdir(parents=True, exist_ok=True)
    for old in paths.daily.glob("*.parquet"):
        old.unlink()
    for y, g in df.groupby(df["date"] // 10000):
        atomic_write(g.reset_index(drop=True), paths.daily / f"year={int(y)}.parquet")
    _tick(f"  → {paths.daily}（{df.date.nunique()} 个交易日，"
          f"{df.code.nunique()} 只，{len(df):,} 行）")
    return df


def build_curated_min5(years: list[str] | None = None) -> pd.DataFrame:
    """raw/min5 → curated/bars_min5（按年分区）。

    复权口径与日线**强制一致**：直接复用 bars_daily 的 total_factor（按 code+date 对齐），
    避免两个频率各算一套因子导致"同一天日线涨、分钟线跌"这种自相矛盾。
    """
    paths = default_paths()
    src = paths.raw / "min5"
    files = sorted(src.glob("*.parquet"))
    if not files:
        raise SystemExit("raw/min5 为空")
    _tick(f"curated min5：读取 {len(files)} 个 raw 文件")

    daily = pd.read_parquet(paths.daily, columns=["code", "date", "total_factor"])
    _tick(f"  因子查找表 {len(daily):,} 行")

    by_year: dict[str, list[Path]] = {}
    for f in files:
        y = f.stem.split("__")[1]
        by_year.setdefault(y, []).append(f)

    paths.min5.mkdir(parents=True, exist_ok=True)
    if years:
        by_year = {y: v for y, v in by_year.items() if y in years}
        _tick(f"  仅重建年份：{sorted(by_year)}")
    else:
        for old in paths.min5.glob("*.parquet"):
            old.unlink()

    total = 0
    for y in sorted(by_year):
        frames = []
        for f in by_year[y]:
            d = pd.read_parquet(f)
            d = d.rename(columns={"kline_time": "ts"})
            d["ts"] = pd.to_datetime(d["ts"])
            d["date"] = d["ts"].dt.strftime("%Y%m%d").astype("int64")
            frames.append(d)
        df = pd.concat(frames, ignore_index=True)

        df = df.merge(daily, on=["code", "date"], how="left")
        df["total_factor"] = df["total_factor"].fillna(1.0)
        for c in ("open", "high", "low", "close"):
            df[f"adj_{c}"] = df[c] * df["total_factor"]

        df = df.sort_values(["ts", "code"]).reset_index(drop=True)
        keep = ["code", "date", "ts", "open", "high", "low", "close", "volume",
                "amount", "total_factor", "adj_open", "adj_high", "adj_low", "adj_close"]
        df = df[[c for c in keep if c in df.columns]]
        atomic_write(df, paths.min5 / f"year={y}.parquet")
        total += len(df)
        _tick(f"  {y}: {len(df):,} 行 / {df.code.nunique()} 只 → year={y}.parquet")
    _tick(f"min5 合计 {total:,} 行")
    return pd.DataFrame({"rows": [total]})


def run_quality_min5(sample_days: int = 40) -> pd.DataFrame:
    """5min 质检：每日 bar 数 + 与日线的聚合一致性。"""
    paths = default_paths()
    _tick("5min 质量门禁…")
    files = sorted(paths.min5.glob("*.parquet"))
    if not files:
        raise SystemExit("curated min5 为空")

    # 1) 每日 bar 数
    cnt_rows = []
    for f in files:
        d = pd.read_parquet(f, columns=["code", "date"])
        c = d.groupby(["code", "date"]).size().rename("n").reset_index()
        cnt_rows.append(c)
    cnt = pd.concat(cnt_rows, ignore_index=True)
    dist = cnt.groupby("n").size().sort_index()
    full = int((cnt.n == 48).sum())
    _tick(f"  bar 数分布(前 6): {dict(dist.head(6))}；完整 48 根占比 {full/len(cnt):.2%}")

    # 2) 聚合一致性：抽若干天，比对 5min 合计 vs 日线
    daily = pd.read_parquet(paths.daily, columns=["code", "date", "volume", "amount"])
    day_list = sorted(cnt["date"].unique())[-sample_days:]
    diffs = []
    for y in sorted({str(d // 10000) for d in day_list}):
        f = paths.min5 / f"year={y}.parquet"
        if not f.exists():
            continue
        m = pd.read_parquet(f, columns=["code", "date", "volume", "amount"])
        m = m[m["date"].isin(day_list)].groupby(["code", "date"], as_index=False).agg(
            v5=("volume", "sum"), a5=("amount", "sum"))
        j = m.merge(daily, on=["code", "date"], how="inner")
        j = j[(j["volume"] > 0) & (j["amount"] > 0)]
        if len(j):
            diffs.append(j.assign(dv=(j.v5 / j.volume - 1).abs(),
                                  da=(j.a5 / j.amount - 1).abs()))
    q = pd.DataFrame()
    if diffs:
        d = pd.concat(diffs, ignore_index=True)
        q = pd.DataFrame({
            "checked_at": [time.strftime("%Y-%m-%dT%H:%M:%S")],
            "days_sampled": [len(day_list)],
            "pairs": [len(d)],
            "vol_diff_median": [float(d.dv.median())],
            "vol_diff_p99": [float(d.dv.quantile(0.99))],
            "amt_diff_median": [float(d.da.median())],
            "amt_diff_p99": [float(d.da.quantile(0.99))],
            "full_bar_ratio": [full / len(cnt)],
        })
        atomic_write(q, paths.curated / "_quality_min5.parquet")
        _tick(f"  聚合一致性：成交量中位差 {float(d.dv.median()):.2%}，"
              f"P99 {float(d.dv.quantile(0.99)):.2%}；成交额中位差 {float(d.da.median()):.2%}")
    return q


def _intraday_path_lengths(bars: pd.DataFrame) -> pd.DataFrame:
    """Intraday path length per (code, date), excluding the overnight gap.

    The first 5-minute bar of a day has no intraday predecessor and is not
    counted.  Adjusted closes are used when available so splits do not create a
    fake overnight jump.
    """
    if bars.empty:
        return pd.DataFrame(columns=["code", "date", "L_t"])
    price_col = "adj_close" if "adj_close" in bars.columns else "close"
    ordered = bars.sort_values(["code", "date", "ts"])
    prev = ordered.groupby(["code", "date"])[price_col].shift(1)
    lr = np.log(ordered[price_col] / prev).abs()
    out = (ordered.assign(_lr=lr).groupby(["code", "date"])["_lr"]
           .sum(min_count=1).rename("L_t").reset_index())
    out["L_t"] = out["L_t"] * 10000
    return out


def build_factors_daily() -> pd.DataFrame:
    """逐日因子表：日内路径长度 L_t、流动性、振幅、tick 粒度。

    `L_t = Σ|ln(P_i/P_{i-1})| × 10000`（bp），i 为 5min bar —— D13 的核心指标。
    注意：它依赖采样频率，5min 口径必须与 D13 的阈值一起标定。
    """
    paths = default_paths()
    _tick("构建逐日因子…")
    parts = []
    for f in sorted(paths.min5.glob("*.parquet")):
        names = set(pq.read_schema(f).names)
        cols = ["code", "date", "ts", "close"]
        if "adj_close" in names:
            cols.append("adj_close")
        d = pd.read_parquet(f, columns=cols)
        g = _intraday_path_lengths(d)
        parts.append(g)
        _tick(f"  {f.name}: {len(g):,} 个标的日")
    L = pd.concat(parts, ignore_index=True).sort_values(["code", "date"])

    daily = pd.read_parquet(paths.daily,
                            columns=["code", "date", "close", "high", "low", "amount"])
    daily = daily.merge(L, on=["code", "date"], how="left")

    inst = pd.read_parquet(paths.meta / "instruments.parquet")[["code", "price_tick"]]
    daily = daily.merge(inst, on="code", how="left")
    daily["price_tick"] = daily["price_tick"].fillna(0.001)
    daily["tick_bp"] = daily["price_tick"] / daily["close"] * 10000

    daily = daily.sort_values(["code", "date"])
    daily["amt60"] = rolling_amt60(daily)
    daily["amp60"] = rolling_amp60(daily)

    out = daily[["code", "date", "L_t", "amt60", "amp60", "tick_bp", "close"]]
    atomic_write(out, paths.curated / "factors_daily.parquet")
    _tick(f"factors_daily: {len(out):,} 行")
    return out


def rebuild_curated(min5_years: list[str] | None = None) -> str:
    """raw 更新之后重建 curated + 因子 + 快照。全离线，不碰接口。"""
    paths = default_paths()
    _tick("重建 curated…")
    df = build_curated_daily()
    run_quality(df)
    if paths.min5.exists() and any(paths.min5.glob("*.parquet")):
        build_curated_min5(years=min5_years)
        run_quality_min5()
        build_factors_daily()
    else:
        _tick("  跳过 5min（尚未构建）")
    man = make_snapshot()
    return man["snapshot_id"]


def _file_sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        # Hard links are not available on every filesystem.  Correctness of the
        # snapshot matters more than the extra disk space.
        shutil.copy2(src, dst)


def make_snapshot(snapshot_id: str | None = None,
                  root: str | Path | None = None) -> dict:
    """Create an immutable snapshot tree and a sha256 manifest.

    Data files are hard-linked (or copied when linking is unsupported) into
    ``<root>/snapshots/<id>/data``.  A later rebuild replaces the live files,
    while the snapshot keeps its own inodes, so ``open_snapshot`` can really
    read the historical data instead of merely checking the current files.
    """
    import json

    paths = DataPaths.from_root(root) if root is not None else default_paths()
    sid = snapshot_id or f"snap-{time.strftime('%Y%m%d-%H%M%S')}"
    final = paths.snapshot_dir(sid)
    if final.exists():
        raise FileExistsError(f"快照已存在：{final}")
    paths.snapshots.mkdir(parents=True, exist_ok=True)
    tmp = paths.snapshots / f".tmp-{sid}-{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    snap_data = tmp / "data"

    sources = (
        sorted(paths.daily.glob("*.parquet"))
        + sorted(paths.min5.glob("*.parquet"))
        + [paths.factors]
        + [paths.calendar, paths.instruments, paths.nav_factor, paths.nav_adj]
    )
    files = []
    try:
        for src in sources:
            if not src.exists():
                continue
            rel = src.relative_to(paths.root)
            dst = snap_data / rel
            _link_or_copy(src, dst)
            files.append({"path": rel.as_posix(), "bytes": dst.stat().st_size,
                          "sha256": _file_sha256(dst)})
        manifest = {"snapshot_id": sid,
                    "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "files": files}
        (tmp / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        # Keep the historical factor file at the snapshot root as well; older
        # drift-checking callers expect it there.
        if paths.nav_factor.exists():
            _link_or_copy(paths.nav_factor, tmp / "nav_factor.parquet")
        os.replace(tmp, final)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    _tick(f"快照 {sid}：{len(files)} 个文件，"
          f"{sum(x['bytes'] for x in files)/1e6:.0f} MB")
    return manifest


def check_nav_factor_drift(prev_snapshot_id: str,
                           root: str | Path | None = None) -> pd.DataFrame:
    """比对本次与上次快照的复权因子，找出**历史被改写**的部分。

    这取代了「等一个月看因子会不会回溯变化」的做法：
    每次更新都自动比对，一旦发现早于上次快照末日的因子发生变化就报警。
    返回空 DataFrame 表示没有漂移。
    """
    paths = DataPaths.from_root(root) if root is not None else default_paths()
    snap = paths.snapshot_dir(prev_snapshot_id)
    prev = snap / "data" / "meta" / "nav_factor.parquet"
    if not prev.exists():
        prev = snap / "nav_factor.parquet"       # snapshots made before this layout
    cur = paths.nav_factor
    if not prev.exists() or not cur.exists():
        return pd.DataFrame()
    a = pd.read_parquet(prev).rename(columns={"factor": "old"})
    b = pd.read_parquet(cur).rename(columns={"factor": "new"})
    m = a.merge(b, on=["code", "eff_date"], how="outer")

    # 分类：
    #   新增点（old 为空）——新发生的分红/折算，正常，不算漂移
    #   值被改写（old/new 都有但不等）——真漂移
    #   点被删除（old 有 new 空）——真漂移
    #   新增点里 eff_date 早于上次快照末日 —— 补录历史，可疑
    last_prev_date = int(a["eff_date"].max()) if len(a) else 0
    both = m[m["old"].notna() & m["new"].notna()]
    changed = both[both["old"] != both["new"]].assign(kind="changed")
    removed = m[m["old"].notna() & m["new"].isna()].assign(kind="removed")
    backfill = m[m["old"].isna() & m["new"].notna()
                 & (m["eff_date"] <= last_prev_date)].assign(kind="backfilled")
    parts = [x for x in (changed, removed, backfill) if len(x)]
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


class StaleSnapshot(RuntimeError):
    """快照指纹与当前数据不一致 —— 该快照已不可复现。"""


def verify_snapshot(snapshot_id: str, root: str | Path | None = None) -> dict:
    import json

    paths = DataPaths.from_root(root) if root is not None else default_paths()
    snap = paths.snapshot_dir(snapshot_id)
    mf = snap / "manifest.json"
    if not mf.exists():
        raise FileNotFoundError(f"快照不存在：{snapshot_id}")
    data_root = snap / "data"
    if not data_root.is_dir():
        raise FileNotFoundError(
            f"快照 {snapshot_id} 是旧格式（没有 data/ 目录）；请重新生成快照")
    man = json.loads(mf.read_text(encoding="utf-8"))
    bad = []
    for rec in man["files"]:
        f = data_root / rec["path"]
        if not f.exists() or _file_sha256(f) != rec["sha256"]:
            bad.append(rec["path"])
    if bad:
        raise StaleSnapshot(f"快照 {snapshot_id} 有 {len(bad)} 个文件已变更（例：{bad[:2]}）")
    return man


# ------------------------------------------------------------------ 质量门禁
def run_quality(df: pd.DataFrame) -> pd.DataFrame:
    """按 (code, date) 产出质量状态。检查项见设计 §6。"""
    paths = default_paths()
    _tick("质量门禁…")
    rows = []

    # 1) 重复
    dup = df.duplicated(subset=["code", "ts"]).sum()
    if dup:
        _tick(f"  ⚠ 重复行 {dup}")

    # 2) 价格跳变（>20% 且非首个交易日）—— 除权日需豁免，先只标记
    s = df.sort_values(["code", "ts"]).copy()
    s["prev_close"] = s.groupby("code")["adj_close"].shift(1)
    s["ret"] = s["adj_close"] / s["prev_close"] - 1
    # 涨跌停（±10%/±20%）属正常波动，单独计量，不算异常
    is_limit = s["ret"].between(0.19, 0.21) | s["ret"].between(-0.21, -0.19)
    cand = s[(s["ret"].abs() > 0.20) & s["prev_close"].notna()]
    jump = cand[~is_limit.loc[cand.index]]
    limit_days = int(is_limit.loc[cand.index].sum())

    # 3) 零成交但有价格变动
    zero_vol = s[(s["volume"] == 0) & s["ret"].abs().gt(0)]

    # 4) 每日覆盖
    per_day = df.groupby("date")["code"].nunique().rename("n_codes").reset_index()

    out = pd.DataFrame({
        "checked_at": [time.strftime("%Y-%m-%dT%H:%M:%S")],
        "rows": [len(df)],
        "codes": [df.code.nunique()],
        "days": [df.date.nunique()],
        "duplicates": [int(dup)],
        "price_jumps": [len(jump)],
        "limit_moves": [limit_days],
        "zero_vol_moves": [len(zero_vol)],
        "coverage_min": [int(per_day.n_codes.min())],
        "coverage_max": [int(per_day.n_codes.max())],
    })
    atomic_write(out, paths.quality)
    _tick(f"  重复={dup} 异常跳变={len(jump)} 涨跌停={limit_days} 零成交异动={len(zero_vol)} "
          f"每日标的数 {per_day.n_codes.min()}~{per_day.n_codes.max()}")
    if len(jump):
        _tick(f"  跳变样例：{jump[['code','date','ret']].head(3).to_dict('records')}")
    return out
