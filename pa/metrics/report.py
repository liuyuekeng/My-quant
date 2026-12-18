"""HTML 单页报告：零依赖、离线可看、自包含 SVG。

为什么不引 plotly：报告要能在任何机器上双击打开，且不需要 CDN。
SVG 由本模块直接拼字符串生成，文件小、无网络依赖。
"""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .performance import (drawdown_series, summary, to_returns)
from .trades import trade_stats


# ------------------------------------------------------------------ SVG
def _polyline(values: list[float], w: int, h: int, pad: int = 6,
              invert: bool = False) -> str:
    vals = [v for v in values if np.isfinite(v)]
    if len(vals) < 2:
        return ""
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or 1.0
    n = len(values)
    pts = []
    for i, v in enumerate(values):
        x = pad + (w - 2 * pad) * i / (n - 1)
        t = (v - lo) / span
        y = pad + (h - 2 * pad) * ((1 - t) if not invert else t)
        pts.append(f"{x:.1f},{y:.1f}")
    return " ".join(pts)


def _svg_equity(equity: pd.Series, w: int = 860, h: int = 220) -> str:
    vals = equity.tolist()
    pts = _polyline(vals, w, h)
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" '
            f'preserveAspectRatio="none" role="img" aria-label="权益曲线">'
            f'<rect width="{w}" height="{h}" fill="#0f172a"/>'
            f'<polyline points="{pts}" fill="none" stroke="#38bdf8" stroke-width="1.6"/>'
            f'</svg>')


def _svg_drawdown(equity: pd.Series, w: int = 860, h: int = 140) -> str:
    dd = drawdown_series(equity).fillna(0.0).tolist()
    pts = _polyline(dd, w, h, invert=True)
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" '
            f'preserveAspectRatio="none" role="img" aria-label="回撤曲线">'
            f'<rect width="{w}" height="{h}" fill="#0f172a"/>'
            f'<polyline points="{pts}" fill="none" stroke="#f97316" stroke-width="1.4"/>'
            f'</svg>')


# ------------------------------------------------------------------ 表格
def _fmt(v: float, pct: bool = False) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v:.2%}" if pct else f"{v:.3f}"


def _metrics_table(m: dict[str, float]) -> str:
    rows = [
        ("年化收益 CAGR", m.get("cagr"), True),
        ("年化波动", m.get("ann_vol"), True),
        ("Sharpe", m.get("sharpe"), False),
        ("Sortino", m.get("sortino"), False),
        ("Calmar", m.get("calmar"), False),
        ("最大回撤", m.get("max_drawdown"), True),
        ("回撤持续(期)", m.get("mdd_duration"), False),
        ("Ulcer", m.get("ulcer"), False),
        ("VaR95", m.get("var95"), True),
        ("CVaR95", m.get("cvar95"), True),
    ]
    body = "".join(
        f"<tr><th>{html.escape(k)}</th><td>{_fmt(v, p)}</td></tr>"
        for k, v, p in rows)
    return f'<table class="kv"><tbody>{body}</tbody></table>'


def _trade_table(ts: dict[str, float]) -> str:
    rows = [
        ("笔数", ts.get("n"), False),
        ("胜率", ts.get("win_rate"), True),
        ("平均每笔净收益", ts.get("avg_net"), False),
        ("盈亏比", ts.get("payoff"), False),
        ("Profit Factor", ts.get("profit_factor"), False),
        ("t 统计量", ts.get("t_stat"), False),
        ("成本 / 毛利", ts.get("cost_ratio"), True),
    ]
    body = "".join(
        f"<tr><th>{html.escape(k)}</th><td>{_fmt(v, p)}</td></tr>"
        for k, v, p in rows)
    return f'<table class="kv"><tbody>{body}</tbody></table>'


def _monthly_table(equity: pd.Series, dates: pd.Series) -> str:
    e = pd.Series(equity.values, index=pd.to_datetime(dates.astype(str), format="%Y%m%d"))
    m = e.resample("ME").last().pct_change().dropna()
    if len(m) == 0:
        return "<p>无月度数据</p>"
    frame = pd.DataFrame({"y": m.index.year, "m": m.index.month, "r": m.values})
    piv = frame.pivot(index="y", columns="m", values="r")

    def cell(v):
        if pd.isna(v):
            return "<td>—</td>"
        cls = "pos" if v > 0 else ("neg" if v < 0 else "")
        return f'<td class="{cls}">{v:.1%}</td>'

    head = "".join(f"<th>{i}月</th>" for i in piv.columns)
    body = ""
    for y, row in piv.iterrows():
        body += f"<tr><th>{y}</th>" + "".join(cell(v) for v in row) + "</tr>"
    return (f'<table class="monthly"><thead><tr><th></th>{head}</tr></thead>'
            f"<tbody>{body}</tbody></table>")


# ------------------------------------------------------------------ 主入口
CSS = """
:root{--bg:#0b1220;--card:#111a2b;--fg:#e2e8f0;--mut:#94a3b8;--pos:#22c55e;--neg:#ef4444}
*{box-sizing:border-box}
body{margin:0;padding:24px;background:var(--bg);color:var(--fg);
     font:14px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
h1{font-size:20px;margin:0 0 4px}h2{font-size:15px;margin:24px 0 8px;color:var(--mut);
     text-transform:uppercase;letter-spacing:.06em}
.card{background:var(--card);border-radius:10px;padding:14px 16px;margin-bottom:16px}
table{border-collapse:collapse;width:100%}
.kv th{text-align:left;font-weight:500;color:var(--mut);width:55%;padding:4px 0}
.kv td{text-align:right;font-variant-numeric:tabular-nums}
.monthly th,.monthly td{padding:4px 8px;text-align:right;
     font-variant-numeric:tabular-nums;border-bottom:1px solid #1e293b}
.monthly th:first-child{text-align:left}
.pos{color:var(--pos)}.neg{color:var(--neg)}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
footer{margin-top:24px;color:var(--mut);font-size:12px;line-height:1.8}
code{background:#1e293b;padding:1px 5px;border-radius:4px;font-size:12px}
@media(max-width:720px){.grid{grid-template-columns:1fr}}
"""


def render(equity: pd.DataFrame, trades: pd.DataFrame | None = None,
           meta: dict | None = None) -> str:
    """生成完整 HTML 字符串。`equity` 至少含 date / equity 两列。"""
    meta = meta or {}
    eq = equity.sort_values("date")["equity"].astype(float)
    dates = equity.sort_values("date")["date"].astype(int)
    m = summary(eq)
    ts = trade_stats(trades) if trades is not None and len(trades) else {}

    payload = html.escape(json.dumps(meta, ensure_ascii=False, default=str))
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>回测报告</title><style>{CSS}</style></head><body>

<h1>回测报告</h1>
<div style="color:var(--mut);margin-bottom:16px">
  {html.escape(str(meta.get('strategy','—')))} ·
  {html.escape(str(meta.get('start','—')))} ~ {html.escape(str(meta.get('end','—')))}
</div>

<div class="card">{_svg_equity(eq)}</div>
<div class="card">{_svg_drawdown(eq)}</div>

<div class="grid">
  <div class="card"><h2 style="margin-top:0">绩效</h2>{_metrics_table(m)}</div>
  <div class="card"><h2 style="margin-top:0">交易</h2>{_trade_table(ts) if ts else '<p>无成交</p>'}</div>
</div>

<div class="card"><h2 style="margin-top:0">月度收益</h2>{_monthly_table(eq, dates)}</div>

<footer>
  数据快照 <code>{html.escape(str(meta.get('snapshot','—')))}</code> ·
  配置 <code>{html.escape(str(meta.get('config_hash','—')))}</code> ·
  代码 <code>{html.escape(str(meta.get('commit','—')))}</code><br>
  生成于 {html.escape(str(meta.get('generated_at','—')))} ·
  <span title="嵌入的元数据">{len(payload)} bytes meta</span>
</footer>
</body></html>"""


def render_intraday(result, metrics: dict | None = None,
                    meta: dict | None = None) -> str:
    """日内 T 账本报告（D12：只评 T 超额，底仓 beta 不出现）。"""
    from .intraday import by_session, exposure_stats, t_summary

    meta = meta or {}
    m = dict(t_summary(result))
    m.update(metrics or {})

    d = result.daily.sort_values("date")
    cum = (1.0 + d["t_pnl"].cumsum() / max(float(d["base_value"].iloc[0]), 1e-9))
    eq_svg = _svg_equity(pd.Series(cum.to_numpy()), w=860, h=200)
    exp = result.exposure
    exp_svg = ""
    if exp is not None and len(exp):
        dev = exp["dev"].astype(float).to_numpy()
        norm = dev / max(result.base_qty, 1)
        pts = _polyline(list(norm), 860, 120)
        exp_svg = (f'<svg viewBox="0 0 860 120" width="100%" height="120" '
                   f'preserveAspectRatio="none"><rect width="860" height="120" fill="#0f172a"/>'
                   f'<polyline points="{pts}" fill="none" stroke="#a78bfa" stroke-width="1.2"/></svg>')

    rows = [
        ("交易日", m.get("days"), False), ("有交易的天数", m.get("days_traded"), False),
        ("T 账本累计净利", m.get("t_pnl_total"), False), ("费用合计", m.get("fees_total"), False),
        ("日均 T PnL", m.get("t_pnl_mean"), False),
        ("按笔 t 值", m.get("t_stat", m.get("t_stat")), False),
        ("笔数", m.get("n_trips"), False), ("胜率", m.get("win_rate"), True),
        ("捕获率 λ_hat", m.get("capture"), True),
        ("MFE 均值(bp)", m.get("mfe_mean"), False), ("MAE 均值(bp)", m.get("mae_mean"), False),
    ]
    body = "".join(f"<tr><th>{html.escape(k)}</th><td>{_fmt(v, p)}</td></tr>"
                   for k, v, p in rows)

    sess = by_session(result.trades)
    sess_html = (sess.round(2).to_html(index=False, border=0)
                 if len(sess) else "<p>无成交</p>")
    expst = exposure_stats(exp, result.base_qty)
    exp_html = "".join(f"<tr><th>{html.escape(k)}</th><td>{_fmt(v)}</td></tr>"
                       for k, v in expst.items())

    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>日内 T 报告</title><style>{CSS}</style></head><body>
<h1>日内 T 账本报告</h1>
<div style="color:var(--mut);margin-bottom:16px">
  {html.escape(str(meta.get('strategy','—')))} ·
  {html.escape(str(meta.get('start','—')))} ~ {html.escape(str(meta.get('end','—')))} ·
  底仓 {result.base_qty:,} 份
</div>
<div class="card"><h2 style="margin-top:0">T 账本累计</h2>{eq_svg}</div>
{('<div class="card"><h2 style="margin-top:0">日内敞口（占底仓比例）</h2>' + exp_svg + '</div>') if exp_svg else ''}
<div class="grid">
  <div class="card"><h2 style="margin-top:0">指标</h2><table class="kv"><tbody>{body}</tbody></table></div>
  <div class="card"><h2 style="margin-top:0">敞口统计</h2><table class="kv"><tbody>{exp_html}</tbody></table></div>
</div>
<div class="card"><h2 style="margin-top:0">分时段归因（按平仓时刻）</h2>{sess_html}</div>
<footer>数据快照 <code>{html.escape(str(meta.get('snapshot','—')))}</code> ·
  底仓 beta 收益<b>不在此报告内</b>（D12）</footer>
</body></html>"""


def write(path: str | Path, equity: pd.DataFrame,
          trades: pd.DataFrame | None = None, meta: dict | None = None) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render(equity, trades, meta), encoding="utf-8")
    return p
