"""HTML report generation v2.0 - multi-asset, 11 trading pairs.

Generates a self-contained HTML report with:
- 11-asset signal matrix table
- TA indicator detail per asset
- News sentiment per asset
- Adaptive weight / reward-penalty status
- Condition rules with LLM reasoning
- Macro overview
- Weekly reflection
"""

import base64
from datetime import datetime
from io import BytesIO
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.use("Agg")

from src.utils.config import get_settings, ASSETS

ASSET_NAMES = {
    "TSLAUSDT": "Tesla", "ADBEUSDT": "Adobe", "MSFTUSDT": "Microsoft",
    "HOODUSDT": "Robinhood", "SPYUSDT": "S&P 500", "NVDAUSDT": "NVIDIA",
    "BTCUSDT": "Bitcoin", "XAUUSDT": "Gold", "OPENAIUSDT": "OpenAI",
    "PLTRUSDT": "Palantir", "GOOGLUSDT": "Alphabet",
}

ASSET_COLORS = {
    "BTCUSDT": "#F7931A", "XAUUSDT": "#FFD700", "SPYUSDT": "#4CAF50",
    "NVDAUSDT": "#76B900", "MSFTUSDT": "#00A4EF", "GOOGLUSDT": "#4285F4",
    "TSLAUSDT": "#E82127", "ADBEUSDT": "#ED2224", "HOODUSDT": "#00C805",
    "PLTRUSDT": "#333333", "OPENAIUSDT": "#10A37F",
}


def _sparkline(daily_df, color="#58a6ff"):
    if daily_df is None or daily_df.empty or len(daily_df) < 5:
        return None
    fig, ax = plt.subplots(figsize=(3, 0.8), dpi=80)
    closes = daily_df["close"].values[-30:]
    ax.plot(range(len(closes)), closes, color=color, linewidth=1.2)
    ax.fill_between(range(len(closes)), closes, min(closes), alpha=0.15, color=color)
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values(): spine.set_visible(False)
    buf = BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig); buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def _generate_asset_chart(daily_df, name, color):
    if daily_df is None or daily_df.empty or len(daily_df) < 5:
        return None
    df = daily_df.copy()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5), height_ratios=[3, 1],
        sharex=True, gridspec_kw={"hspace": 0.08})
    ax1.plot(df["timestamp"], df["close"], label=name, color=color, linewidth=1.2)
    if "SMA_20" in df.columns:
        ax1.plot(df["timestamp"], df["SMA_20"], color="#FF9800", alpha=0.6, linewidth=0.8, label="SMA20")
    if "SMA_50" in df.columns:
        ax1.plot(df["timestamp"], df["SMA_50"], color="#E91E63", alpha=0.6, linewidth=0.8, label="SMA50")
    ax1.set_title(f"{name}", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8); ax1.grid(True, alpha=0.3)
    vol_colors = ["#4CAF50" if c >= o else "#F44336" for c, o in zip(df["close"], df["open"])]
    ax2.bar(df["timestamp"], df["volume"], color=vol_colors, alpha=0.5, width=0.8)
    ax2.set_ylabel("Volume", fontsize=9); ax2.grid(True, alpha=0.3)
    buf = BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
    plt.close(fig); buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def _fmt_price(val):
    try:
        v = float(val)
        if v == 0: return "-"
        if v >= 1000: return f"{v:,.0f}"
        elif v >= 1: return f"{v:,.2f}"
        else: return f"{v:,.4f}"
    except (TypeError, ValueError): return "-"


def _signal_badge(signal):
    color = {"LONG": "#16c784", "SHORT": "#ea3943", "HOLD": "#8b949e"}.get(signal, "#8b949e")
    return f'<span class="badge" style="background:{color}">{signal}</span>'


def _weight_bar(name, value, max_val=2.0):
    """Render a horizontal weight bar for adaptive weights."""
    pct = min(abs(value) / max_val * 100, 100)
    color = "#16c784" if value >= 1.0 else "#ea3943" if value < 0.8 else "#58a6ff"
    direction = "↑" if value > 1.0 else "↓" if value < 1.0 else "="
    return f'<div class="wbar-wrap"><span class="wbar-name">{name}</span><div class="wbar"><div class="wbar-fill" style="width:{pct}%;background:{color}"></div></div><span class="wbar-val">{value:.2f} {direction}</span></div>'


def generate_html_report(report, market_data):
    root_dir = Path(__file__).resolve().parents[2]
    output_dir = root_dir / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)

    # portfolio_agent writes per-asset data under "assets"; fall back to the
    # legacy "asset_reports" key for older saved reports.
    asset_reports = report.get("assets") or report.get("asset_reports", {})
    selected = report.get("selected_assets", [])
    risk = report.get("risk_assessment", {})
    # Macro fields are flattened onto the report by portfolio_agent.
    macro = {
        "macro_bias": report.get("macro_bias", ""),
        "macro_impact": report.get("macro_impact", 0),
        "macro_summary": report.get("macro_summary", ""),
        "macro_details": report.get("macro_details", []),
    }
    if isinstance(report.get("macro_data"), dict):
        macro.update(report["macro_data"])
    news = report.get("news_analysis", {}) or {}

    sparklines = {}
    asset_charts = {}
    for asset in ASSETS:
        md = market_data.get(asset)
        daily = md.get("daily") if isinstance(md, dict) else None
        name = ASSET_NAMES.get(asset, asset)
        color = ASSET_COLORS.get(asset, "#58a6ff")
        sp = _sparkline(daily, color)
        if sp: sparklines[asset] = f"data:image/png;base64,{sp}"
        if asset in selected:
            ch = _generate_asset_chart(daily, name, color)
            if ch: asset_charts[asset] = f"data:image/png;base64,{ch}"

    html = _render_v2_html(report, asset_reports, selected, risk, macro, news,
                           sparklines, asset_charts, market_data)
    week = report.get("week", "unknown").replace("W", "w")
    filename = output_dir / f"report_{week}_{datetime.now().strftime('%Y%m%d')}.html"
    filename.write_text(html, encoding="utf-8")
    print(f"HTML report saved: {filename}")
    return str(filename)


def _render_v2_html(report, asset_reports, selected, risk, macro, news,
                    sparklines, asset_charts, market_data):
    week = report.get("week", "")
    pnl = report.get("pnl_record", {}) or {}
    perf = report.get("performance_summary", {}) or {}
    condition_rules = report.get("condition_rules", [])

    # --- Adaptive weights ---
    weights_html = ""
    try:
        from src.utils.weight_adjuster import get_weight_adjuster
        wa = get_weight_adjuster()
        ws = wa.get_weights_summary()
        ta_w = ws.get("ta_weights", {})
        mac_w = ws.get("macro_weights", {})
        split = ws.get("ta_macro_split", [0.5, 0.5])
        news_f = ws.get("news_weight_factor", 1.0)
        fed_w = ws.get("fed_weight", 0.0)

        ta_bars = "".join([_weight_bar(k, v) for k, v in sorted(ta_w.items(), key=lambda x: -abs(x[1]-1))[:8]])
        mac_bars = "".join([_weight_bar(k, v) for k, v in sorted(mac_w.items(), key=lambda x: -abs(x[1]-1))[:8]])

        weights_html = f"""
<h2>自适应权重 / 奖惩机制</h2>
<div class="weights-panel">
  <div class="weights-section">
    <h3>TA/Macro 权重分配</h3>
    <div class="split-bar"><div class="split-ta" style="width:{split[0]*100:.0f}%">TA {split[0]:.0%}</div><div class="split-mac" style="width:{split[1]*100:.0f}%">Macro {split[1]:.0%}</div></div>
    <p style="font-size:12px;color:#8b949e;margin-top:4px;">新闻因子: {news_f:.2f} | 美联储权重: {fed_w:.2f}</p>
  </div>
  <div class="weights-section">
    <h3>TA 策略权重 (偏离1.0越大越受奖惩)</h3>
    {ta_bars if ta_bars else '<p class="muted">暂无数据</p>'}
  </div>
  <div class="weights-section">
    <h3>Macro 指标权重</h3>
    {mac_bars if mac_bars else '<p class="muted">暂无数据</p>'}
  </div>
  <p class="muted" style="margin-top:8px;">权重说明: &gt;1.0=该策略历史准确率高，获得权重奖励; &lt;1.0=准确率低，权重被惩罚。连续正确/错误会叠加奖励/惩罚。</p>
</div>"""
    except Exception:
        weights_html = '<h2>自适应权重 / 奖惩机制</h2><p class="muted">暂无数据</p>'

    # --- TA detail per asset ---
    ta_detail_rows = ""
    for asset in ASSETS:
        ar = asset_reports.get(asset, {})
        ta_details = ar.get("ta_details", [])
        name = ASSET_NAMES.get(asset, asset)
        if not ta_details:
            ta_detail_rows += f'<tr><td class="asset-name">{name}</td><td colspan="6" class="muted">无TA数据</td></tr>'
            continue
        for i, d in enumerate(ta_details[:6]):
            strat = d.get("strategy_name", "?")
            sig = d.get("signal", "?")
            conf = d.get("confidence", 0)
            reasoning = d.get("reasoning", "")[:80]
            row_asset = name if i == 0 else ""
            ta_detail_rows += f'<tr><td class="asset-name">{row_asset}</td><td>{strat}</td><td>{_signal_badge(sig)}</td><td class="num">{conf}%</td><td colspan="3" style="font-size:11px;color:#8b949e">{reasoning}</td></tr>'

    # --- News per asset ---
    news_rows = ""
    for asset in ASSETS:
        ar = asset_reports.get(asset, {})
        name = ASSET_NAMES.get(asset, asset)
        # Strictly per-asset reading; no fallback to the global aggregate so
        # assets without dedicated coverage show 0 articles instead of
        # repeating the market-wide sentiment on every row.
        asset_news = (news.get("asset_sentiments") or {}).get(asset, {})
        if asset_news:
            sentiment = asset_news.get("sentiment", "N/A")
            polarity = asset_news.get("avg_polarity", 0)
            count = asset_news.get("article_count", 0)
            top = asset_news.get("top_headlines", [])[:2]
            top_str = " | ".join(top) if top else "-"
        else:
            sentiment, polarity, count, top_str = "NEUTRAL", 0.0, 0, "-"
        sent_color = {"BULLISH": "#16c784", "BEARISH": "#ea3943", "NEUTRAL": "#8b949e"}.get(sentiment, "#8b949e")
        pol_cls = "pos" if polarity > 0 else "neg" if polarity < 0 else ""
        news_rows += f'<tr><td class="asset-name">{name}</td><td><span class="badge" style="background:{sent_color}">{sentiment}</span></td><td class="num {pol_cls}">{polarity:+.3f}</td><td class="num">{count}</td><td style="font-size:11px;color:#8b949e">{top_str}</td></tr>'

    # --- Matrix rows ---
    rows_html = ""
    for asset in ASSETS:
        ar = asset_reports.get(asset, {})
        fusion = ar.get("fusion", {})
        sizing = risk.get("asset_sizing", {}).get(asset, {})
        name = ASSET_NAMES.get(asset, asset)
        sig = fusion.get("signal", ar.get("signal", "HOLD"))
        conf = fusion.get("confidence", ar.get("confidence", 0))
        fused = fusion.get("fused_score", ar.get("fused_score", 0))
        ta_sig = ar.get("ta_signal", "HOLD")
        ta_conf = ar.get("ta_confidence", 0)
        pos = sizing.get("position_pct", 0)
        sl = sizing.get("stop_loss_price", 0)
        tp = sizing.get("take_profit_price", 0)
        price = ar.get("current_price", 0)
        sp = sparklines.get(asset, "")
        is_sel = asset in selected
        row_cls = "row-selected" if is_sel else ""
        sp_html = f'<img src="{sp}" class="sparkline">' if sp else ""
        llm_reason = fusion.get("llm_reasoning", "")
        fused_cls = "pos" if fused > 0 else "neg" if fused < 0 else ""
        rows_html += f"""<tr class="{row_cls}">
          <td class="asset-name">{name}<div class="asset-sym">{asset}</div></td>
          <td>{_signal_badge(ta_sig)}</td>
          <td class="num">{ta_conf}%</td>
          <td>{macro.get('macro_bias', '-')}</td>
          <td>{news.get('sentiment', '-')}</td>
          <td>{_signal_badge(sig)}</td>
          <td class="num {fused_cls}">{fused:+.3f}</td>
          <td class="num">{conf}%</td>
          <td class="num">{_fmt_price(price)}</td>
          <td>{sp_html}</td>
        </tr>"""

    # --- Condition rules with LLM reasoning ---
    rules_html = ""
    for r in condition_rules:
        asset = r.get("asset", "")
        name = ASSET_NAMES.get(asset, asset)
        reasoning = r.get("llm_reasoning", "")
        desc = r.get("condition_desc", "")
        catalysts = r.get("catalysts", [])
        cat_str = "；".join(catalysts) if catalysts else "-"
        rules_html += f"""<tr>
          <td class="asset-name">{name}</td>
          <td>{_signal_badge(r.get('signal', ''))}</td>
          <td class="num">{_fmt_price(r.get('entry_price', 0))}</td>
          <td class="num">{_fmt_price(r.get('stop_loss', 0))}</td>
          <td class="num">{_fmt_price(r.get('take_profit', 0))}</td>
          <td style="font-size:11px;color:#c9d1d9;max-width:300px;">{reasoning[:200] if reasoning else desc}</td>
        </tr>"""

    # --- Selected detail ---
    detail_html = ""
    for asset in selected:
        ar = asset_reports.get(asset, {})
        fusion = ar.get("fusion", {})
        sizing = risk.get("asset_sizing", {}).get(asset, {})
        name = ASSET_NAMES.get(asset, asset)
        sig = fusion.get("signal", ar.get("signal", "HOLD"))
        conf = fusion.get("confidence", ar.get("confidence", 0))
        ch = asset_charts.get(asset, "")
        reasoning = fusion.get("llm_reasoning", fusion.get("reasoning", "")) or ar.get("llm_reasoning", ar.get("reasoning", ""))
        key_risks = fusion.get("key_risks") or ar.get("key_risks", [])
        catalysts = fusion.get("catalysts") or ar.get("catalysts", [])
        ch_html = f'<img src="{ch}" class="asset-chart">' if ch else ""
        risks_html = "".join([f'<li>⚠ {r}</li>' for r in key_risks]) if key_risks else ""
        cats_html = "".join([f'<li>▲ {c}</li>' for c in catalysts]) if catalysts else ""
        detail_html += f"""
        <div class="detail-card">
          <div class="detail-header"><h3>{name} {_signal_badge(sig)}</h3><span class="confidence">置信度: {conf}%</span></div>
          <div class="detail-body">
            <div class="detail-info">
              <p><b>入场:</b> {_fmt_price(sizing.get('entry_condition', {}).get('price', 0))}</p>
              <p><b>止损:</b> {_fmt_price(sizing.get('stop_loss_price', 0))}</p>
              <p><b>止盈:</b> {_fmt_price(sizing.get('take_profit_price', 0))}</p>
              <p><b>仓位:</b> {sizing.get('position_pct', 0)}% ({sizing.get('position_usd', 0):.0f} USDT)</p>
            </div>
            <div class="detail-chart">{ch_html}</div>
          </div>
          {f'<div class="llm-reasoning"><b>LLM 分析:</b><br>{reasoning}</div>' if reasoning else ''}
          {f'<div class="risks-catalysts"><div class="rc-col"><b>风险</b><ul>{risks_html}</ul></div><div class="rc-col"><b>催化剂</b><ul>{cats_html}</ul></div></div>' if risks_html or cats_html else ''}
        </div>"""

    total_exposure = risk.get("total_exposure_pct", 0)
    regime = risk.get("volatility_regime", "normal")
    vix = risk.get("vix_level", 0)
    max_pos = risk.get("max_positions", 6)
    news_count = news.get("article_count", 0)
    news_polarity = news.get("avg_polarity", 0)

    html = f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>v2.0 周报 - {week}</title>
<style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ background:#0d1117; color:#c9d1d9; font-family:'Segoe UI',system-ui,sans-serif; padding:20px; }}
.container {{ max-width:1200px; margin:0 auto; }}
h1 {{ color:#58a6ff; font-size:24px; margin-bottom:4px; }}
h2 {{ color:#f0883e; font-size:18px; margin:24px 0 12px; border-bottom:1px solid #30363d; padding-bottom:6px; }}
h3 {{ color:#58a6ff; font-size:14px; margin-bottom:8px; }}
.subtitle {{ color:#8b949e; font-size:13px; margin-bottom:20px; }}
.muted {{ color:#8b949e; font-size:12px; }}
.summary-bar {{ display:flex; gap:12px; flex-wrap:wrap; margin-bottom:24px; }}
.summary-item {{ background:#161b22; border:1px solid #30363d; border-radius:8px; padding:12px 16px; min-width:120px; }}
.summary-item .label {{ font-size:10px; color:#8b949e; text-transform:uppercase; }}
.summary-item .value {{ font-size:18px; font-weight:700; color:#58a6ff; margin-top:4px; }}
.summary-item .value.green {{ color:#16c784; }} .summary-item .value.red {{ color:#ea3943; }}
table {{ width:100%; border-collapse:collapse; background:#161b22; border-radius:8px; overflow:hidden; margin-bottom:8px; }}
th {{ background:#21262d; color:#8b949e; font-size:11px; text-transform:uppercase; padding:8px; text-align:left; }}
td {{ padding:7px 8px; border-bottom:1px solid #21262d; font-size:12px; }}
tr.row-selected {{ background:#1a2332; }} tr.row-selected td {{ border-left:3px solid #58a6ff; }}
.badge {{ display:inline-block; padding:2px 8px; border-radius:4px; font-size:11px; font-weight:700; color:#fff; }}
.asset-name {{ font-weight:600; }} .asset-sym {{ font-size:10px; color:#8b949e; }}
.num {{ text-align:right; font-family:monospace; }} .pos {{ color:#16c784; }} .neg {{ color:#ea3943; }}
.sparkline {{ height:24px; }}
.detail-card {{ background:#161b22; border:1px solid #30363d; border-radius:8px; padding:16px; margin-bottom:16px; }}
.detail-header {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:12px; }}
.detail-header h3 {{ color:#58a6ff; font-size:16px; }}
.detail-body {{ display:flex; gap:20px; }}
.detail-info {{ flex:0 0 200px; font-size:13px; line-height:2; }}
.detail-chart {{ flex:1; }} .asset-chart {{ width:100%; border-radius:4px; }}
.llm-reasoning {{ margin-top:12px; padding:12px; background:#0d1117; border-radius:6px; font-size:12px; line-height:1.7; color:#c9d1d9; border-left:3px solid #a855f7; }}
.risks-catalysts {{ display:flex; gap:20px; margin-top:8px; }}
.rc-col {{ flex:1; font-size:12px; }} .rc-col ul {{ list-style:none; margin-top:4px; }}
.rc-col li {{ padding:2px 0; }}
.no-selection {{ text-align:center; padding:40px; color:#8b949e; }}
.weights-panel {{ background:#161b22; border:1px solid #30363d; border-radius:8px; padding:16px; display:grid; grid-template-columns:1fr 1fr 1fr; gap:16px; }}
.weights-section {{ font-size:12px; }}
.split-bar {{ display:flex; height:24px; border-radius:4px; overflow:hidden; }}
.split-ta {{ background:#58a6ff; display:flex; align-items:center; justify-content:center; font-size:11px; color:#fff; font-weight:600; }}
.split-mac {{ background:#f0883e; display:flex; align-items:center; justify-content:center; font-size:11px; color:#fff; font-weight:600; }}
.wbar-wrap {{ display:flex; align-items:center; gap:6px; margin-bottom:4px; }}
.wbar-name {{ font-size:11px; color:#8b949e; min-width:80px; }}
.wbar {{ flex:1; height:8px; background:#21262d; border-radius:4px; overflow:hidden; }}
.wbar-fill {{ height:100%; border-radius:4px; }}
.wbar-val {{ font-size:11px; font-family:monospace; min-width:50px; }}
.news-panel {{ background:#161b22; border:1px solid #30363d; border-radius:8px; padding:16px; font-size:13px; line-height:1.8; }}
</style></head><body><div class="container">

<h1>BTC/Gold Weekly v2.0 - {week}</h1>
<p class="subtitle">11资产多信号交易系统 | {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>

<div class="summary-bar">
  <div class="summary-item"><div class="label">可用资产</div><div class="value">{report.get('available_count',0)}/11</div></div>
  <div class="summary-item"><div class="label">持仓</div><div class="value">{len(selected)}/{max_pos}</div></div>
  <div class="summary-item"><div class="label">敞口</div><div class="value">{total_exposure}%</div></div>
  <div class="summary-item"><div class="label">VIX</div><div class="value">{vix:.0f}</div></div>
  <div class="summary-item"><div class="label">波动率</div><div class="value">{regime}</div></div>
  <div class="summary-item"><div class="label">胜率</div><div class="value {'green' if perf.get('win_rate',0)>=0.5 else 'red'}">{perf.get('win_rate',0):.0%}</div></div>
  <div class="summary-item"><div class="label">累计盈亏</div><div class="value {'green' if pnl.get('total_pnl',0)>=0 else 'red'}">{pnl.get('total_pnl',0):+.2f}</div></div>
</div>

<h2>11资产信号矩阵</h2>
<table>
<tr><th>资产</th><th>TA信号</th><th>TA信心</th><th>宏观</th><th>新闻</th><th>融合信号</th><th>分数</th><th>置信度</th><th>价格</th><th>30日</th></tr>
{rows_html}
</table>

<h2>TA 指标详情</h2>
<table>
<tr><th>资产</th><th>策略</th><th>信号</th><th>信心</th><th colspan="3">理由</th></tr>
{ta_detail_rows}
</table>

<h2>新闻情绪分析</h2>
<div class="news-panel">
  <p><b>总文章数:</b> {news_count} | <b>整体情绪:</b> {news.get('sentiment','N/A')} | <b>极性:</b> {news_polarity:+.3f}</p>
  <p><b>看多比例:</b> {news.get('sentiment_detail',{}).get('bull_ratio',0):.0%} | <b>看空比例:</b> {news.get('sentiment_detail',{}).get('bear_ratio',0):.0%}</p>
</div>
<table style="margin-top:8px;">
<tr><th>资产</th><th>情绪</th><th>极性</th><th>文章数</th><th>头条</th></tr>
{news_rows}
</table>

{weights_html}

<h2>条件单 (监控用)</h2>
{f'<table><tr><th>资产</th><th>信号</th><th>入场</th><th>止损</th><th>止盈</th><th>LLM分析</th></tr>{rules_html}</table>' if rules_html else '<div class="no-selection">无活跃条件单</div>'}

<h2>持仓详情</h2>
{detail_html if detail_html else '<div class="no-selection">本周无持仓。全部HOLD。</div>'}

<h2>宏观概览</h2>
<div class="news-panel">
  <p><b>偏向:</b> {macro.get('macro_bias','N/A')} (影响: {macro.get('macro_impact',0)})</p>
  <p><b>VIX:</b> {macro.get('vix',{}).get('current','N/A')} | <b>DXY:</b> {macro.get('dxy',{}).get('current','N/A')}</p>
  <p><b>10Y国债:</b> {macro.get('treasury_10y',{}).get('current','N/A')} | <b>联邦基金利率:</b> {macro.get('fed_funds',{}).get('current','N/A')}</p>
  <p><b>总结:</b> {macro.get('macro_summary', macro.get('macro_details', 'N/A'))}</p>
</div>

{f'<h2>本周反思</h2><div class="news-panel">{report.get("reflection","")}</div>' if report.get("reflection") else ''}

</div></body></html>"""
    return html
