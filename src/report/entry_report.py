"""Entry report: per-asset HTML after a trade is opened.

Generates a focused single-asset report containing:
- Entry summary (side, price, size, SL/TP)
- TA indicators (RSI, MACD, trend, momentum, volatility)
- News sentiment (FinBERT scores)
- LLM analysis (reasoning, signal validity, consensus)
- Position tracking placeholders

Output: reports/entry_<ASSET>_<YYYYMMDD_HHMMSS>.html
"""

import json
import logging
from datetime import datetime
from pathlib import Path

logger = logging.getLogger("okx-multiasset-ai-trader.entry-report")

REPORTS_DIR = Path(__file__).resolve().parent.parent.parent / "reports"
ASSET_NAMES_CN = {
    "BTCUSDT": "比特币", "XAUUSDT": "黄金", "TSLAUSDT": "特斯拉",
    "ADBEUSDT": "Adobe", "MSFTUSDT": "微软", "HOODUSDT": "Robinhood",
    "SPYUSDT": "标普500 ETF", "NVDAUSDT": "英伟达", "OPENAIUSDT": "OpenAI",
    "PLTRUSDT": "Palantir", "GOOGLUSDT": "谷歌",
}


def _bar(value: float, max_v: float, color: str) -> str:
    pct = min(abs(value) / max_v * 100, 100) if max_v > 0 else 0
    return f'<div class="bar" style="width:{pct:.0f}%;background:{color}"></div>'


def _format_ta_indicators(ta: dict) -> str:
    """Render TA indicators as a compact table.

    Accepts two formats:
    - Old: {"rsi": 65, "macd": {...}, "momentum": 0, ...}
    - New: {"strategies_count": 8, "aggregated_signal": "LONG", "confidence": 28, "indicators": {SMA_20: 431, ...}}
    """
    if not ta:
        return "<p class=\"muted\">无技术指标数据</p>"
    rows = []
    # Detect new format
    indicators = ta.get("indicators")
    if isinstance(indicators, dict) and indicators:
        # New format: render aggregated + key indicators
        agg = ta.get("aggregated_signal", "N/A")
        conf = ta.get("confidence", 0)
        agg_color = {"LONG": "#16c784", "SHORT": "#ea3943"}.get(agg, "#8b949e")
        rows.append(f'<tr><td>综合信号</td><td><span style="color:{agg_color}">●</span> {agg} (置信度 {conf}/100)</td></tr>')
        # Highlight key indicators
        key_names = [
            ("SMA_20", "SMA20"), ("SMA_50", "SMA50"), ("EMA_200", "EMA200"),
            ("RSI", "RSI(14)"), ("MACD", "MACD"), ("MACD_Signal", "MACD 信号"),
            ("Supertrend", "Supertrend"), ("ADX", "ADX(14)"), ("ATR", "ATR(14)"),
            ("Ichimoku", "Ichimoku"), ("VWMA_20", "VWMA20"),
        ]
        for key, label in key_names:
            if key in indicators:
                val = indicators[key]
                if isinstance(val, (int, float)):
                    if key == "RSI":
                        color = "#ea3943" if val > 70 else "#16c784" if val < 30 else "#8b949e"
                        state = "超买" if val > 70 else "超卖" if val < 30 else "中性"
                        rows.append(f'<tr><td>{label}</td><td><span style="color:{color}">{val:.1f}</span> {state}</td></tr>')
                    elif key == "ADX":
                        state = "强趋势" if val > 25 else "弱趋势"
                        rows.append(f'<tr><td>{label}</td><td>{val:.1f} ({state})</td></tr>')
                    elif key == "ATR":
                        rows.append(f'<tr><td>{label}</td><td>{val:.4f}</td></tr>')
                    else:
                        rows.append(f'<tr><td>{label}</td><td>{val:.2f}</td></tr>')
                else:
                    # String value (e.g. "金叉", "多头排列")
                    color = "#16c784" if any(s in str(val) for s in ["金叉", "多头", "看多", "上升", "bullish"]) else \
                            "#ea3943" if any(s in str(val) for s in ["死叉", "空头", "看空", "下跌", "bearish"]) else "#8b949e"
                    rows.append(f'<tr><td>{label}</td><td><span style="color:{color}">{val}</span></td></tr>')
        # Add a "more" row showing total indicator count
        total = len(indicators)
        rows.append(f'<tr><td>指标总数</td><td class="muted">{total} 项 (含 SMA/EMA/RSI/MACD/Ichimoku/Supertrend/VWMA 等)</td></tr>')
    else:
        # Old format
        trend = ta.get("trend", {})
        if trend:
            direction = trend.get("direction", "neutral")
            ema_20 = trend.get("ema_20", 0)
            ema_50 = trend.get("ema_50", 0)
            d_color = {"bullish": "#16c784", "bearish": "#ea3943", "neutral": "#8b949e"}.get(direction, "#8b949e")
            rows.append(f'<tr><td>趋势</td><td><span style="color:{d_color}">●</span> {direction.upper()} (EMA20={ema_20:.2f}, EMA50={ema_50:.2f})</td></tr>')
        rsi = ta.get("rsi", 0)
        rsi_color = "#ea3943" if rsi > 70 else "#16c784" if rsi < 30 else "#8b949e"
        rsi_state = "超买" if rsi > 70 else "超卖" if rsi < 30 else "中性"
        rows.append(f'<tr><td>RSI(14)</td><td><span style="color:{rsi_color}">{rsi:.1f}</span> {rsi_state}</td></tr>')
        macd = ta.get("macd", {})
        if macd:
            macd_hist = macd.get("histogram", 0)
            m_color = "#16c784" if macd_hist > 0 else "#ea3943"
            macd_label = "看多" if macd_hist > 0 else "看空"
            rows.append(f'<tr><td>MACD</td><td>hist={macd_hist:.4f} <span style="color:{m_color}">{macd_label}</span></td></tr>')
        mom = ta.get("momentum", 0)
        m_color = "#16c784" if mom > 0 else "#ea3943"
        rows.append(f'<tr><td>动量(10d)</td><td><span style="color:{m_color}">{mom:+.2f}%</span></td></tr>')
        vol = ta.get("volatility", 0)
        rows.append(f'<tr><td>波动率(20d)</td><td>{vol:.2f}%</td></tr>')
    return f'<table class="ta">{"".join(rows)}</table>'


def _format_news(news: dict) -> str:
    if not news or not news.get("articles"):
        return "<p class=\"muted\">暂无相关新闻</p>"
    polarity = news.get("avg_polarity", 0)
    pos = news.get("positive_count", 0)
    neg = news.get("negative_count", 0)
    n = pos + neg
    sent = news.get("sentiment", "NEUTRAL")
    s_color = {"BULLISH": "#16c784", "BEARISH": "#ea3943", "NEUTRAL": "#8b949e"}.get(sent, "#8b949e")
    html = f'<div class="news-summary">'
    html += f'<div class="news-stat"><span class="big" style="color:{s_color}">{sent}</span><br>整体情绪 (正{pos}/负{neg})</div>'
    html += f'<div class="news-stat">极性<br><span class="big">{polarity:+.2f}</span></div>'
    html += f'<div class="news-stat">样本<br><span class="big">{n}</span> 篇</div>'
    html += f'</div>'
    return html


def _format_llm(llm: dict) -> str:
    if not llm:
        return "<p class=\"muted\">无 LLM 分析</p>"
    reasoning = llm.get("reasoning", "")
    sva = llm.get("signal_validity_assessment", {})
    consensus = llm.get("consensus_analysis", "")
    counter = llm.get("strongest_counterargument", "")
    risks = llm.get("key_risks", [])
    catalysts = llm.get("catalysts", [])
    confidence = llm.get("confidence", 0)

    parts = []
    if reasoning:
        parts.append(f'<div class="ls"><div class="lt">LLM 推理</div><div class="lr">{reasoning}</div></div>')
    if isinstance(sva, dict) and sva:
        is_valid = sva.get("is_valid", "?")
        strength = sva.get("strength", "?")
        parts.append(f'<div class="ls"><div class="lt">信号有效性</div><div class="lr">有效={is_valid} / 强度={strength}</div></div>')
    if consensus:
        parts.append(f'<div class="ls"><div class="lt">共识分析</div><div class="lr">{consensus}</div></div>')
    if counter:
        parts.append(f'<div class="ls"><div class="lt">反面论据</div><div class="lr">{counter}</div></div>')
    if risks:
        parts.append(f'<div class="ls"><div class="lt">关键风险</div><div class="lr"><ul>{"".join(f"<li>{r}</li>" for r in risks)}</ul></div></div>')
    if catalysts:
        parts.append(f'<div class="ls"><div class="lt">催化剂</div><div class="lr"><ul>{"".join(f"<li>{c}</li>" for c in catalysts)}</ul></div></div>')
    if confidence:
        parts.append(f'<div class="ls"><div class="lt">置信度</div><div class="lr">{confidence}/100</div></div>')
    return "".join(parts) if parts else "<p class=\"muted\">无 LLM 分析</p>"


def generate_entry_report(asset: str, side: str, entry_price: float,
                           stop_loss: float, take_profit: float,
                           position_usd: float,
                           ta_indicators: dict = None,
                           news_sentiment: dict = None,
                           llm_analysis: dict = None,
                           extra_notes: str = "") -> str:
    """Generate single-asset entry report HTML.

    Returns the absolute path of the saved report.
    """
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    name_cn = ASSET_NAMES_CN.get(asset, asset)
    now = datetime.now()
    timestamp = now.strftime("%Y%m%d_%H%M%S")
    filename = f"entry_{asset}_{timestamp}.html"
    out_path = REPORTS_DIR / filename

    side_cn = "做多" if side == "buy" else "做空"
    side_color = "#16c784" if side == "buy" else "#ea3943"

    sl_pct = abs(entry_price - stop_loss) / entry_price * 100 if entry_price > 0 and stop_loss > 0 else 0
    tp_pct = abs(take_profit - entry_price) / entry_price * 100 if entry_price > 0 and take_profit > 0 else 0

    html = f"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<title>开仓报告 - {name_cn} ({asset})</title>
<style>
body {{ font-family: 'Microsoft YaHei', sans-serif; background: #0d1117; color: #c9d1d9; margin: 0; padding: 24px; }}
h1, h2, h3 {{ color: #fff; }}
.container {{ max-width: 1100px; margin: 0 auto; }}
.header {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 20px 24px; margin-bottom: 16px; }}
.header-row {{ display: flex; justify-content: space-between; align-items: center; }}
.asset {{ font-size: 28px; font-weight: 700; }}
.side {{ font-size: 22px; padding: 6px 14px; border-radius: 6px; background: {side_color}22; color: {side_color}; border: 1px solid {side_color}; }}
.section {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 18px 22px; margin-bottom: 14px; }}
.section h2 {{ margin-top: 0; font-size: 16px; color: #8b949e; text-transform: uppercase; letter-spacing: 1px; }}
.entry-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }}
.entry-cell {{ background: #0d1117; padding: 14px; border-radius: 6px; border: 1px solid #21262d; }}
.entry-cell .lbl {{ font-size: 11px; color: #8b949e; text-transform: uppercase; }}
.entry-cell .val {{ font-size: 22px; font-weight: 600; margin-top: 4px; color: #fff; }}
.entry-cell .sub {{ font-size: 12px; color: #8b949e; margin-top: 2px; }}
table.ta {{ width: 100%; border-collapse: collapse; }}
table.ta td {{ padding: 8px 12px; border-bottom: 1px solid #21262d; }}
table.ta td:first-child {{ color: #8b949e; width: 120px; font-size: 12px; }}
.muted {{ color: #6e7681; font-style: italic; }}
.news-summary {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }}
.news-stat {{ background: #0d1117; padding: 14px; border-radius: 6px; text-align: center; border: 1px solid #21262d; }}
.news-stat .big {{ font-size: 24px; font-weight: 600; }}
.ls {{ background: #0d1117; padding: 12px 16px; border-radius: 6px; margin-bottom: 8px; border-left: 3px solid #58a6ff; }}
.lt {{ font-size: 12px; color: #58a6ff; text-transform: uppercase; margin-bottom: 4px; letter-spacing: 1px; }}
.lr {{ line-height: 1.6; font-size: 14px; }}
.lr ul {{ margin: 4px 0 0 0; padding-left: 20px; }}
.footer {{ text-align: center; color: #6e7681; font-size: 12px; margin-top: 24px; }}
</style>
</head>
<body>
<div class="container">
<div class="header">
  <div class="header-row">
    <div>
      <div class="asset">{name_cn} ({asset})</div>
      <div style="color:#8b949e;margin-top:4px">开仓时间: {now.strftime("%Y-%m-%d %H:%M:%S")}</div>
    </div>
    <div class="side">{side_cn}</div>
  </div>
</div>

<div class="section">
  <h2>入场信息</h2>
  <div class="entry-grid">
    <div class="entry-cell"><div class="lbl">入场价</div><div class="val">{entry_price:.4f}</div></div>
    <div class="entry-cell"><div class="lbl">仓位金额</div><div class="val">${position_usd:.2f}</div></div>
    <div class="entry-cell"><div class="lbl">止损 ({sl_pct:.1f}%)</div><div class="val" style="color:#ea3943">{stop_loss:.4f}</div></div>
    <div class="entry-cell"><div class="lbl">止盈 ({tp_pct:.1f}%)</div><div class="val" style="color:#16c784">{take_profit:.4f}</div></div>
  </div>
</div>

<div class="section">
  <h2>技术指标 (TA)</h2>
  {_format_ta_indicators(ta_indicators or {})}
</div>

<div class="section">
  <h2>新闻情绪 (FinBERT)</h2>
  {_format_news(news_sentiment or {})}
</div>

<div class="section">
  <h2>LLM 决策分析</h2>
  {_format_llm(llm_analysis or {})}
</div>
"""

    if extra_notes:
        html += f"""
<div class="section">
  <h2>附加说明</h2>
  <div style="line-height:1.6">{extra_notes}</div>
</div>
"""

    html += f"""
<div class="footer">由 BTC/Gold Weekly Monitor 自动生成 · {now.strftime("%Y-%m-%d %H:%M:%S")} · 仅供内部参考，不构成投资建议</div>
</div>
</body>
</html>"""

    out_path.write_text(html, encoding="utf-8")
    logger.info(f"Entry report saved: {out_path}")
    return str(out_path)


def generate_entry_report_from_rule(rule: dict, position_usd: float) -> str:
    """Generate entry report from a triggered condition rule.

    Pulls TA, news, LLM data from the rule itself and current market data.
    """
    asset = rule.get("asset", "")
    side = "buy" if rule.get("signal") == "LONG" else "sell"
    return generate_entry_report(
        asset=asset,
        side=side,
        entry_price=rule.get("entry_price", 0) or rule.get("trigger_price", 0),
        stop_loss=rule.get("stop_loss", 0),
        take_profit=rule.get("take_profit", 0),
        position_usd=position_usd,
        ta_indicators=rule.get("ta_indicators", {}),
        news_sentiment=rule.get("news_sentiment", {}),
        llm_analysis={
            "reasoning": rule.get("llm_reasoning", ""),
            "signal_validity_assessment": rule.get("signal_validity_assessment", {}),
            "consensus_analysis": rule.get("consensus_analysis", ""),
            "strongest_counterargument": rule.get("strongest_counterargument", ""),
            "key_risks": rule.get("key_risks", []),
            "catalysts": rule.get("catalysts", []),
            "confidence": rule.get("confidence", 0),
        },
    )
