"""Portfolio Agent — v2.0: multi-asset report assembly + weekly reflection.

Key changes:
- Reports on all 11 assets, highlights selected 1-3
- Weekly reflection: trigger history, win rate, P&L summary
- Condition rules output for monitor daemon
"""

from datetime import datetime

import pandas as pd

from src.state import AgentState
from src.utils.config import ASSETS
from src.utils.rule_validator import validate_rule, build_rule


def portfolio_agent_multi(state: AgentState) -> dict:
    """v2.0 LangGraph node: Final portfolio report with reflection."""
    asset_fusion = state.get("asset_fusion", {})
    risk = state.get("risk_assessment", {})
    macro_data = state.get("macro_data", {})
    news = state.get("news_analysis")
    pnl_record = state.get("pnl_record")
    perf_summary = state.get("performance_summary")
    selected_assets = state.get("selected_assets", [])
    asset_results = state.get("asset_results", {})

    # Build per-asset report
    asset_reports = {}
    for asset in ASSETS:
        fusion = asset_fusion.get(asset, {})
        ar = asset_results.get(asset, {})
        ta = ar.get("ta")
        sizing = risk.get("asset_sizing", {}).get(asset, {})

        asset_md = state.get("market_data", {}).get(asset)
        daily = asset_md.get("daily") if isinstance(asset_md, dict) else None
        current_price = float(daily["close"].iloc[-1]) if daily is not None and not daily.empty else 0

        asset_reports[asset] = {
            "signal": fusion.get("signal", "HOLD"),
            "confidence": fusion.get("confidence", 0),
            "fused_score": fusion.get("fused_score", 0),
            "position_pct": sizing.get("position_pct", 0),
            "position_usd": sizing.get("position_usd", 0),
            "stop_loss": sizing.get("stop_loss_price", 0),
            "take_profit": sizing.get("take_profit_price", 0),
            "current_price": current_price,
            "entry_condition": sizing.get("entry_condition"),
            "is_selected": asset in selected_assets,
            "reasoning": fusion.get("reasoning", ""),
            "llm_reasoning": fusion.get("llm_reasoning", ""),
            "entry_plans": fusion.get("entry_plans", []),
            "opportunity_levels": fusion.get("opportunity_levels", {}),
            "key_risks": fusion.get("key_risks", []),
            "catalysts": fusion.get("catalysts", []),
            "ta_signal": ta.signal if ta else "N/A",
            "ta_confidence": ta.confidence if ta else 0,
            "ta_details": ar.get("ta_details", []),
        }

    # Build weekly reflection
    reflection = _build_weekly_reflection(pnl_record, perf_summary, risk)

    # Market overview
    market_overview = _build_market_overview(macro_data, news)

    # Condition rules for monitor daemon (v2.0: opportunity rules for ALL assets)
    market_data = state.get("market_data", {})
    condition_rules = _build_condition_rules(selected_assets, asset_reports, risk, market_data)

    week_num = f"{datetime.now().strftime('%Y')}-W{pd.Timestamp.now().isocalendar()[1]}"

    report = {
        "week": week_num,
        "analysis_date": datetime.now().strftime("%Y-%m-%d"),
        "version": "2.0",
        "assets": asset_reports,
        "selected_assets": selected_assets,
        "macro_summary": macro_data.get("macro_summary", ""),
        "macro_bias": macro_data.get("macro_bias", ""),
        "macro_details": macro_data.get("macro_details", []),
        "macro_impact": macro_data.get("macro_impact", 0),
        "news_analysis": news,
        "risk_assessment": risk,
        "performance_summary": perf_summary,
        "reflection": reflection,
        "market_overview": market_overview,
        "available_count": len([a for a in ASSETS if asset_reports.get(a)]),
        "condition_rules": condition_rules,
        "account_balance": 0,
        "total_exposure": risk.get("total_exposure_pct", 0),
    }

    # v1.x compat
    report["btc"] = asset_reports.get("BTCUSDT", {})
    report["xauusd"] = asset_reports.get("XAUUSDT", {})

    return {"final_report": report}


def _build_weekly_reflection(pnl_record: dict | None, perf_summary: dict | None, risk: dict) -> str:
    """Build weekly reflection text from P&L and performance."""
    parts = []

    if perf_summary and perf_summary.get("available"):
        wr = perf_summary.get("win_rate", 0)
        total = perf_summary.get("total_count", 0)
        pnl = perf_summary.get("cumulative_pnl", 0)

        if total > 0:
            if wr < 0.4:
                parts.append(f"⚠ 近{total}周胜率仅{wr:.0%}，累计盈亏{pnl:+.2f}U。建议降低仓位，审视信号冲突。")
            elif wr < 0.55:
                parts.append(f"近{total}周胜率{wr:.0%}，累计盈亏{pnl:+.2f}U。表现尚可，保持警惕。")
            else:
                parts.append(f"✅ 近{total}周胜率{wr:.0%}，累计盈亏{pnl:+.2f}U。信号质量良好。")

    if risk.get("pnl_feedback"):
        parts.append(risk["pnl_feedback"])

    # Correlation warning
    corr = risk.get("correlation", {})
    if corr.get("high_corr_pairs"):
        pairs_str = ", ".join(f"{a}/{b}({c})" for a, b, c in corr["high_corr_pairs"])
        parts.append(f"⚠ 持仓相关性过高: {pairs_str}，已降低总敞口至{risk.get('total_exposure_pct', 0)}%。")

    if not parts:
        parts.append("首次运行或数据不足，暂无反思。")

    return "\n".join(parts)


def _build_market_overview(macro_data: dict, news: dict | None) -> str:
    """One-paragraph market environment summary."""
    parts = []

    summary = macro_data.get("macro_summary", "")
    if summary:
        parts.append(f"宏观: {summary}")

    if news and news.get("article_count", 0) > 0:
        sent = news.get("sentiment", "NEUTRAL")
        pol = news.get("avg_polarity", 0)
        parts.append(f"新闻情绪: {sent} (polarity={pol:+.2f}, {news.get('article_count', 0)}篇)")

    return "。".join(parts) + "。" if parts else "市场环境数据不足。"


def _build_condition_rules(selected_assets: list[str], asset_reports: dict, risk: dict,
                           market_data: dict | None = None) -> list[dict]:
    """Build condition rules for the monitor daemon to watch.

    v2.1: LLM-authored ``entry_plans`` are the single source of entry levels.
    Each plan becomes its own rule (one asset can thus carry several rules in
    different directions). Only when the LLM supplied no usable plan do we fall
    back to the ATR-based opportunity rule, clearly tagged source="atr".
    """
    rules = []
    sizing_all = risk.get("asset_sizing", {})

    for asset in ASSETS:
        report = asset_reports.get(asset, {})
        fusion = report.get("fusion", report)
        signal = fusion.get("signal", report.get("signal", "HOLD"))
        confidence = fusion.get("confidence", report.get("confidence", 0))
        current_price = report.get("current_price", 0)
        sizing = sizing_all.get(asset, {})
        atr_pct = sizing.get("atr_pct", 0.02) or 0.02

        if current_price <= 0:
            continue

        # ---- Path 1: structured LLM entry plans (may be multiple) ----
        plans = fusion.get("entry_plans") or report.get("entry_plans") or []
        llm_rules = []
        for plan in plans:
            direction = plan.get("direction", "").upper()
            entry = float(plan.get("entry", 0) or 0)
            if direction not in ("LONG", "SHORT") or entry <= 0:
                continue
            is_direct = asset in selected_assets and direction == signal and signal != "HOLD"
            rule_type = "direct_entry" if is_direct else (
                "opportunity_dip_buy" if direction == "LONG" else "opportunity_rally_sell"
            )
            rule = build_rule(
                asset, direction, entry,
                plan.get("stop_loss", 0), plan.get("take_profit", 0),
                rule_type, source="llm", confirm=plan.get("confirm"),
                condition_desc=plan.get("desc", ""), confidence=confidence,
                position_usd=sizing.get("position_usd", 0) if is_direct else 0,
                atr_pct=atr_pct,
                extra={
                    "llm_reasoning": fusion.get("llm_reasoning", ""),
                    "key_risks": fusion.get("key_risks", []),
                    "catalysts": fusion.get("catalysts", []),
                },
            )
            if rule:
                llm_rules.append(rule)

        if llm_rules:
            rules.extend(llm_rules)
            continue

        # ---- Path 2: ATR fallback (no usable LLM plan) ----
        # v2.1 user decision: an asset the LLM never reviewed (not top-6 and
        # not selected) must never open a live position. Its ATR rule is kept
        # for dashboard visibility only (watch_only), until the next weekly
        # LLM run or a single-asset re-evaluation produces an LLM plan.
        atr_val = current_price * atr_pct
        if asset in selected_assets and signal != "HOLD":
            sl = sizing.get("stop_loss_price", report.get("stop_loss", 0))
            tp = sizing.get("take_profit_price", report.get("take_profit", 0))
            rule = build_rule(
                asset, signal, current_price, sl, tp, "direct_entry",
                source="atr", confidence=confidence,
                position_usd=sizing.get("position_usd", 0), atr_pct=atr_pct,
                condition_desc=f"ATR兜底直接入场（无LLM点位，仅观察不开仓）",
                extra={"watch_only": True},
            )
            if rule:
                rules.append(rule)
            continue

        # HOLD / unselected: one ATR opportunity rule in the bias direction
        fused_score = fusion.get("fused_score", report.get("fused_score", 0))
        bias = "LONG" if fused_score > 0 else "SHORT" if fused_score < 0 else None
        if bias == "LONG":
            entry = current_price - atr_val * 2
            rule = build_rule(
                asset, "LONG", entry, entry - atr_val * 2, entry + atr_val * 4,
                "opportunity_dip_buy", source="atr", confidence=confidence,
                atr_pct=atr_pct, condition_desc=f"ATR兜底（仅观察，未过LLM不开仓）：如果跌至{entry:.4g}",
                extra={"watch_only": True},
            )
        elif bias == "SHORT":
            entry = current_price + atr_val * 2
            rule = build_rule(
                asset, "SHORT", entry, entry + atr_val * 2, entry - atr_val * 4,
                "opportunity_rally_sell", source="atr", confidence=confidence,
                atr_pct=atr_pct, condition_desc=f"ATR兜底（仅观察，未过LLM不开仓）：如果涨至{entry:.4g}",
                extra={"watch_only": True},
            )
        else:
            rule = None
        if rule:
            rules.append(rule)

    # Single chokepoint: every rule (LLM or ATR) is direction-validated.
    for rule in rules:
        validate_rule(rule, atr_pct=rule.get("atr_pct", 0.02) or 0.02)

    return rules


# v1.x compat
def portfolio_agent(state: AgentState) -> dict:
    """v1.x compat: delegate to multi-asset portfolio agent."""
    return portfolio_agent_multi(state)