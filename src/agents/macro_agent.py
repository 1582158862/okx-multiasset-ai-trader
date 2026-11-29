"""Macro Agent — v2.0: simplified 4-indicator assessment for multi-asset TradFi.

Indicators: VIX, DXY, 10Y-2Y Spread, Fed Funds Rate
Output: unified macro bias (RISK_ON / RISK_OFF / NEUTRAL) + impact score
"""

from src.data.macro import run_macro_assessment
from src.state import AgentState, SignalResult


def macro_agent(state: AgentState) -> dict:
    """v2.0 LangGraph node: Macro assessment across 4 core indicators."""
    macro_raw = state.get("macro_data", {})

    total_impact, bias, summary, details = run_macro_assessment(macro_raw)

    # Map impact to signal
    if total_impact >= 2:
        signal = "LONG"
    elif total_impact <= -2:
        signal = "SHORT"
    else:
        signal = "HOLD"

    confidence = min(abs(total_impact) * 12 + 25, 75)

    macro_data = macro_raw.copy() if isinstance(macro_raw, dict) else {}
    macro_data.update({
        "macro_summary": summary,
        "macro_bias": bias,
        "macro_details": details,
        "macro_impact": total_impact,
    })

    return {
        "macro_signal": SignalResult(
            signal=signal,
            confidence=confidence,
            reasoning=f"宏观({len(details)}指标): {summary}",
        ),
        "macro_data": macro_data,
        "macro_details": details,
        "macro_bias": bias,
    }