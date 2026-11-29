"""Fed Watch Agent -- FOMC tone analysis + next meeting prediction."""

from src.state import AgentState, SignalResult


def fed_agent(state: AgentState) -> dict:
    """LangGraph node: Fed Watch -- analyze FOMC statements and predict next meeting tone."""

    fed_data = _fetch_and_analyze_fed(state)
    return {
        "fed_attitude": SignalResult(
            signal=fed_data.get("signal", "NEUTRAL"),
            confidence=fed_data.get("confidence", 30),
            reasoning=fed_data.get("reasoning", ""),
        ),
        "fed_details": fed_data,
    }


def _fetch_and_analyze_fed(state: AgentState) -> dict:
    """
    Fetch FOMC statements from Fed official feed,
    analyze tone, compare with macro data, and predict next meeting stance.
    """
    try:
        from src.data.fed_policy import fetch_fed_policy_data
        fed_raw = fetch_fed_policy_data()
    except Exception as e:
        return {
            "available": False,
            "signal": "NEUTRAL",
            "confidence": 0,
            "reasoning": f"获取FOMC数据失败: {e}",
            "error": str(e),
        }

    if not fed_raw.get("available"):
        return {
            "available": False,
            "signal": "NEUTRAL",
            "confidence": 0,
            "reasoning": fed_raw.get("error", "数据不可用"),
        }

    # Macro context
    macro = state.get("macro_data", {})
    # Get key macro indicators from macro details if available
    macro_details = macro.get("macro_details", [])
    macro_summary = macro.get("macro_summary", "")

    # --- Analysis ---
    latest_tone = fed_raw.get("latest_tone", "NEUTRAL")
    tone_shift = fed_raw.get("tone_shift", "")
    hawkish = fed_raw.get("latest_hawkish_count", 0)
    dovish = fed_raw.get("latest_dovish_count", 0)
    statements = fed_raw.get("statements", [])

    # Convert tone to signal
    if latest_tone in ("DOVISH", "SLIGHTLY_D"):
        signal = "DOVISH"
        base_confidence = 40 + dovish * 5
    elif latest_tone in ("HAWKISH", "SLIGHTLY_H"):
        signal = "HAWKISH"
        base_confidence = 40 + hawkish * 5
    else:
        signal = "NEUTRAL"
        base_confidence = 30

    # Build prediction
    prediction = _predict_next_meeting(latest_tone, macro_summary, macro_details, fed_raw)

    # Build reasoning
    reasoning_parts = []
    reasoning_parts.append(f"最新FOMC态度: {latest_tone} (鸽{dovish}词/鹰{hawkish}词)")
    if tone_shift:
        reasoning_parts.append(f"态度变化: {tone_shift}")
    if statements:
        latest = statements[0]
        reasoning_parts.append(f"最新声明: {latest.get('title', '')[:80]} ({latest.get('date', '')})")
    if macro_summary:
        reasoning_parts.append(f"宏观环境: {macro_summary[:150]}")

    # Balance sheet context
    bs_trend = fed_raw.get("balance_sheet_trend", "")
    bs_summary = fed_raw.get("balance_sheet_summary", "")
    fed_funds = fed_raw.get("fed_funds_summary", "")
    dot_plot_summary = fed_raw.get("dot_plot_summary", "")
    if bs_summary:
        reasoning_parts.append(f"资产负债表: {bs_summary}")
    if fed_funds:
        reasoning_parts.append(f"利率: {fed_funds}")
    if dot_plot_summary:
        reasoning_parts.append(f"点阵图对比: {dot_plot_summary}")

    reasoning_parts.append(f"下次议息预测: {prediction}")

    reasoning = "; ".join(reasoning_parts)
    confidence = min(max(base_confidence, 10), 80)

    return {
        "available": True,
        "signal": signal,
        "confidence": confidence,
        "reasoning": reasoning,
        "latest_tone": latest_tone,
        "tone_shift": tone_shift,
        "hawkish_count": hawkish,
        "dovish_count": dovish,
        "statement_count": fed_raw.get("statement_count", 0),
        "next_meeting_prediction": prediction,
        "statements": statements,
        "tone_comparison": fed_raw.get("tone_comparison", {}),
        "balance_sheet_trend": bs_trend,
        "balance_sheet_summary": bs_summary,
        "fed_funds_summary": fed_funds,
    }


def _predict_next_meeting(latest_tone: str, macro_summary: str, macro_details: list, fed_raw: dict) -> str:
    """
    Predict Fed's next meeting action based on current tone + macro data.

    This is a rule-based model that combines:
    1. Current FOMC statement tone
    2. Tone shift direction
    3. Key macro indicators (CPI, unemployment, Fed Funds rate trend)
    """
    signals = []

    # 1. FOMC tone signal
    if latest_tone in ("DOVISH", "SLIGHTLY_D"):
        signals.append("dovish")
    elif latest_tone in ("HAWKISH", "SLIGHTLY_H"):
        signals.append("hawkish")
    else:
        signals.append("neutral")

    # 2. Tone shift
    tone_shift = fed_raw.get("tone_shift", "")
    if "偏鸽" in tone_shift:
        signals.append("softening")
    elif "偏鹰" in tone_shift:
        signals.append("tightening")

    # 3. Macro context (extract key macro indicators)
    for d in macro_details:
        indicator = d.get("indicator", "")
        regime = d.get("regime", "")
        if indicator == "联邦基金利率" and regime == "降息周期":
            signals.append("cutting")
        elif indicator == "联邦基金利率" and regime == "加息周期":
            signals.append("hiking")
        elif indicator == "CPI 通胀" and "通胀" in regime:
            if "高" in regime or "粘性" in regime:
                signals.append("inflationary")
        elif indicator == "失业率" and regime == "恶化":
            signals.append("labor_weak")

    # Combine signals
    dovish_count = signals.count("dovish") + signals.count("softening") + signals.count("cutting") + signals.count("labor_weak")
    hawkish_count = signals.count("hawkish") + signals.count("tightening") + signals.count("inflationary")

    if dovish_count > hawkish_count + 1:
        prediction = "偏鸽预期 - 下次议息可能讨论降息或维持当前宽松"
    elif hawkish_count > dovish_count + 1:
        prediction = "偏鹰预期 - 下次议息可能讨论加息或维持紧缩"
    else:
        prediction = "中性预期 - 下次议息大概率维持利率不变"

    return prediction
