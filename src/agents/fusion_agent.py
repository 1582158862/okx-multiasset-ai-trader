"""Fusion Agent -- enhanced bull/bear debate + LLM Judge+Auditor double-check."""

import logging

from src.state import AgentState, SignalResult

logger = logging.getLogger("okx-multiasset-ai-trader.fusion")

ASSET_NAMES = {
    "TSLAUSDT": "Tesla", "ADBEUSDT": "Adobe", "MSFTUSDT": "Microsoft",
    "HOODUSDT": "Robinhood", "SPYUSDT": "S&P 500", "NVDAUSDT": "NVIDIA",
    "BTCUSDT": "Bitcoin", "XAUUSDT": "Gold", "OPENAIUSDT": "OpenAI",
    "PLTRUSDT": "Palantir", "GOOGLUSDT": "Alphabet",
}


def _build_debate_points(ta_signal, macro_signal, news, last_report, fed_signal=None) -> dict:
    """Build structured Bull vs Bear arguments from all signals."""
    bull_args = []
    bear_args = []

    # TA arguments
    if ta_signal:
        if ta_signal.signal == "LONG":
            bull_args.append(f"TA给出明确做多信号 (置信度{ta_signal.confidence}%)")
            if ta_signal.stop_loss:
                bull_args.append(f"ATR止损设在{ta_signal.stop_loss:.0f}, 风险可控")
            if ta_signal.confidence >= 60:
                bull_args.append(f"TA信心较高({ta_signal.confidence}%)，信号可信")
        elif ta_signal.signal == "SHORT":
            bear_args.append(f"TA给出明确做空信号 (置信度{ta_signal.confidence}%)")
            if ta_signal.confidence >= 60:
                bear_args.append(f"TA信心较高({ta_signal.confidence}%)，信号可信")
        else:
            bear_args.append("TA信号观望，方向不明，不宜重仓")

    # Macro arguments
    if macro_signal:
        if macro_signal.signal == "LONG":
            bull_args.append(f"宏观环境支持做多: {macro_signal.reasoning}")
        elif macro_signal.signal == "SHORT":
            bear_args.append(f"宏观环境偏空: {macro_signal.reasoning}")
        else:
            bear_args.append("宏观信号中性，不足以支撑方向性交易")

    # News sentiment overlay
    if news and news.get("important_article_count", 0) > 0:
        sent = news.get("sentiment", "NEUTRAL")
        detail = news.get("sentiment_detail", {})
        imp_count = news["important_article_count"]
        if sent == "BULLISH":
            bull_args.append(f"新闻情绪偏多 ({imp_count}篇重要文章, bull_ratio={detail.get('bull_ratio', 0):.0%})")
        elif sent == "BEARISH":
            bear_args.append(f"新闻情绪偏空 ({imp_count}篇重要文章, bear_ratio={detail.get('bear_ratio', 0):.0%})")
        # Key events that could move price
        for evt in (news.get("key_events") or [])[:3]:
            bear_args.append(f"关注事件: {evt['event']} ({evt['mentions']}次提及)") if evt.get("weight", 0) > 1.5 else None

    # Consensus check
    if ta_signal and macro_signal:
        if ta_signal.signal == macro_signal.signal and ta_signal.signal != "HOLD":
            bull_args.append(f"TA与宏观信号一致({ta_signal.signal})，共振增强")
        elif ta_signal.signal != macro_signal.signal:
            if ta_signal.signal != "HOLD" and macro_signal.signal != "HOLD":
                bear_args.append("TA与宏观信号方向冲突，可靠性下降")

    # Fed Watch overlay
    if fed_signal and fed_signal.signal != "NEUTRAL":
        if fed_signal.signal == "HAWKISH":
            bear_args.append(f"美联储态度偏鹰: {fed_signal.reasoning[:80]}")
        elif fed_signal.signal == "DOVISH":
            bull_args.append(f"美联储态度偏鸽: {fed_signal.reasoning[:80]}")

    return {"bull_args": bull_args, "bear_args": bear_args}


def _math_fusion(ta_signal, macro_signal, news, fed_signal=None) -> dict:
    """Mathematical fusion with Fed (0.2), TA (0.5), Macro (0.3), regime-aware adjustments."""
    signal_map = {"LONG": 1, "HOLD": 0, "SHORT": -1}
    ta_score = signal_map[ta_signal.signal] * ta_signal.confidence / 100 if ta_signal else 0
    mac_score = signal_map[macro_signal.signal] * macro_signal.confidence / 100 if macro_signal else 0

    # Get dynamic TA vs Macro weight split
    from src.utils.weight_adjuster import get_weight_adjuster
    weight_adjuster = get_weight_adjuster()
    ta_split, mac_split = weight_adjuster.get_ta_macro_split()

    # Fed weight: baseline 0.2, can be overridden by adjuster
    fed_weight = weight_adjuster.weights.get("fed_weight", 0.2)
    remaining = 1.0 - fed_weight  # 0.8

    # Apply dynamic split to remaining portion
    ta_weight = ta_split * remaining
    macro_weight = mac_split * remaining

    # v2.0: Ensure TA has minimum 45% weight (prevents over-reliance on macro → too many HOLDs)
    if ta_weight < 0.45:
        ta_weight = 0.45
        macro_weight = remaining - ta_weight  # rebalance

    # Fed score: HAWKISH = -1 (bear/风险资产), DOVISH = 1 (bull/流动性)
    fed_score = 0
    if fed_signal and fed_signal.signal in ("HAWKISH", "DOVISH"):
        fed_dir = {"HAWKISH": -1, "DOVISH": 1}
        fed_score = fed_dir[fed_signal.signal] * fed_signal.confidence / 100

    fused = ta_score * ta_weight + mac_score * macro_weight + fed_score * fed_weight
    confidence = int(abs(fused) * 100)

    # --- Regime-aware adjustments ---

    # 1. Consensus bonus: all three agree + high confidence
    signals_agree = True
    if ta_signal and macro_signal and ta_signal.signal == macro_signal.signal and ta_signal.signal != "HOLD":
        if ta_signal.confidence >= 50 and macro_signal.confidence >= 50:
            confidence = min(confidence + 10, 95)
            fused *= 1.15
            # Fed aligns with TA+Macro → even stronger consensus
            if fed_signal and fed_signal.signal == "DOVISH" and ta_signal.signal == "LONG":
                confidence = min(confidence + 5, 95)
            elif fed_signal and fed_signal.signal == "HAWKISH" and ta_signal.signal == "SHORT":
                confidence = min(confidence + 5, 95)
            else:
                # Fed conflicts: slight penalty
                confidence = max(confidence - 5, 5)
                fused *= 0.9
    else:
        signals_agree = False

    # 2. Divergence penalty: TA vs Macro conflicting
    if ta_signal and macro_signal:
        if ta_signal.signal != macro_signal.signal and ta_signal.signal != "HOLD" and macro_signal.signal != "HOLD":
            confidence = max(confidence - 20, 5)
            fused *= 0.8

    # 3. News sentiment overlay with dynamic weight factor
    if news and news.get("sentiment") and ta_signal:
        news_map = {"BULLISH": 1, "NEUTRAL": 0, "BEARISH": -1}
        news_dir = news_map.get(news["sentiment"], 0)
        ta_dir = signal_map[ta_signal.signal]
        if news_dir != 0 and ta_dir != 0:
            # Get news weight factor from adjuster
            news_weight_factor = weight_adjuster.get_news_weight_factor()
            if news_dir == ta_dir:
                # News confirms TA direction
                base_adjustment = 5
                adjustment = int(base_adjustment * news_weight_factor)
                confidence = min(confidence + adjustment, 95)
            else:
                # News contradicts TA direction
                base_adjustment = -10
                adjustment = int(base_adjustment * news_weight_factor)
                confidence = max(confidence + adjustment, 5)

    # Signal classification (v2.0: threshold lowered from 0.15 to 0.08)
    if fused > 0.08:
        signal = "LONG"
    elif fused < -0.08:
        signal = "SHORT"
    else:
        signal = "HOLD"

    confidence = min(max(confidence, 5), 90)

    return {
        "signal": signal,
        "confidence": confidence,
        "fused_score": round(fused, 3),
        "ta_score": round(ta_score, 3),
        "macro_score": round(mac_score, 3),
        "fed_score": round(fed_score, 3),
        "ta_weight": round(ta_weight, 3),
        "macro_weight": round(macro_weight, 3),
        "fed_weight": round(fed_weight, 3),
    }


def _self_critic(fused: dict, ta_signal, macro_signal, news) -> dict:
    """Self-critic: validate the fusion decision with multi-factor checks."""
    reasons = []

    # 1. High TA confidence but low fusion -> macro dragging
    if ta_signal and ta_signal.confidence > 65 and fused["confidence"] < 30:
        reasons.append(f"TA高信心({ta_signal.confidence}%)但融合后低({fused['confidence']}%): 宏观/新闻信号严重拖后腿")

    # 2. Both agree but still low confidence -> market uncertainty
    if (ta_signal and macro_signal and
        ta_signal.signal == macro_signal.signal and ta_signal.signal != "HOLD" and
        fused["confidence"] < 35):
        reasons.append("TA与宏观一致但整体信心不足: 可能处于转折期，建议减仓观察")

    # 3. Very low confidence -> do not trade
    if fused["confidence"] < 15:
        reasons.append("整体信心极低: 建议空仓观望，等待明确信号")

    # 4. High confidence but divergent inputs -> fragile consensus
    if fused["confidence"] > 50:
        if abs(fused["ta_score"]) > 0.3 and abs(fused["macro_score"]) < 0.1:
            reasons.append("融合信心主要由TA驱动，宏观支持不足，信号可能脆弱")
        if abs(fused["macro_score"]) > 0.3 and abs(fused["ta_score"]) < 0.1:
            reasons.append("融合信心主要由宏观驱动，技术面不支持，需等待确认")

    # 5. Stop loss from TA
    if ta_signal and ta_signal.stop_loss and ta_signal.stop_loss > 0:
        reasons.append(f"技术止损: {ta_signal.stop_loss:.0f}")

    # 6. News event risk
    if news:
        imp_count = news.get("important_article_count", 0)
        if imp_count > 5 and news.get("sentiment") == "BEARISH":
            reasons.append(f"{imp_count}篇重要负面新闻，事件风险较高")

    return {"critic_reasons": reasons, "adjusted_confidence": fused["confidence"]}


# ---------------------------------------------------------------------------
# Enhanced LLM Judge + Auditor system
# ---------------------------------------------------------------------------

_JUDGE_SYSTEM_PROMPT = """你是一名首席投资官(CIO)。你的唯一输出是一个合法的JSON对象，不要输出JSON以外的任何文本。

你必须用中文分析以下内容：信号有效性、共识分析、风险收益比、反面论据、置信度校准。

然后输出一个JSON对象，包含以下字段（所有文本字段必须用中文填写）：
- "signal": "LONG"、"SHORT"或"HOLD"之一
- "confidence": 0-100的整数
- "stop_loss": 止损价格浮点数。做多时在支撑位下方，做空时在阻力位上方，HOLD时为0。
- "take_profit": 止盈价格浮点数。做多时在入场点上方，做空时在入场点下方，HOLD时为0。
- "reasoning": 字符串，详细解释你的决策逻辑。必须包含：为什么选择这个方向、入场点位的逻辑、止损为什么设在那个价位、止盈为什么设在那个价位。全部用中文。
- "signal_validity_assessment": {"ta_assessment": "中文技术分析评估", "macro_assessment": "中文宏观环境评估", "news_assessment": "中文新闻情绪评估"}
- "consensus_analysis": "中文共识分析"
- "strongest_counterargument": "中文最强反面论据"
- "confidence_justification": "中文置信度说明"
- "key_risks": ["中文风险1", "中文风险2", ...]
- "catalysts": ["中文催化剂1", "中文催化剂2", ...]
- "opportunity_levels": {"support": float, "resistance": float, "entry_if_dip": float, "entry_if_rally": float}
  - support: 最近的支撑位价格（近期低点或关键水平）
  - resistance: 最近的阻力位价格（近期高点或关键水平）
  - entry_if_dip: 如果价格跌至此位，是好的做多入场点（仅看涨时）
  - entry_if_rally: 如果价格涨至此位，是好的做空入场点（仅看跌时）
  - 不用的设为0。
- "entry_plans": 数组，给出你认可的全部具体入场方案（可以是1个或多个，方向可以不同）。每个元素是一个对象：
  - "direction": "LONG" 或 "SHORT"
  - "entry": 入场触发价（浮点数）
  - "stop_loss": 该方案对应的止损价（浮点数，方向必须正确：LONG时止损<入场，SHORT时止损>入场）
  - "take_profit": 该方案对应的止盈价（浮点数，方向必须正确：LONG时止盈>入场，SHORT时止盈<入场）
  - "desc": 中文，一句话说明触发情景（如"反弹至阻力4156附近做空"或"跌破支撑3700并回踩确认后做空"）
  - "confirm": 复合确认条件，可以是单个对象、对象数组（数组=AND，全部满足才触发），没有附加条件就给null。只能从以下白名单选type：
    * {"type": "volume_surge", "volume_ratio": 1.5} 量能确认：触发当根1H成交量≥近20根均量的该倍数
    * {"type": "retest", "break_level": 3700.4} 回踩确认：先突破/跌破该价位，再回到该位1%内确认
    * {"type": "bearish_engulfing"} 看跌吞没：当前阴线实体完全包住前一根阳线实体（仅SHORT可用）
    * {"type": "bullish_engulfing"} 看涨吞没：当前阳线实体完全包住前一根阴线实体（仅LONG可用）
    * {"type": "long_upper_shadow", "shadow_mult": 2.0} 长上影滞涨：上影线≥实体的该倍数（仅SHORT可用）
    * {"type": "long_lower_shadow", "shadow_mult": 2.0} 长下影探底：下影线≥实体的该倍数（仅LONG可用）
    * {"type": "bearish_divergence"} 顶背离：价格创新高但成交量未创新高（仅SHORT可用）
    * {"type": "bullish_divergence"} 底背离：价格创新低但量能萎缩（仅LONG可用）
    需要"价格+量能/形态"配合时，把多个条件放进数组（AND），例如 [{"type":"volume_surge","volume_ratio":1.5},{"type":"retest","break_level":55000}]。方向必须与direction一致，不要发明白名单以外的type。
  - 每个点位都必须是你在 reasoning 里论证过的真实价位，不要给0，不要与当前价完全相同。
  - 即使主信号是HOLD，也应通过 entry_plans 给出等待中的挂单方案（向上反弹做空、向下跌破做多/做空等）。

入场点位质量硬性要求（每个 entry_plan 都必须自检，不达标就重新给点位，直到达标再输出）:
  1. 盈亏比 = |入场价-止盈价| / |止损价-入场价|，必须 ≥ 1.5。低于1.5的方案视为负期望，禁止输出，你要主动收紧止损或下移/上移止盈来修正后再给。
  2. 止损与入场价的距离必须落在 1%~10% 之间：小于1%会被正常波动扫损，大于10%是过度宽止损，都不合格，需重新设。
  3. entry_plans 里每个方案只输出【最终确定的一套】entry/stop_loss/take_profit 三个数字。禁止同时给出"修改前价位"和"修改后价位"两套数，也禁止在 desc 里写另一组备用价格——系统只解析这三个字段，多余价格会造成重复识别。修正过程放在 reasoning 里用文字说明即可。
  4. 在 reasoning 中对每个方案明确写出你计算的盈亏比数值和止损距离百分比，证明它满足上述要求。

重要：reasoning字段必须解释每个点位的原因，包括：为什么在此处入场、为什么止损设在该价位（如果价格突破意味着什么）、为什么止盈设在该价位（目标达成的逻辑是什么）。全部用中文。
entry_plans 是系统实际下单唯一采用的点位来源，务必让它与 reasoning 中的数字完全一致，止损止盈方向务必正确。

只输出JSON对象，不要有前言、解释或markdown代码块。"""

_AUDITOR_SYSTEM_PROMPT = """你是一名独立的风险审核员。你只输出JSON，不要任何其他文本。

审核CIO的交易决策。如果决策合理，输出通过。如果有问题，输出不通过并指出具体数据层面的问题。

只输出JSON:
{"verdict": "通过"或"不通过", "feedback": "你的审核意见"}"""


def _extract_json(text: str) -> str:
    """Extract JSON from LLM response that may contain markdown code blocks."""
    import re
    match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', text)
    if match:
        return match.group(1)
    match = re.search(r'\{[\s\S]*\}', text)
    if match:
        return match.group(0)
    return text


def _repair_truncated_json(text: str) -> str | None:
    """Attempt to repair truncated JSON where string values are cut off."""
    import re, json as _json
    # Find the last complete key-value pair before truncation
    # Strategy: find all string values that are unterminated
    # Try progressively: close the current string, add missing fields

    # If it already parses, no repair needed
    try:
        _json.loads(text)
        return text
    except _json.JSONDecodeError:
        pass

    # Find the last key with a string value that may be truncated
    # Pattern: "key": "value... (no closing quote before EOF or next key)
    # Strategy: find last unterminated string, close it, then close object

    # Try: find last `"reasoning": "` and close it
    for field in ["reasoning", "consensus_analysis", "strongest_counterargument",
                   "confidence_justification"]:
        idx = text.find(f'"{field}": "')
        if idx < 0:
            continue
        start = idx + len(f'"{field}": "')
        rest = text[start:]
        prefix = text[:start]
        raw_val = rest.rstrip()
        raw_val = re.sub(r'[,}\s]+$', '', raw_val)
        raw_val = raw_val.replace('"', '\\"')
        repaired = f'{prefix}{raw_val}"}}'
        try:
            _json.loads(repaired)
            return repaired
        except _json.JSONDecodeError:
            for suffix in ['"}', '"}}', '"]}}', '"]}}']:
                try:
                    _json.loads(repaired + suffix)
                    return repaired + suffix
                except _json.JSONDecodeError:
                    continue
    return None


def _build_judge_input(ta_signal, macro_signal, news, ta_details, macro_details, last_report, fed_signal=None,
                       current_price=0, recent_high=0, recent_low=0, asset_name=""):
    """Build the user prompt content for the Judge LLM."""
    from src.utils.weight_adjuster import get_weight_adjuster
    weight_adjuster = get_weight_adjuster()

    ta_info = f"信号={ta_signal.signal}, 信心={ta_signal.confidence}%, 止损={ta_signal.stop_loss}" if ta_signal else "无"
    macro_info = f"信号={macro_signal.signal}, 信心={macro_signal.confidence}%" if macro_signal else "无"
    news_info = f"情绪={news.get('sentiment', '?')}, 重要文章={news.get('important_article_count', 0)}篇" if news else "无"
    last_info = f"上周BTC信号={last_report.get('btc_signal', '?')}, 状态={last_report.get('status', '?')}" if last_report else "首次报告"

    # VIX regime awareness
    vix_note = ""
    if macro_details:
        for d in macro_details:
            if d.get('indicator') == 'VIX 恐慌指数':
                v = d.get('current', 0)
                if isinstance(v, (int, float)):
                    if v > 30:
                        vix_note = "\n【关键环境】VIX>30，极高恐慌。建议所有信心上限70，更重视宏观信号。"
                    elif v > 25:
                        vix_note = "\n【关键环境】VIX>25，高恐慌。技术信号可靠性下降，加权宏观分析。"
                    elif v < 15:
                        vix_note = "\n【关键环境】VIX<15，低恐慌。技术信号更可靠。"
                break

    # TA breakdown
    ta_str = ""
    if ta_details:
        for d in ta_details[:5]:
            ta_str += f"  - {d.get('strategy_name','?')}: {d.get('signal','?')} (信心{d.get('confidence',0)}%) | {d.get('reasoning','')}\n"

    # Macro breakdown
    macro_str = ""
    if macro_details:
        for d in macro_details[:5]:
            macro_str += f"  - {d.get('indicator','?')}: {d.get('regime','?')} | {d.get('reasoning','')}\n"

    # Fed Watch overlay
    fed_str = ""
    if fed_signal and fed_signal.signal in ("HAWKISH", "DOVISH", "NEUTRAL"):
        fed_str = f"\n【美联储观察】信号={fed_signal.signal}, 信心={fed_signal.confidence}%, 详情: {fed_signal.reasoning[:100]}"

    # Build 3-asset fusion info
    ta_split, mac_split = weight_adjuster.get_ta_macro_split()
    fed_weight = weight_adjuster.weights.get("fed_weight", 0.2)
    remaining = 1.0 - fed_weight
    ta_weight_info = round(ta_split * remaining, 3)
    mac_weight_info = round(mac_split * remaining, 3)

    fusion_formula = (
        f"\n【融合公式】fused = TA×{ta_weight_info} + Macro×{mac_weight_info} + Fed×{round(fed_weight, 3)}"
    )
    fusion_formula += "\n注: Fed信号 HAWKISH=-1(偏空/收紧), DOVISH=+1(偏多/宽松)"

    price_info = ""
    if current_price > 0:
        price_info = f"\n【价格信息】当前价格={current_price}, 近期高点={recent_high}, 近期低点={recent_low}"
        if asset_name:
            price_info = f"\n【资产】{asset_name}" + price_info

    user_content = f"""【技术分析】{ta_info}
{ta_str}

【宏观环境】{macro_info}
{macro_str}
{fed_str}

【新闻情绪】{news_info}
【上周回顾】{last_info}{price_info}
{fusion_formula}"""

    prompt = f"""输出一个JSON对象，包含以下字段：signal (LONG/SHORT/HOLD), confidence (0-100整数), stop_loss (浮点数), take_profit (浮点数), reasoning (中文字符串), signal_validity_assessment (对象), consensus_analysis (中文字符串), strongest_counterargument (中文字符串), confidence_justification (中文字符串), key_risks (中文数组), catalysts (中文数组), opportunity_levels (对象，含support, resistance, entry_if_dip, entry_if_rally浮点数)。
请根据提供的价格信息给出具体的、明确的价位，不要使用泛泛的百分比。reasoning必须用中文解释每个点位的原因。只输出JSON，不要其他文本。{vix_note}"""
    return prompt, user_content


def _build_audit_input(ta_signal, macro_signal, news, macro_details, ta_details, fed_signal=None) -> str:
    """Build the auditor input: same data + the judge's decision to review."""
    ta_info = f"信号={ta_signal.signal}, 信心={ta_signal.confidence}%" if ta_signal else "无"
    macro_info = f"信号={macro_signal.signal}, 信心={macro_signal.confidence}%" if macro_signal else "无"
    news_info = f"情绪={news.get('sentiment', '?')}, 重要文章={news.get('important_article_count', 0)}篇" if news else "无"

    macro_str = ""
    if macro_details:
        for d in macro_details[:5]:
            macro_str += f"  - {d.get('indicator','?')}: {d.get('regime','?')} | {d.get('reasoning','')}\n"

    ta_str = ""
    if ta_details:
        for d in ta_details[:3]:
            ta_str += f"  - {d.get('strategy_name','?')}: {d.get('signal','?')} (信心{d.get('confidence',0)}%)\n"

    fed_str = ""
    if fed_signal and str(fed_signal.signal) in ("HAWKISH", "DOVISH", "NEUTRAL"):
        fed_str = f"\n【美联储观察】信号={fed_signal.signal}, 信心={fed_signal.confidence}%"

    return f"""**原始数据：**
【技术分析】{ta_info}
{ta_str}

【宏观环境】{macro_info}
{macro_str}
{fed_str}

【新闻情绪】{news_info}"""


def _sanitize_entry_plans(raw) -> list[dict]:
    """Tolerantly normalise LLM entry_plans into well-formed dicts.

    Drops non-dicts / missing prices / unknown directions. Directional
    correctness of SL/TP is enforced later by rule_validator.build_rule,
    which also ATR-repairs anything the model gets backwards.

    Confirm blocks are validated against the pattern white-list: unknown
    types, polarity/direction mismatches, or missing parameters cause that
    block (or the whole confirm) to be dropped to null rather than guessed.
    """
    from src.monitor import patterns

    def _clean_confirm(c, direction: str):
        if not isinstance(c, dict):
            return None
        ctype = c.get("type")
        if ctype not in patterns.DISPATCH:
            return None
        # Polarity check mirroring the runtime guard.
        if ctype in patterns.BEARISH_TYPES and direction != "SHORT":
            return None
        if ctype in patterns.BULLISH_TYPES and direction != "LONG":
            return None
        if ctype == "volume_surge":
            try:
                ratio = float(c.get("volume_ratio", 1.5) or 1.5)
            except (TypeError, ValueError):
                return None
            if ratio <= 0:
                return None
            return {"type": "volume_surge", "volume_ratio": ratio}
        if ctype == "retest":
            try:
                lvl = float(c.get("break_level", 0) or 0)
            except (TypeError, ValueError):
                return None
            if lvl <= 0:
                return None
            return {"type": "retest", "break_level": lvl}
        if ctype in ("long_upper_shadow", "long_lower_shadow"):
            try:
                mult = float(c.get("shadow_mult", 2.0) or 2.0)
            except (TypeError, ValueError):
                mult = 2.0
            return {"type": ctype, "shadow_mult": mult if mult > 0 else 2.0}
        return {"type": ctype}

    if not isinstance(raw, list):
        return []
    cleaned = []
    for p in raw:
        if not isinstance(p, dict):
            continue
        direction = str(p.get("direction", "")).upper()
        if direction not in ("LONG", "SHORT"):
            continue
        try:
            entry = float(p.get("entry", 0) or 0)
            sl = float(p.get("stop_loss", 0) or 0)
            tp = float(p.get("take_profit", 0) or 0)
        except (TypeError, ValueError):
            continue
        if entry <= 0:
            continue

        # Quality gate (code-level backstop behind the prompt rule): drop any
        # plan whose R:R is below minimum or whose stop distance is out of band.
        # build_rule would ATR-repair it anyway, but dropping here keeps the
        # LLM's bad numbers from ever being treated as authoritative levels.
        from src.utils.rule_validator import passes_quality_gate
        if not passes_quality_gate(direction, entry, sl, tp):
            logger.warning(
                "entry_plan failed quality gate, dropped: %s entry=%s SL=%s TP=%s",
                direction, entry, sl, tp)
            continue

        # Normalise confirm: dict or list (AND), drop invalid blocks.
        raw_confirm = p.get("confirm")
        confirm = None
        if isinstance(raw_confirm, list):
            blocks = [_clean_confirm(c, direction) for c in raw_confirm if isinstance(c, dict)]
            blocks = [b for b in blocks if b]
            confirm = blocks if blocks else None
        elif isinstance(raw_confirm, dict):
            confirm = _clean_confirm(raw_confirm, direction)

        cleaned.append({
            "direction": direction,
            "entry": entry,
            "stop_loss": sl,
            "take_profit": tp,
            "desc": str(p.get("desc", "") or ""),
            "confirm": confirm,
        })
    return cleaned


def _llm_fusion_judge(ta_signal, macro_signal, news, ta_details, macro_details, last_report, fed_signal=None,
                      current_price=0, recent_high=0, recent_low=0, asset_name="") -> dict | None:
    """
    Judge + Auditor double-LLM system for fusion decision.

    Flow:
    1. Judge LLM makes decision with structured reasoning
    2. Auditor LLM reviews the decision independently
    3. If auditor fails, judge re-thinks with feedback
    4. Final confidence is conservative (min of original and re-thought)

    Returns None if LLM unavailable -> fallback to math fusion.
    """
    from src.utils.config import get_settings
    settings = get_settings()
    if not settings.openai_api_key or not settings.openai_base_url:
        return None

    try:
        from openai import OpenAI
        import json
        import time
        from openai import RateLimitError, APITimeoutError, APIConnectionError
        client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url, timeout=60)

        def _with_retry(fn, max_retries=4):
            """Retry LLM calls with exponential backoff for 429/timeout/connection errors."""
            for attempt in range(max_retries):
                try:
                    return fn()
                except RateLimitError as e:
                    wait = min(2 ** attempt * 5, 60)  # 5s, 10s, 20s, 40s
                    print(f"  Rate limited (429), retrying in {wait}s (attempt {attempt+1}/{max_retries})...")
                    time.sleep(wait)
                except (APITimeoutError, APIConnectionError) as e:
                    wait = min(2 ** attempt * 3, 30)  # 3s, 6s, 12s, 24s
                    print(f"  Timeout/connection error, retrying in {wait}s (attempt {attempt+1}/{max_retries})...")
                    time.sleep(wait)
                except Exception as e:
                    err_str = str(e).lower()
                    if "429" in err_str or "rate" in err_str or "limit" in err_str:
                        wait = min(2 ** attempt * 5, 60)
                        print(f"  Rate limited, retrying in {wait}s (attempt {attempt+1}/{max_retries})...")
                        time.sleep(wait)
                    elif "timeout" in err_str or "timed out" in err_str or "connection" in err_str:
                        wait = min(2 ** attempt * 3, 30)
                        print(f"  Timeout/connection, retrying in {wait}s (attempt {attempt+1}/{max_retries})...")
                        time.sleep(wait)
                    elif "empty content" in err_str:
                        # Reasoning model intermittently returns an empty choice;
                        # a retry with a fresh sample usually succeeds.
                        wait = min(2 ** attempt * 2, 20)
                        print(f"  Empty LLM content, retrying in {wait}s (attempt {attempt+1}/{max_retries})...")
                        time.sleep(wait)
                    else:
                        raise
            raise Exception("Exceeded max retries for LLM call")

        # ---- Step 1: Judge decision ----
        _, judge_user = _build_judge_input(ta_signal, macro_signal, news, ta_details, macro_details,
                                           last_report, fed_signal, current_price, recent_high, recent_low, asset_name)

        def _judge_call():
            r = client.chat.completions.create(
                model=settings.openai_model,
                messages=[{"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
                          {"role": "user", "content": judge_user}],
                temperature=0.1,
                max_tokens=6000,
                extra_body={"reasoning": {"enabled": False}},
            )
            content = r.choices[0].message.content
            # Reasoning models intermittently return 200 with empty content;
            # treat as retryable rather than abandoning the LLM entirely.
            if not content or not content.strip():
                raise RuntimeError("empty content from LLM")
            return r

        resp = _with_retry(_judge_call)
        raw = resp.choices[0].message.content
        extracted = _extract_json(raw)
        try:
            judge_result = json.loads(extracted)
        except json.JSONDecodeError:
            # Try to repair truncated JSON
            repaired = _repair_truncated_json(extracted)
            if repaired:
                try:
                    judge_result = json.loads(repaired)
                    print(f"  JSON repaired successfully after truncation")
                except json.JSONDecodeError:
                    judge_result = None
            else:
                judge_result = None
            # Final fallback: json_repair handles truncated nested arrays
            # (entry_plans) and embedded illegal commas that strict parsers reject.
            if judge_result is None:
                try:
                    from json_repair import repair_json
                    judge_result = json.loads(repair_json(extracted))
                    print("  JSON recovered via json_repair")
                except Exception as repair_err:
                    print(f"  Judge LLM returned invalid JSON: {raw[:300]}")
                    raise repair_err

        # ---- Step 2: Auditor review ----
        audit_input = _build_audit_input(ta_signal, macro_signal, news, macro_details, ta_details, fed_signal)
        audit_prompt = f"""以下是另一位交易员做出的交易决策，请审核：

**被审核的决策：**
- signal: {judge_result.get('signal', 'HOLD')}
- confidence: {judge_result.get('confidence', 0)}
- reasoning: {judge_result.get('reasoning', '')}

{audit_input}

请输出JSON审核结果。"""

        audit_resp = _with_retry(lambda: client.chat.completions.create(
            model=settings.openai_model,
            messages=[{"role": "system", "content": _AUDITOR_SYSTEM_PROMPT},
                      {"role": "user", "content": audit_prompt}],
            temperature=0.1,
            max_tokens=500,
            extra_body={"reasoning": {"enabled": False}},
        ))
        audit_raw = audit_resp.choices[0].message.content
        if not audit_raw:
            # Auditor returned empty, skip audit and use Judge result directly
            audit_result = {"verdict": "通过", "feedback": "Auditor returned empty content"}
        else:
            try:
                audit_result = json.loads(_extract_json(audit_raw))
            except json.JSONDecodeError:
                audit_result = {"verdict": "通过", "feedback": "Auditor returned invalid JSON, auto-pass"}

        # ---- Step 3: Re-think if auditor fails ----
        final_sig = judge_result.get("signal", "HOLD")
        final_confidence = judge_result.get("confidence", 30)
        final_reasoning = judge_result.get("reasoning", "")
        final_stop_loss = judge_result.get("stop_loss", 0) or 0
        audit_note = None
        verdict = audit_result.get("verdict", "通过")
        is_fail = verdict in ("FAIL", "不通过")
        if is_fail:
            audit_note = audit_result.get("feedback", "") or audit_result.get("反馈", "")

            # Round 2: Judge considers auditor's feedback, but makes independent judgment
            # Auditor only has "challenge right", not "veto right"
            rethink_prompt = f"""另一位风控审核员对你的分析提出了不同意见：

审核意见: {audit_note}
你之前的决定: signal={judge_result.get('signal')}, confidence={judge_result.get('confidence')}, reasoning={judge_result.get('reasoning', '')[:200]}

请综合考虑这反对意见，重新做出你的独立判断。

注意：
- 这不是命令你按审核意见改。如果你仍然认为原始判断正确，可以维持。
- 但请认真对待审核员提出的具体质疑，特别是你之前可能没有充分考虑的角度。
- 如果审核意见确实指出了一个你忽视的风险，调整你的 signal 或 confidence。
- 如果你认为审核员的担忧不成立，请解释原因。

输出JSON: {{"signal": "LONG/SHORT/HOLD", "confidence": 0-100, "reasoning": "你的重新判断及思考过程"}}"""
            try:
                rethink_resp = _with_retry(lambda: client.chat.completions.create(
                    model=settings.openai_model,
                    messages=[{"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
                              {"role": "user", "content": rethink_prompt}],
                    temperature=0.1,
                    max_tokens=800,
                    extra_body={"reasoning": {"enabled": False}},
                ))
                rethink_result = json.loads(_extract_json(rethink_resp.choices[0].message.content))

                        # Round 2 Judge's decision is final
                final_sig = rethink_result.get("signal", judge_result.get("signal"))
                final_confidence = rethink_result.get("confidence", judge_result.get("confidence"))
                final_reasoning = rethink_result.get("reasoning", judge_result.get("reasoning"))
                final_stop_loss = rethink_result.get("stop_loss", final_stop_loss) or final_stop_loss

                audit_note = f"【二轮重审参考】审核意见: {audit_note} |  Judge重审后: signal={judge_result.get('signal')}->{final_sig}, confidence={judge_result.get('confidence')}->{final_confidence}%"
            except Exception:
                # If Round 2 fails, fall back to Round 1
                pass

        final_confidence = min(max(final_confidence, 5), 90)

        # Extract opportunity levels from LLM
        opp_levels = judge_result.get("opportunity_levels", {})
        final_take_profit = judge_result.get("take_profit", 0) or 0
        # Structured, LLM-authored entry plans (v2.1 multi-plan contract).
        entry_plans = _sanitize_entry_plans(judge_result.get("entry_plans", []))

        return {
            "signal": final_sig,
            "confidence": final_confidence,
            "fused_score": 0.5 if final_sig == "LONG" else (-0.5 if final_sig == "SHORT" else 0),
            "ta_score": round(ta_signal.confidence / 100 if ta_signal else 0, 3),
            "macro_score": round(macro_signal.confidence / 100 if macro_signal else 0, 3),
            "ta_weight": 0.0,
            "macro_weight": 0.0,
            "ta_stop_loss": final_stop_loss,
            "take_profit": final_take_profit,
            "opportunity_levels": opp_levels,
            "entry_plans": entry_plans,
            "llm_reasoning": final_reasoning,
            "key_risks": judge_result.get("key_risks", []),
            "catalysts": judge_result.get("catalysts", []),
            "signal_validity_assessment": judge_result.get("signal_validity_assessment", {}),
            "consensus_analysis": judge_result.get("consensus_analysis", ""),
            "strongest_counterargument": judge_result.get("strongest_counterargument", ""),
            "confidence_justification": judge_result.get("confidence_justification", ""),
            "audit_verdict": verdict or audit_result.get("verdict", "通过"),
            "audit_feedback": audit_note or audit_result.get("反馈", audit_result.get("feedback", "")),
            "is_llm": True,
        }
    except Exception as e:
        print(f"  LLM fusion unavailable: {e}")
        return {"_error": str(e)}


def fusion_agent_multi(state: AgentState) -> dict:
    """v2.0 LangGraph node: Multi-asset fusion + ranking.

    For each of 11 assets:
      1. Run math fusion (TA + Macro + News)
      2. For top candidates only, run LLM Judge (save tokens)
      3. Rank all assets by fused_score
      4. Select top 1-3 for trading
    """
    from src.utils.config import ASSETS
    from src.utils.weight_adjuster import get_weight_adjuster

    asset_results = state.get("asset_results", {})
    macro = state.get("macro_signal")
    news = state.get("news_analysis", {})
    macro_bias = state.get("macro_bias", "NEUTRAL")
    macro_impact = state.get("macro_data", {}).get("macro_impact", 0)
    fed_signal = state.get("fed_attitude")
    last_report = state.get("last_report")
    weight_adjuster = get_weight_adjuster()

    signal_map = {"LONG": 1, "HOLD": 0, "SHORT": -1}

    # Get fusion weights
    ta_split, mac_split = weight_adjuster.get_ta_macro_split()
    fed_weight = weight_adjuster.weights.get("fed_weight", 0.1)  # v2.0: lower Fed weight
    remaining = 1.0 - fed_weight
    ta_weight = ta_split * remaining
    macro_weight = mac_split * remaining

    all_fusions = {}

    for asset in ASSETS:
        ar = asset_results.get(asset)
        if not ar or not ar.get("ta"):
            all_fusions[asset] = {
                "signal": "HOLD", "confidence": 0, "fused_score": 0,
                "reasoning": "无数据或TA分析失败",
            }
            continue

        ta_sig = ar["ta"]
        ta_details = ar.get("ta_details", [])

        # TA score
        ta_score = signal_map.get(ta_sig.signal, 0) * ta_sig.confidence / 100

        # Macro score (same for all assets, but impact varies)
        mac_score = signal_map.get(macro.signal if macro else "HOLD", 0) * (macro.confidence if macro else 0) / 100

        # Fed score
        fed_score = 0
        if fed_signal and fed_signal.signal in ("HAWKISH", "DOVISH"):
            fed_dir = {"HAWKISH": -1, "DOVISH": 1}
            fed_score = fed_dir.get(fed_signal.signal, 0) * fed_signal.confidence / 100

        # News sentiment for this asset
        news_score = 0
        if news and news.get("avg_polarity") is not None:
            news_score = news.get("avg_polarity", 0)

        # Fused score
        fused = ta_score * ta_weight + mac_score * macro_weight + fed_score * fed_weight
        # Add news as small bias
        fused += news_score * 0.1

        # Signal classification
        if fused > 0.08:
            signal = "LONG"
        elif fused < -0.08:
            signal = "SHORT"
        else:
            signal = "HOLD"

        confidence = min(int(abs(fused) * 100), 85)

        # Consensus bonus
        if ta_sig and macro and ta_sig.signal == macro.signal and ta_sig.signal != "HOLD":
            confidence = min(confidence + 10, 90)
            fused *= 1.1

        all_fusions[asset] = {
            "signal": signal,
            "confidence": confidence,
            "fused_score": round(fused, 3),
            "ta_score": round(ta_score, 3),
            "macro_score": round(mac_score, 3),
            "fed_score": round(fed_score, 3),
            "news_score": round(news_score, 3),
            "ta_weight": round(ta_weight, 3),
            "macro_weight": round(macro_weight, 3),
            "fed_weight": round(fed_weight, 3),
            "ta_stop_loss": getattr(ta_sig, 'stop_loss', 0) or 0,
            "reasoning": f"TA={ta_sig.signal}({ta_sig.confidence}%), Macro={macro_bias}, fused={fused:.3f}",
        }

    # Rank by absolute fused_score (strongest signals first)
    ranked = sorted(all_fusions.items(), key=lambda x: abs(x[1]["fused_score"]), reverse=True)

    # Select top candidates with non-HOLD signal and sufficient confidence
    # v2.0: Select up to 3 new assets per round (risk_agent handles expansion to max 6)
    selected = []
    for asset, fusion in ranked:
        if fusion["signal"] != "HOLD" and fusion["confidence"] >= 20:
            selected.append(asset)
        if len(selected) >= 6:
            break

    # LLM Judge for top 6 assets (including HOLD) to get specific opportunity levels
    macro_details_list = state.get("macro_data", {}).get("macro_details", [])
    market_data = state.get("market_data", {})

    # Pick top 6 by |fused_score| (even if HOLD — they may have useful opportunity levels)
    llm_candidates = [a for a, f in ranked if asset_results.get(a, {}).get("ta")][:6]

    # v2.1 (user decision): any asset actually selected for a direct/real entry
    # MUST pass the LLM Judge — a math-only signal must never open a live
    # position unreviewed. Add selected assets missing from the top-6 pool.
    for asset in selected:
        if asset not in llm_candidates and asset_results.get(asset, {}).get("ta"):
            llm_candidates.append(asset)

    for asset in llm_candidates:
        ar = asset_results.get(asset)
        if not ar or not ar.get("ta"):
            continue
        ta_details = ar.get("ta_details", [])

        # Get price data for LLM
        md = market_data.get(asset, {})
        daily = md.get("daily") if isinstance(md, dict) else None
        current_price = float(daily["close"].iloc[-1]) if daily is not None and len(daily) > 0 else 0
        recent_high = float(daily["high"].tail(20).max()) if daily is not None and len(daily) >= 20 else current_price
        recent_low = float(daily["low"].tail(20).min()) if daily is not None and len(daily) >= 20 else current_price
        asset_name = ASSET_NAMES.get(asset, asset)

        llm_result = _llm_fusion_judge(
            ar["ta"], macro, news, ta_details, macro_details_list, last_report, fed_signal,
            current_price=current_price, recent_high=recent_high, recent_low=recent_low, asset_name=asset_name,
        )
        if llm_result and llm_result.get("is_llm"):
            all_fusions[asset].update({
                "is_llm": True,
                "llm_reasoning": llm_result.get("llm_reasoning", ""),
                "key_risks": llm_result.get("key_risks", []),
                "catalysts": llm_result.get("catalysts", []),
                "audit_verdict": llm_result.get("audit_verdict", "N/A"),
                "audit_feedback": llm_result.get("audit_feedback", ""),
                "signal_validity_assessment": llm_result.get("signal_validity_assessment", {}),
                "consensus_analysis": llm_result.get("consensus_analysis", ""),
                "strongest_counterargument": llm_result.get("strongest_counterargument", ""),
                "confidence_justification": llm_result.get("confidence_justification", ""),
                "opportunity_levels": llm_result.get("opportunity_levels", {}),
                "entry_plans": llm_result.get("entry_plans", []),
                "take_profit": llm_result.get("take_profit", 0),
            })
            # Override with LLM decision if available
            if llm_result.get("signal"):
                all_fusions[asset]["signal"] = llm_result["signal"]
                all_fusions[asset]["confidence"] = llm_result["confidence"]

    # v1.x compat
    btc_fusion = all_fusions.get("BTCUSDT", {})
    xau_fusion = all_fusions.get("XAUUSDT", {})

    return {
        "asset_fusion": all_fusions,
        "selected_assets": selected,
        "fusion_btc": btc_fusion,
        "fusion_xau": xau_fusion,
        "fusion_btc_details": btc_fusion,
        "fusion_xau_details": xau_fusion,
    }


def fusion_agent(state: AgentState) -> dict:
    """LangGraph node: Fusion analysis with LLM Judge+Auditor and math fallback."""
    ta_btc = state.get("ta_btc")
    ta_xau = state.get("ta_xauusd")
    macro = state.get("macro_signal")
    news = state.get("news_analysis")
    last_report = state.get("last_report")
    ta_btc_details = state.get("ta_btc_details")
    ta_xau_details = state.get("ta_xauusd_details")
    macro_details_list = state.get("macro_data", {}).get("macro_details", [])
    fed_signal = state.get("fed_attitude")
    fed_details = state.get("fed_details")

    # Try LLM fusion first (with Auditor)
    btc_llm = _llm_fusion_judge(ta_btc, macro, news, ta_btc_details, macro_details_list, last_report, fed_signal)
    xau_llm = _llm_fusion_judge(ta_xau, macro, news, ta_xau_details, macro_details_list, last_report, fed_signal)

    # Track LLM status
    llm_warning = None
    btc_llm_error = btc_llm and btc_llm.get("_error")
    xau_llm_error = xau_llm and xau_llm.get("_error")
    if btc_llm_error or xau_llm_error:
        errs = []
        if btc_llm_error:
            errs.append(f"BTC: {btc_llm_error}")
        if xau_llm_error:
            errs.append(f"XAU: {xau_llm_error}")
        llm_warning = f"LLM不可用，使用公式融合（{'; '.join(errs)}）"

    # BTC fusion
    if btc_llm and btc_llm.get("is_llm"):
        btc_debate = _build_debate_points(ta_btc, macro, news, last_report, fed_signal)
        btc_fused = {**btc_llm, **btc_debate}
    else:
        btc_debate = _build_debate_points(ta_btc, macro, news, last_report, fed_signal)
        btc_math = _math_fusion(ta_btc, macro, news)
        btc_fused = {**btc_math, **btc_debate}

    btc_critic = _self_critic(btc_fused, ta_btc, macro, news)

    # XAU fusion
    if xau_llm and xau_llm.get("is_llm"):
        xau_debate = _build_debate_points(ta_xau, macro, news, last_report, fed_signal)
        xau_fused = {**xau_llm, **xau_debate}
    else:
        xau_debate = _build_debate_points(ta_xau, macro, news, last_report, fed_signal)
        xau_math = _math_fusion(ta_xau, macro, news)
        xau_fused = {**xau_math, **xau_debate}

    xau_critic = _self_critic(xau_fused, ta_xau, macro, news)

    return {
        "fusion_btc": {**btc_fused, **btc_critic, "ta_stop_loss": getattr(ta_btc, 'stop_loss', 0) or 0},
        "fusion_xau": {**xau_fused, **xau_critic, "ta_stop_loss": getattr(ta_xau, 'stop_loss', 0) or 0},
        "fusion_btc_details": {
            "bull_args": btc_debate.get("bull_args", []),
            "bear_args": btc_debate.get("bear_args", []),
            "fused_score": btc_fused.get("fused_score", 0),
            "ta_score": btc_fused.get("ta_score", 0),
            "macro_score": btc_fused.get("macro_score", 0),
            "critic_reasons": btc_critic["critic_reasons"],
            "original_confidence": btc_fused["confidence"],
            "adjusted_confidence": btc_critic["adjusted_confidence"],
            "key_risks": btc_fused.get("key_risks", []),
            "catalysts": btc_fused.get("catalysts", []),
            "is_llm": btc_fused.get("is_llm", False),
            "llm_reasoning": btc_fused.get("llm_reasoning", ""),
            "signal_validity_assessment": btc_fused.get("signal_validity_assessment", {}),
            "consensus_analysis": btc_fused.get("consensus_analysis", ""),
            "strongest_counterargument": btc_fused.get("strongest_counterargument", ""),
            "confidence_justification": btc_fused.get("confidence_justification", ""),
            "audit_verdict": btc_fused.get("audit_verdict", "N/A"),
            "audit_feedback": btc_fused.get("audit_feedback", ""),
        },
        "fusion_xau_details": {
            "bull_args": xau_debate.get("bull_args", []),
            "bear_args": xau_debate.get("bear_args", []),
            "fused_score": xau_fused.get("fused_score", 0),
            "ta_score": xau_fused.get("ta_score", 0),
            "macro_score": xau_fused.get("macro_score", 0),
            "critic_reasons": xau_critic["critic_reasons"],
            "original_confidence": xau_fused["confidence"],
            "adjusted_confidence": xau_critic["adjusted_confidence"],
            "key_risks": xau_fused.get("key_risks", []),
            "catalysts": xau_fused.get("catalysts", []),
            "is_llm": xau_fused.get("is_llm", False),
            "llm_reasoning": xau_fused.get("llm_reasoning", ""),
            "signal_validity_assessment": xau_fused.get("signal_validity_assessment", {}),
            "consensus_analysis": xau_fused.get("consensus_analysis", ""),
            "strongest_counterargument": xau_fused.get("strongest_counterargument", ""),
            "confidence_justification": xau_fused.get("confidence_justification", ""),
            "audit_verdict": xau_fused.get("audit_verdict", "N/A"),
            "audit_feedback": xau_fused.get("audit_feedback", ""),
        },
        "llm_warning": llm_warning,
    }


# ---------------------------------------------------------------------------
# Grid LLM Review System
# ---------------------------------------------------------------------------

_GRID_JUDGE_SYSTEM_PROMPT = """You are a Grid Strategy Analyst. Your ONLY output must be a valid JSON object. Do not output any text outside the JSON.

Analyze the proposed grid trading strategy for {symbol}. Consider:
1. Grid range appropriateness relative to current volatility (ATR)
2. Number of layers and spacing between orders
3. Capital allocation per layer
4. Leverage risk given current market conditions
5. Overall suitability for neutral grid strategy

Then output a JSON object with these exact fields:
- "verdict": one of "APPROVE", "MODIFY", "REJECT"
- "confidence": integer 0-100 (how confident you are in this verdict)
- "reasoning": string explaining your decision logic
- "key_concerns": array of strings (if any)
- "suggested_modifications": array of strings (if verdict is MODIFY)
- "risk_level": "LOW", "MEDIUM", "HIGH" (overall risk assessment)

IMPORTANT: Output ONLY the JSON object. No preamble, no explanation, no markdown code fences."""

_GRID_AUDITOR_SYSTEM_PROMPT = """你是一名独立的风险审核员。你只输出JSON，不要任何其他文本。

审核网格策略分析师的决定。如果决策合理，输出通过。如果有问题，输出不通过并指出具体数据层面的问题。

只输出JSON:
{"verdict": "通过"或"不通过", "feedback": "你的审核意见", "risk_assessment": "LOW/MEDIUM/HIGH"}"""


def _llm_grid_review(grid_config: dict, symbol: str, atr_pct: float, volatility_regime: str, fusion_signal: str) -> dict:
    """
    Double-LLM review system for grid strategy approval.
    Returns grid review result dict.
    """
    from src.utils.config import get_settings
    settings = get_settings()
    if not settings.openai_api_key or not settings.openai_base_url:
        return {
            "llm_available": False,
            "verdict": "NO_LLM",
            "reasoning": "LLM unavailable, grid not reviewed",
            "risk_level": "MEDIUM"
        }

    try:
        from openai import OpenAI
        import json
        import time
        from openai import RateLimitError
        client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url)

        def _with_retry(fn, max_retries=4):
            """Retry LLM calls with exponential backoff for 429 errors."""
            for attempt in range(max_retries):
                try:
                    return fn()
                except RateLimitError as e:
                    wait = min(2 ** attempt * 5, 60)  # 5s, 10s, 20s, 40s
                    print(f"  Grid LLM rate limited (429), retrying in {wait}s (attempt {attempt+1}/{max_retries})...")
                    time.sleep(wait)
                except Exception as e:
                    err_str = str(e).lower()
                    if "429" in err_str or "rate" in err_str or "limit" in err_str:
                        wait = min(2 ** attempt * 5, 60)
                        print(f"  Grid LLM rate limited, retrying in {wait}s (attempt {attempt+1}/{max_retries})...")
                        time.sleep(wait)
                    else:
                        raise
            raise Exception("Exceeded max retries for LLM call")

        # ---- Step 1: Judge decision ----
        judge_prompt = f"""Analyze this grid trading strategy for {symbol}:

Current market conditions:
- Volatility regime: {volatility_regime}
- ATR percentage: {atr_pct:.2%}
- Fusion signal: {fusion_signal}
- Current price: {grid_config.get('center_price', 0):.2f}

Grid configuration:
- Range: [{grid_config.get('range_low', 0):.2f}, {grid_config.get('range_high', 0):.2f}]
- Range width: {grid_config.get('range_width_pct', 0):.2f}% of price
- Layers: {grid_config.get('layers', 0)}
- Layer spacing: {grid_config.get('layer_spacing', 0):.2f}
- Capital per layer: {grid_config.get('per_layer_usd', 0):.2f} USD
- Total capital: {grid_config.get('total_usd', 0):.2f} USD
- Leverage: {grid_config.get('leverage', 3)}x
- Strategy type: Neutral grid (bidirectional)

Please evaluate whether this grid is appropriate given current market conditions."""

        resp = _with_retry(lambda: client.chat.completions.create(
            model=settings.openai_model,
            messages=[{"role": "system", "content": _GRID_JUDGE_SYSTEM_PROMPT.format(symbol=symbol)},
                      {"role": "user", "content": judge_prompt}],
            temperature=0.1,
            max_tokens=1000,
        ))
        raw = resp.choices[0].message.content
        extracted = _extract_json(raw)
        try:
            judge_result = json.loads(extracted)
        except json.JSONDecodeError:
            print(f"  Grid Judge LLM returned invalid JSON: {raw[:300]}")
            return {
                "llm_available": True,
                "verdict": "ERROR",
                "reasoning": "Judge LLM returned invalid JSON",
                "risk_level": "HIGH"
            }

        # ---- Step 2: Auditor review ----
        audit_prompt = f"""请审核以下网格策略决定：

网格分析师的决定：
- 裁决: {judge_result.get('verdict', 'UNKNOWN')}
- 信心: {judge_result.get('confidence', 0)}
- 理由: {judge_result.get('reasoning', '')}
- 风险等级: {judge_result.get('risk_level', 'UNKNOWN')}

原始网格配置：
- 品种: {symbol}
- 价格区间: [{grid_config.get('range_low', 0):.2f}, {grid_config.get('range_high', 0):.2f}]
- 区间宽度: {grid_config.get('range_width_pct', 0):.2f}%
- 层数: {grid_config.get('layers', 0)}
- 每层资金: {grid_config.get('per_layer_usd', 0):.2f} USD
- 总资金: {grid_config.get('total_usd', 0):.2f} USD
- 杠杆: {grid_config.get('leverage', 3)}x

市场环境：
- 波动环境: {volatility_regime}
- ATR百分比: {atr_pct:.2%}
- 方向信号: {fusion_signal}

请审核此决定是否合理。"""

        audit_resp = _with_retry(lambda: client.chat.completions.create(
            model=settings.openai_model,
            messages=[{"role": "system", "content": _GRID_AUDITOR_SYSTEM_PROMPT},
                      {"role": "user", "content": audit_prompt}],
            temperature=0.1,
            max_tokens=500,
        ))
        audit_result = json.loads(_extract_json(audit_resp.choices[0].message.content))

        # ---- Step 3: Final verdict ----
        auditor_verdict = audit_result.get("verdict", "通过")
        is_audit_pass = auditor_verdict == "通过"

        final_verdict = judge_result.get("verdict", "REJECT")
        if not is_audit_pass:
            final_verdict = "REJECT"

        return {
            "llm_available": True,
            "verdict": final_verdict,
            "judge_verdict": judge_result.get("verdict", "REJECT"),
            "auditor_verdict": auditor_verdict,
            "confidence": judge_result.get("confidence", 0),
            "reasoning": judge_result.get("reasoning", ""),
            "key_concerns": judge_result.get("key_concerns", []),
            "suggested_modifications": judge_result.get("suggested_modifications", []),
            "risk_level": judge_result.get("risk_level", "MEDIUM"),
            "auditor_feedback": audit_result.get("feedback", ""),
            "auditor_risk_assessment": audit_result.get("risk_assessment", "MEDIUM"),
        }
    except Exception as e:
        print(f"  Grid LLM review unavailable: {e}")
        return {
            "llm_available": False,
            "verdict": "NO_LLM",
            "reasoning": f"LLM review failed: {str(e)}",
            "risk_level": "MEDIUM"
        }
