"""Neutral Grid Agent — activates when direction is unclear + high volatility.

Rules:
- Only neutral grid (方向明确时直接做多/做空，不开方向网格)
- Trigger: fusion signal == HOLD AND volatility_regime == high_vol
- Range: center_price ± ATR×{low_vol:1.5, normal:2, high_vol:3} (动态)
- Layers: dynamic based on ATR percentage (3-8 layers)
- Capital per layer: trading_capital × (20% + confidence×80%) ÷ layers
- Leverage: dynamic (1x-3x based on volatility + confidence)
- Close: next week direction signal (confidence >= 35%) OR price breaks grid range
    OR LLM re-review fails (每周重新审核)
- Grid must pass double-LLM review every week (Judge + Auditor)
- Auditor不通过时触发1次重新生成（参考Auditor顾虑调整参数），以重新生成结果为准
"""

from src.utils.config import get_settings
from src.agents.fusion_agent import _llm_grid_review


def evaluate_leverage(atr_pct: float, regime: str, confidence: float) -> int:
    """Dynamic leverage based on volatility regime and confidence."""
    if atr_pct > 0.05:
        return 1
    elif regime == "high_vol":
        return 2 if confidence >= 50 else 1
    elif regime == "low_vol":
        return 3 if confidence >= 30 else 2
    else:
        return 2


def _build_review_result(verdict_dict: dict, result_base: dict) -> dict:
    """Common post-processing: check LLM verdict, set enabled/action/reason."""
    result = {**result_base, "llm_review": verdict_dict}

    verdict = verdict_dict.get("verdict", "REJECT")
    is_approved = (
        verdict == "APPROVE"
        and verdict_dict.get("auditor_verdict") == "通过"
    )
    if not is_approved:
        result["enabled"] = False
        if verdict == "NO_LLM":
            result["action"] = "disabled"
            result["reason"] = "LLM不可用，网格未审核，不开仓"
        elif verdict == "REJECT":
            result["action"] = "disabled"
            result["reason"] = f"网格被LLM审核拒绝: {verdict_dict.get('reasoning', '风险过高')}"
        elif verdict == "MODIFY":
            result["action"] = "disabled"
            result["reason"] = f"网格需要修改: {verdict_dict.get('reasoning', '')}"
        if verdict_dict.get("auditor_verdict") == "不通过":
            result["reason"] += f" | 独立审核不通过: {verdict_dict.get('auditor_feedback', '')}"

    return result


def _atr_multiplier(regime: str) -> float:
    """Dynamic ATR multiplier for grid range."""
    return {"low_vol": 1.5, "normal": 2.0, "high_vol": 3.0}.get(regime, 2.0)


def _calculate_grid_params(
    current_price: float, atr: float, volatility_regime: str,
    fusion_confidence: float, trading_capital: int,
    atr_mult_override: float | None = None,
    layers_override: int | None = None,
    leverage_override: int | None = None,
    cap_pct_override: float | None = None,
) -> tuple[dict | None, dict | None]:
    """Calculate grid parameters. Returns (grid, None) or (None, error_dict)."""
    atr_pct = atr / current_price if current_price > 0 else 0
    center = current_price
    atr_mult = atr_mult_override or _atr_multiplier(volatility_regime)
    range_high = center + atr * atr_mult
    range_low = center - atr * atr_mult

    if layers_override is not None:
        layers = layers_override
    else:
        layers = min(8, max(3, int(atr_pct * 100)))
        # Ensure reasonable layer spacing: each layer should span >= 0.3×ATR
        width = (range_high - range_low)
        spacing = width / layers if layers > 0 else 0
        min_spacing = atr * 0.3
        if spacing < min_spacing and layers > 3:
            layers = max(3, int(width / min_spacing))

    cap_pct = cap_pct_override or (0.20 + (fusion_confidence / 100) * 0.80)
    total_usd = trading_capital * cap_pct
    per_layer_usd = total_usd / layers
    leverage = leverage_override or evaluate_leverage(atr_pct, volatility_regime, fusion_confidence)

    if per_layer_usd < 10:
        return None, {
            "enabled": False, "action": "disabled", "symbol": "N/A",
            "reason": f"每层资金{per_layer_usd:.0f}U低于最小下单要求(>=10U)，不开仓",
        }

    grid = {
        "enabled": True, "action": "open",
        "center_price": round(center, 2),
        "range_low": round(range_low, 2),
        "range_high": round(range_high, 2),
        "range_width_pct": round((range_high - range_low) / center * 100, 2),
        "layers": layers,
        "layer_spacing": round((range_high - range_low) / layers, 2),
        "per_layer_usd": round(per_layer_usd, 2),
        "total_usd": round(total_usd, 2),
        "capital_pct": round(cap_pct * 100, 1),
        "leverage": leverage,
        "atr_pct": atr_pct,
    }
    return grid, None


def calculate_grid(
    symbol: str,
    current_price: float,
    atr: float,
    fusion_signal: str,
    fusion_confidence: float,
    volatility_regime: str,
) -> dict:
    """Calculate neutral grid parameters with dynamic leverage & capital."""
    settings = get_settings()
    trading_capital = settings.trading_capital
    atr_pct = atr / current_price if current_price > 0 else 0

    if not current_price or current_price <= 0 or atr <= 0:
        return {
            "enabled": False, "action": "disabled", "symbol": symbol,
            "reason": "数据不足（价格或ATR为0）",
        }

    should_enable = (
        fusion_signal == "HOLD" and volatility_regime == "high_vol"
    )
    if not should_enable:
        return {
            "enabled": False, "action": "disabled", "symbol": symbol,
            "reason": "方向明确或波动不足，不启用网格",
        }

    grid, err = _calculate_grid_params(
        current_price, atr, volatility_regime, fusion_confidence, trading_capital
    )
    if err:
        return {**err, "symbol": symbol}

    atr_mult = _atr_multiplier(volatility_regime)
    grid["symbol"] = symbol
    grid["reason"] = f"方向不明+高波动(ATR%={atr_pct:.1%})，启用中性网格(区间±ATR×{atr_mult}, {grid['layers']}层, {grid['capital_pct']:.0%}资金, {grid['leverage']}x)"

    # LLM review
    grid_review = _llm_grid_review(grid, symbol, atr_pct, volatility_regime, fusion_signal)
    return _build_review_result(grid_review, grid)


def check_grid_close(
    grid_config: dict, current_price: float, new_fusion_signal: str,
    new_fusion_confidence: float,
) -> dict:
    """Check if grid should be closed based on price or new signal."""
    if not grid_config or not grid_config.get("enabled"):
        return {"action": "none", "reason": "网格未启用"}

    if current_price > grid_config["range_high"]:
        return {"action": "close", "reason": f"价格突破网格上限 {grid_config['range_high']:.2f}"}
    if current_price < grid_config["range_low"]:
        return {"action": "close", "reason": f"价格跌破网格下限 {grid_config['range_low']:.2f}"}

    if new_fusion_signal in ("LONG", "SHORT") and new_fusion_confidence >= 35:
        return {
            "action": "close",
            "reason": f"新方向信号 {new_fusion_signal} (信心{new_fusion_confidence}%)",
        }

    return {"action": "hold", "reason": "网格继续运行"}


def _regenerate_grid_with_feedback(
    symbol: str, current_price: float, atr: float, fusion_signal: str,
    fusion_confidence: float, volatility_regime: str,
    feedback: str, previous_grid: dict,
) -> dict:
    """
    Re-generate grid parameters in response to auditor feedback.
    The auditor only has "challenge right" — the regenerated grid is the final result.
    """
    settings = get_settings()
    trading_capital = settings.trading_capital
    atr_pct = atr / current_price if current_price > 0 else 0

    fb = feedback.lower() if feedback else ""

    # Parse feedback and adjust parameters accordingly
    # Each keyword maps to a heuristic parameter change
    atr_mult_override = None
    layers_override = None
    leverage_override = None
    cap_pct_override = None

    if "间距太大" in fb or "间距过大" in fb or "层数太少" in fb:
        # Increase number of layers
        current_layers = previous_grid.get("layers", 5)
        layers_override = min(12, current_layers + 2)
    if "间距太小" in fb or "层数太多" in fb:
        current_layers = previous_grid.get("layers", 8)
        layers_override = max(3, current_layers - 2)
    if "杠杆" in fb or "过高" in fb:
        leverage_override = max(1, previous_grid.get("leverage", 3) - 1)
    if "区间" in fb or "范围" in fb:
        if "窄" in fb or "小" in fb:
            current_mult = _atr_multiplier(volatility_regime)
            atr_mult_override = current_mult + 1.0
        elif "宽" in fb or "大" in fb:
            current_mult = _atr_multiplier(volatility_regime)
            atr_mult_override = max(1.5, current_mult - 1.0)
    if "资金不足" in fb or "资金" in fb or "仓位" in fb:
        current_cap = previous_grid.get("capital_pct", 60) / 100
        cap_pct_override = max(0.3, current_cap * 0.7)

    grid, err = _calculate_grid_params(
        current_price, atr, volatility_regime, fusion_confidence, trading_capital,
        atr_mult_override, layers_override, leverage_override, cap_pct_override,
    )
    if err:
        return {**err, "symbol": symbol}

    grid["symbol"] = symbol
    grid["reason"] = f"网格重生成(参考审核反馈): 区间±ATR×{atr_mult_override or _atr_multiplier(volatility_regime)}, {grid['layers']}层, {grid['capital_pct']:.0%}资金, {grid['leverage']}x"

    # Re-review the regenerated grid
    grid_review = _llm_grid_review(grid, symbol, atr_pct, volatility_regime, fusion_signal)
    # Final result: the regenerated grid is the answer, regardless of review outcome
    return _build_review_result(grid_review, grid)


def grid_agent(
    symbol: str,
    current_price: float,
    atr: float,
    fusion_signal: str,
    fusion_confidence: float,
    volatility_regime: str,
    existing_grid: dict | None = None,
) -> dict:
    """
    Main grid agent entry point.
    Flow: existing_grid check -> close/hold -> LLM re-review -> calculate new grid
    If auditor rejects, regenerate once with feedback, final result is regenerated grid.
    """
    atr_pct = atr / current_price if current_price > 0 else 0

    # --- Step 1: Handle existing grid ---
    if existing_grid and existing_grid.get("enabled"):
        close_check = check_grid_close(
            existing_grid, current_price, fusion_signal, fusion_confidence,
        )
        if close_check["action"] == "close":
            return {
                "enabled": False, "action": "close", "symbol": symbol,
                "reason": close_check["reason"],
                "previous_grid": existing_grid,
            }
        elif close_check["action"] == "hold":
            # CRITICAL: existing grid must pass LLM re-review every week
            grid_review = _llm_grid_review(
                existing_grid, symbol, atr_pct, volatility_regime, fusion_signal,
            )
            base = {
                **existing_grid,
                "action": "hold",
                "reason": "网格继续运行(LLM重新审核通过)",
                # Recalculate leverage based on current conditions
                "leverage": evaluate_leverage(atr_pct, volatility_regime, fusion_confidence),
            }
            return _build_review_result(grid_review, base)

    # --- Step 2: Calculate new grid (or confirm not enabled) ---
    grid, err = _calculate_grid_params(
        current_price, atr, volatility_regime, fusion_confidence, get_settings().trading_capital
    )
    if err:
        return {**err, "symbol": symbol}

    grid["symbol"] = symbol
    grid["reason"] = f"方向不明+高波动(ATR%={atr_pct:.1%})，启用中性网格(区间±ATR×{_atr_multiplier(volatility_regime)}, {grid['layers']}层, {grid['capital_pct']:.0%}资金, {grid['leverage']}x)"

    # LLM review
    grid_review = _llm_grid_review(grid, symbol, atr_pct, volatility_regime, fusion_signal)

    # Step 3: If auditor rejects, regenerate once with feedback
    verdict = grid_review.get("verdict", "APPROVE")
    auditor_verdict = grid_review.get("auditor_verdict", "通过")
    is_rejected = (
        verdict in ("REJECT", "MODIFY", "NO_LLM")
        or auditor_verdict == "不通过"
    )
    if is_rejected:
        feedback = grid_review.get("auditor_feedback", "") or grid_review.get("reasoning", "")
        return _regenerate_grid_with_feedback(
            symbol, current_price, atr, fusion_signal, fusion_confidence,
            volatility_regime, feedback, grid,
        )

    return _build_review_result(grid_review, grid)
