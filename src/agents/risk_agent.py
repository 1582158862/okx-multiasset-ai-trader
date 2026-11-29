"""Risk Agent — v2.0: multi-asset position sizing, correlation, stop-loss/take-profit.

Key changes from v1.x:
- Full-capital mode (no 200U limit): uses entire demo account balance
- Dynamic position expansion: initial 3 positions, can expand to max 6 after triggers
- Correlation check between selected assets (not just BTC-XAU)
- Dynamic stop-loss and take-profit calculation per asset
- Hard risk limits: max 6 positions, max 90% total exposure
"""

import logging
from typing import Optional

import pandas as pd

from src.state import AgentState, SignalResult
from src.utils.config import get_settings, ASSETS
from src.utils.db import get_db_connection

logger = logging.getLogger("okx-multiasset-ai-trader.risk")


def calculate_position_size(
    signal: SignalResult,
    fusion: dict,
    atr_pct: float,
    capital: int,
    vix_level: float = 15,
    regime: str = "normal",
) -> dict:
    """Volatility-regime adjusted position sizing for a single asset."""
    confidence = fusion.get("confidence", signal.confidence)
    fusion_signal = fusion.get("signal", signal.signal)

    # Base position: target 15% of capital per asset at 100% confidence
    # (user-set 2026-11-21; ATR/VIX multipliers below still scale this).
    base_pct = confidence / 100 * 0.15

    # ATR adjustment
    if atr_pct > 0.05:
        base_pct *= 0.5
    elif atr_pct > 0.03:
        base_pct *= 0.75
    elif atr_pct < 0.01:
        base_pct *= 1.2

    # VIX regime
    if vix_level > 30:
        base_pct *= 0.3
    elif vix_level > 25:
        base_pct *= 0.5
    elif vix_level < 12:
        base_pct *= 1.1

    if confidence < 15:
        base_pct = 0

    position_pct = int(base_pct * 100 / 5) * 5
    position_pct = max(0, min(position_pct, 60))  # max 60% per asset (full-capital mode)

    if fusion_signal == "HOLD":
        position_pct = 0

    # Stop-loss and take-profit
    stop_mult_map = {"high_vol": 5.0, "low_vol": 1.5, "normal": 3.0}
    stop_mult = stop_mult_map.get(regime, 3.0)
    stop_loss_pct = round(atr_pct * stop_mult * 100, 2)
    take_profit_pct = round(stop_loss_pct * 2, 2)  # 1:2 risk-reward

    return {
        "position_pct": position_pct,
        "position_usd": capital * position_pct / 100,
        "stop_loss_pct": stop_loss_pct,
        "take_profit_pct": take_profit_pct,
        "regime": regime,
    }


def check_correlation_multi(
    selected_assets: list[str],
    market_data: dict,
) -> dict:
    """Check pairwise correlation between selected assets.

    Returns correlation matrix and whether any pair is too correlated.
    """
    if len(selected_assets) <= 1:
        return {"max_correlation": 0.0, "high_corr_pairs": [], "multiplier": 1.0}

    returns_data = {}
    for asset in selected_assets:
        data = market_data.get(asset)
        if data and data.get("daily") is not None and not data["daily"].empty:
            returns = data["daily"]["close"].pct_change().dropna()
            returns_data[asset] = returns

    if len(returns_data) < 2:
        return {"max_correlation": 0.0, "high_corr_pairs": [], "multiplier": 1.0}

    max_corr = 0.0
    high_corr_pairs = []

    assets_with_data = list(returns_data.keys())
    for i in range(len(assets_with_data)):
        for j in range(i + 1, len(assets_with_data)):
            a1, a2 = assets_with_data[i], assets_with_data[j]
            r1, r2 = returns_data[a1], returns_data[a2]
            corr_idx = r1.index.intersection(r2.index)
            if len(corr_idx) > 10:
                corr = r1.loc[corr_idx].corr(r2.loc[corr_idx])
                if abs(corr) > max_corr:
                    max_corr = abs(corr)
                if abs(corr) > 0.7:
                    high_corr_pairs.append((a1, a2, round(corr, 2)))

    # Reduce total exposure if high correlation
    multiplier = 1.0
    if max_corr > 0.8:
        multiplier = 0.6
    elif max_corr > 0.6:
        multiplier = 0.8

    return {
        "max_correlation": round(max_corr, 2),
        "high_corr_pairs": high_corr_pairs,
        "multiplier": multiplier,
    }


def get_recent_pnl() -> dict:
    """Get recent P&L summary from database."""
    try:
        conn = get_db_connection()
        rows = conn.execute(
            "SELECT week, total_pnl, is_correct FROM pnl_tracking ORDER BY week DESC LIMIT 8"
        ).fetchall()
        conn.close()

        if not rows:
            return {"available": False}

        total_pnl = sum(r["total_pnl"] for r in rows if r["total_pnl"] is not None) or 0
        correct = sum(1 for r in rows if r["is_correct"] == 1)
        total = len([r for r in rows if r["is_correct"] is not None])
        win_rate = correct / total if total > 0 else 0

        streak = 0
        max_streak = 0
        for r in reversed(rows):
            if (r["total_pnl"] or 0) < 0:
                streak += 1
                max_streak = max(max_streak, streak)
            else:
                streak = 0

        return {
            "available": True,
            "weeks": len(rows),
            "total_pnl": round(total_pnl, 2),
            "win_rate": round(win_rate, 2),
            "max_loss_streak": max_streak,
        }
    except Exception:
        return {"available": False}


def detect_volatility_regime(market_data: dict, macro_data: dict) -> tuple[float, str]:
    """Detect volatility regime from VIX (FRED) and average ATR."""
    # Use actual VIX from FRED if available
    vix_data = macro_data.get("vix")
    vix_level = 15.0  # default
    if vix_data and vix_data.get("available"):
        vix_level = float(vix_data.get("current", 15))

    # Compute average ATR% across available assets
    atr_pcts = []
    for asset, data in market_data.items():
        if asset == "fear_greed" or data is None:
            continue
        daily = data.get("daily")
        if daily is not None and not daily.empty and len(daily) > 14:
            atr = _compute_atr_raw(daily)
            close = float(daily["close"].iloc[-1])
            if close > 0:
                atr_pcts.append(atr / close)

    avg_atr_pct = sum(atr_pcts) / len(atr_pcts) if atr_pcts else 0.02

    if vix_level > 25 or avg_atr_pct > 0.04:
        return vix_level, "high_vol"
    elif vix_level < 13 and avg_atr_pct < 0.015:
        return vix_level, "low_vol"
    return vix_level, "normal"


def risk_agent_multi(state: AgentState) -> dict:
    """v2.0 LangGraph node: Multi-asset risk assessment with dynamic expansion."""
    settings = get_settings()

    # Full-capital mode: read actual balance from OKX, fallback to config
    capital = settings.trading_capital
    try:
        from src.data.okx_trader import get_balance
        balance = get_balance()
        if balance and balance.get("USDT", {}).get("total"):
            capital = float(balance["USDT"]["total"])
            logger.info(f"Full-capital mode: OKX balance = {capital:.2f} USDT")
    except Exception as e:
        logger.warning(f"Could not fetch OKX balance, using config capital: {e}")

    market_data = state.get("market_data", {})
    macro_data = state.get("macro_data", {})
    asset_fusion = state.get("asset_fusion", {})
    selected_assets = state.get("selected_assets", [])

    # Dynamic expansion: check current holdings to determine max new positions
    # Initial run: max 3 new positions. Subsequent triggers: can add up to 3 more (total 6)
    try:
        from src.data.okx_trader import get_open_positions_dict
        current_positions = get_open_positions_dict()
        current_holding_count = len(current_positions)
    except Exception:
        current_holding_count = 0

    max_total_positions = 6
    max_new_this_round = max(0, max_total_positions - current_holding_count)
    # Cap new selections per round to 3
    if current_holding_count == 0:
        max_new_this_round = min(3, len(selected_assets))
    else:
        max_new_this_round = min(3, max_new_this_round, len(selected_assets))

    # Trim selected_assets if exceeding limit
    if len(selected_assets) > max_new_this_round:
        selected_assets = selected_assets[:max_new_this_round]
        logger.info(f"Trimmed selections to {max_new_this_round} (current holdings: {current_holding_count})")

    # Detect volatility regime
    vix_level, regime = detect_volatility_regime(market_data, macro_data)

    # Correlation check between selected assets
    corr = check_correlation_multi(selected_assets, market_data)

    # Position sizing for each selected asset
    asset_sizing = {}
    total_exposure = 0

    for asset in selected_assets:
        fusion = asset_fusion.get(asset, {})
        ta = state.get("asset_results", {}).get(asset, {}).get("ta")

        # Compute ATR for this asset
        atr_pct = 0.02
        data = market_data.get(asset)
        if data and data.get("daily") is not None and not data["daily"].empty:
            daily = data["daily"]
            atr = _compute_atr_raw(daily)
            close = float(daily["close"].iloc[-1])
            if close > 0:
                atr_pct = atr / close

        sizing = calculate_position_size(
            ta or SignalResult(signal="HOLD", confidence=0, reasoning=""),
            fusion,
            atr_pct,
            capital,
            vix_level,
            regime,
        )

        # Current price for stop/take-profit calculation
        current_price = float(data["daily"]["close"].iloc[-1]) if data and data.get("daily") is not None and not data["daily"].empty else 0

        # Compute absolute stop-loss and take-profit prices
        if sizing["position_pct"] > 0 and current_price > 0:
            signal = fusion.get("signal", "HOLD")
            sl_dist = current_price * sizing["stop_loss_pct"] / 100
            tp_dist = current_price * sizing["take_profit_pct"] / 100

            if signal == "LONG":
                sizing["stop_loss_price"] = round(current_price - sl_dist, 4)
                sizing["take_profit_price"] = round(current_price + tp_dist, 4)
                sizing["entry_condition"] = {"type": "limit_buy", "price": round(current_price, 4)}
            elif signal == "SHORT":
                sizing["stop_loss_price"] = round(current_price + sl_dist, 4)
                sizing["take_profit_price"] = round(current_price - tp_dist, 4)
                sizing["entry_condition"] = {"type": "limit_sell", "price": round(current_price, 4)}

            sizing["current_price"] = current_price
            sizing["atr_pct"] = round(atr_pct, 4)

        asset_sizing[asset] = sizing
        total_exposure += sizing["position_pct"]

    # Apply correlation multiplier
    total_exposure = int(total_exposure * corr.get("multiplier", 1.0))
    total_exposure = min(total_exposure, 90)  # hard cap at 90% (full-capital mode)

    # P&L feedback
    pnl_summary = get_recent_pnl()
    pnl_notes = ""
    if pnl_summary.get("available"):
        if pnl_summary.get("win_rate", 1) < 0.4 and pnl_summary.get("weeks", 0) >= 3:
            pnl_notes = f"⚠ 近{pnl_summary['weeks']}周胜率仅{pnl_summary['win_rate']:.0%}, 建议降仓位"
            for asset in asset_sizing:
                asset_sizing[asset]["position_pct"] = max(0, asset_sizing[asset]["position_pct"] // 2)
        elif pnl_summary.get("max_loss_streak", 0) >= 3:
            pnl_notes = f"⚠ 连续{pnl_summary['max_loss_streak']}周亏损,策略可能失效,建议暂停交易"

    return {
        "risk_assessment": {
            "asset_sizing": asset_sizing,
            "selected_assets": selected_assets,
            "total_exposure_pct": total_exposure,
            "volatility_regime": regime,
            "vix_level": round(vix_level, 1),
            "correlation": corr,
            "pnl_feedback": pnl_notes if pnl_notes else None,
            "pnl_summary": pnl_summary,
            "max_positions": 6,
            "current_holdings": current_holding_count,
            "max_new_this_round": max_new_this_round,
            "capital": round(capital, 2),
            "reasoning": (
                f"全仓模式: {capital:.0f}U | "
                f"波动环境: {regime}(VIX={vix_level:.0f}), "
                f"当前持仓{current_holding_count}/6, "
                f"本轮新增{len(selected_assets)}个(上限{max_new_this_round}), "
                f"总敞口{total_exposure}%, "
                f"最大相关性{corr.get('max_correlation', 0):.2f}"
                + (f" | {pnl_notes}" if pnl_notes else "")
            ),
        }
    }


def _compute_atr_raw(df: pd.DataFrame, period: int = 14) -> float:
    """Compute ATR from raw OHLCV DataFrame."""
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return float(tr.rolling(period).mean().iloc[-1])


# v1.x compat wrapper
def risk_agent(state: AgentState) -> dict:
    """v1.x compat: delegate to multi-asset risk agent."""
    return risk_agent_multi(state)