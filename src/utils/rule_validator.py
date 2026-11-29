"""Direction validation for stop-loss / take-profit levels.

Single chokepoint used by every rule source (weekly direct_entry,
opportunity dip-buy/rally-sell, news-triggered, post-entry LLM).
LLM-generated levels are never trusted blindly: a level on the wrong
side of entry is rejected and replaced by an ATR-based fallback.

Direction rules:
  LONG : SL < entry < TP
  SHORT: TP < entry < SL
"""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger("okx-multiasset-ai-trader.rule-validator")

# Default ATR distance as fraction of entry when no ATR is supplied.
DEFAULT_ATR_PCT = 0.02
# SL distance = 2 ATR, TP distance = 4 ATR (1:2 risk-reward, matches risk_agent).
SL_ATR_MULT = 2.0
TP_ATR_MULT = 4.0

# ---- Entry-quality gates (user-set 2026-11-23) --------------------------------
# LLM levels that are directionally correct but structurally bad (e.g. a 15%
# stop against a 3% target, risk-reward ~0.2) must not reach the order book.
MIN_RISK_REWARD = 1.5          # reward distance / risk distance must be >= this
MIN_STOP_DIST_PCT = 0.01       # stop closer than 1% to entry is too tight (noise)
MAX_STOP_DIST_PCT = 0.10       # stop wider than 10% is an over-loose stop


def risk_reward(signal: str, entry: float, stop_loss: float,
                take_profit: float) -> Optional[float]:
    """Reward/risk ratio for a plan. None if inputs are unusable."""
    try:
        entry, stop_loss, take_profit = float(entry), float(stop_loss), float(take_profit)
    except (TypeError, ValueError):
        return None
    if entry <= 0 or stop_loss <= 0 or take_profit <= 0:
        return None
    if signal == "SHORT":
        risk = stop_loss - entry
        reward = entry - take_profit
    elif signal == "LONG":
        risk = entry - stop_loss
        reward = take_profit - entry
    else:
        return None
    if risk <= 0 or reward <= 0:
        return None
    return reward / risk


def passes_quality_gate(signal: str, entry: float, stop_loss: float,
                        take_profit: float) -> bool:
    """True when the plan meets min R:R and sane stop-distance bounds."""
    rr = risk_reward(signal, entry, stop_loss, take_profit)
    if rr is None or rr < MIN_RISK_REWARD:
        return False
    stop_dist = abs(stop_loss - entry) / entry
    if not (MIN_STOP_DIST_PCT <= stop_dist <= MAX_STOP_DIST_PCT):
        return False
    return True


def fallback_levels(signal: str, entry: float, atr_pct: float = DEFAULT_ATR_PCT) -> tuple[float, float]:
    """Return directionally-correct (stop_loss, take_profit) from ATR."""
    atr_val = entry * max(atr_pct, 1e-6)
    if signal == "LONG":
        return round(entry - SL_ATR_MULT * atr_val, 6), round(entry + TP_ATR_MULT * atr_val, 6)
    # SHORT
    return round(entry + SL_ATR_MULT * atr_val, 6), round(entry - TP_ATR_MULT * atr_val, 6)


def validate_levels(
    signal: str,
    entry: float,
    stop_loss: float,
    take_profit: float,
    atr_pct: float = DEFAULT_ATR_PCT,
    asset: str = "",
) -> tuple[float, float, bool]:
    """Validate and, if necessary, repair SL/TP for the given direction.

    Returns (stop_loss, take_profit, repaired). ``repaired`` is True when
    one or both levels were replaced by the ATR fallback.
    """
    signal = (signal or "").upper()
    entry = float(entry or 0)
    stop_loss = float(stop_loss or 0)
    take_profit = float(take_profit or 0)

    if entry <= 0 or signal not in ("LONG", "SHORT"):
        return stop_loss, take_profit, False

    if signal == "LONG":
        direction_ok = 0 < stop_loss < entry < take_profit
    else:  # SHORT
        direction_ok = 0 < take_profit < entry < stop_loss

    if direction_ok and passes_quality_gate(signal, entry, stop_loss, take_profit):
        return round(stop_loss, 6), round(take_profit, 6), False

    # Either the direction was wrong or the structure failed the quality gate
    # (R:R below MIN_RISK_REWARD, or stop distance outside the sane band).
    # Replace with the standard ATR 1:2 levels so a bad LLM plan never reaches
    # the order book.
    fb_sl, fb_tp = fallback_levels(signal, entry, atr_pct)
    if not direction_ok:
        reason = "wrong-direction levels"
    else:
        rr = risk_reward(signal, entry, stop_loss, take_profit)
        reason = f"quality gate failed (R:R={None if rr is None else round(rr, 2)})"
    logger.warning(
        "[%s] %s levels rejected: %s (entry=%s SL=%s TP=%s); ATR fallback SL=%s TP=%s",
        asset, signal, reason, entry, stop_loss, take_profit, fb_sl, fb_tp,
    )
    return fb_sl, fb_tp, True


def validate_rule(rule: dict, atr_pct: float = DEFAULT_ATR_PCT) -> dict:
    """Validate a condition-rule dict in place; return the same dict.

    Rules without an entry price or with HOLD signal are returned untouched.
    """
    signal = (rule.get("signal") or "").upper()
    entry = float(rule.get("entry_price") or 0)
    if signal not in ("LONG", "SHORT") or entry <= 0:
        return rule

    sl, tp, repaired = validate_levels(
        signal,
        entry,
        rule.get("stop_loss", 0) or 0,
        rule.get("take_profit", 0) or 0,
        atr_pct=rule.get("atr_pct", atr_pct) or atr_pct,
        asset=rule.get("asset", ""),
    )
    rule["stop_loss"] = sl
    rule["take_profit"] = tp
    if repaired:
        rule["levels_repaired"] = True
    return rule


# ---------------------------------------------------------------------------
# v2.1 multi-plan rule contract
# ---------------------------------------------------------------------------
import uuid as _uuid
from datetime import datetime as _datetime


def make_rule_id(asset: str) -> str:
    """Unique id for one entry plan; an asset may carry several rules."""
    return f"{asset}_{_uuid.uuid4().hex[:8]}"


def build_rule(asset: str, signal: str, entry: float, stop_loss: float,
               take_profit: float, rule_type: str, *, source: str = "llm",
               confirm: dict | None = None, condition_desc: str = "",
               confidence: int = 0, position_usd: float = 0,
               atr_pct: float = DEFAULT_ATR_PCT, extra: dict | None = None) -> dict | None:
    """Construct one validated condition rule.

    Levels are direction-validated and ATR-repaired against the given entry.
    Returns None when entry is non-positive so callers can skip cleanly.
    ``confirm`` carries optional compound triggers, e.g.
    {"type": "volume_surge", "volume_ratio": 1.5} or
    {"type": "retest", "break_level": 3700.4}.
    """
    signal = (signal or "").upper()
    entry = float(entry or 0)
    if signal not in ("LONG", "SHORT") or entry <= 0:
        return None

    sl, tp, repaired = validate_levels(signal, entry, stop_loss or 0,
                                       take_profit or 0, atr_pct=atr_pct, asset=asset)
    rule = {
        "rule_id": make_rule_id(asset),
        "asset": asset,
        "signal": signal,
        "entry_price": round(entry, 6),
        "stop_loss": round(sl, 6),
        "take_profit": round(tp, 6),
        "position_usd": position_usd,
        "confidence": confidence,
        "rule_type": rule_type,
        "source": source,  # llm | atr
        "confirm": confirm or None,
        "condition_desc": condition_desc,
        "created_at": _datetime.now().isoformat(),
        "status": "active",
        "expires_at": None,
    }
    if repaired:
        rule["levels_repaired"] = True
    if extra:
        rule.update(extra)
    return rule


def is_rule_invalidated(rule: dict, current_price: float) -> bool:
    """An untriggered rule is spent once price has already crossed its target.

    SHORT: price already below take-profit (the down-move happened without us).
    LONG : price already above take-profit (the up-move happened without us).
    Also invalidate on crossing the stop in the adverse breakout direction,
    which means the assumed setup no longer exists.
    """
    if rule.get("status") != "active" or not current_price:
        return False
    signal = (rule.get("signal") or "").upper()
    entry = float(rule.get("entry_price") or 0)
    sl = float(rule.get("stop_loss") or 0)
    tp = float(rule.get("take_profit") or 0)
    if entry <= 0:
        return False
    if signal == "SHORT":
        return (tp > 0 and current_price <= tp) or (sl > 0 and current_price >= sl)
    if signal == "LONG":
        return (tp > 0 and current_price >= tp) or (sl > 0 and current_price <= sl)
    return False
