"""Condition Checker — v2.0: evaluates price and news conditions for trigger.

Checks:
1. Entry conditions: price reached entry point for pending signals
2. Stop-loss: position price hit stop-loss
3. Take-profit: position price hit take-profit
4. News: extreme sentiment triggered
"""

import logging
from datetime import datetime
from typing import Optional

from src.data.fetcher import fetch_current_price, fetch_klines
from src.data.okx_trader import get_open_positions_dict
from src.utils.config import get_settings, asset_to_symbol

logger = logging.getLogger("okx-multiasset-ai-trader.monitor")


def _single_confirm_ok(confirm: dict, rule: dict, asset: str, price: float) -> bool:
    """Evaluate one confirm block via the pattern dispatch table.

    Directional safety rejects a bullish pattern on a SHORT plan and vice
    versa. An un-evaluable / unknown confirm blocks the trigger (never guess).
    """
    from src.monitor import patterns

    ctype = confirm.get("type")
    fn_entry = patterns.DISPATCH.get(ctype)
    if fn_entry is None:
        logger.warning(f"Unknown confirm type {ctype} for {asset}, blocking trigger")
        return False

    fn, param_names = fn_entry
    signal = (rule.get("signal") or "").upper()

    # Directional sanity: pattern polarity must match the plan direction.
    if ctype in patterns.BEARISH_TYPES and signal != "SHORT":
        logger.warning(f"{ctype} only valid for SHORT, got {signal} on {asset}")
        return False
    if ctype in patterns.BULLISH_TYPES and signal != "LONG":
        logger.warning(f"{ctype} only valid for LONG, got {signal} on {asset}")
        return False

    try:
        symbol = asset_to_symbol(asset)
        df = fetch_klines(symbol, "1h", limit=40)
    except Exception as e:
        logger.warning(f"confirm klines fetch failed for {asset}: {e}")
        return False
    if df is None:
        return False

    try:
        if ctype == "volume_surge":
            ratio = float(confirm.get("volume_ratio", 1.5) or 1.5)
            ok = fn(df, ratio)
            if not ok:
                logger.info(f"Confirm pending {asset}: volume_surge {ratio}x not met")
            return bool(ok)
        if ctype == "retest":
            break_level = float(confirm.get("break_level", 0) or 0)
            if break_level <= 0:
                return False
            return bool(fn(df, break_level, signal, price))
        if ctype in ("long_upper_shadow", "long_lower_shadow"):
            mult = float(confirm.get("shadow_mult", 2.0) or 2.0)
            return bool(fn(df, mult))
        # No-parameter candle/divergence patterns.
        return bool(fn(df))
    except Exception as e:
        logger.warning(f"confirm {ctype} failed for {asset}: {e}")
        return False


def _confirm_satisfied(rule: dict, asset: str, price: float) -> bool:
    """Evaluate compound trigger(s).

    ``confirm`` may be a single dict or a list of dicts. A list means AND:
    every condition must hold before the entry fires. Rules without any
    confirm block always pass (pure price trigger). A failed or un-evaluable
    confirmation blocks the trigger rather than guessing.
    """
    confirm = rule.get("confirm")
    if confirm is None:
        return True
    # Normalise single dict / list forms.
    if isinstance(confirm, dict):
        blocks = [confirm]
    elif isinstance(confirm, list) and confirm:
        blocks = [c for c in confirm if isinstance(c, dict)]
        if not blocks:
            return True
    else:
        return True
    return all(_single_confirm_ok(c, rule, asset, price) for c in blocks)


def check_entry_conditions(
    condition_rules: list[dict],
    current_prices: dict[str, float],
) -> list[dict]:
    """Check if any pending entry conditions are triggered.

    Args:
        condition_rules: List of active rules from weekly analysis
        current_prices: {asset: price} dict

    Returns:
        List of triggered rules with trigger info.
    """
    triggered = []
    # Authoritative duplicate guard: any asset already holding a live OKX
    # position is excluded up front. Rule-file status can be reset by the async
    # post-entry writer, but the exchange position cannot lie, so this is the
    # single source of truth that prevents a second entry on a held asset.
    try:
        held_assets = set(get_open_positions_dict().keys())
    except Exception:
        held_assets = set()
    for rule in condition_rules:
        if rule.get("status") != "active":
            continue

        asset = rule.get("asset")
        if asset in held_assets:
            # Held asset: its remaining entry plans are spent, not actionable.
            continue

        # v2.1: ATR-only rules for assets the LLM never reviewed are
        # watch_only — shown on the dashboard but forbidden from opening a
        # live position until an LLM plan (weekly or re-eval) replaces them.
        if rule.get("watch_only"):
            continue

        price = current_prices.get(asset)
        if price is None:
            continue

        entry_price = rule.get("entry_price", 0)
        if entry_price <= 0:
            continue

        signal = rule.get("signal", "HOLD")
        rule_type = rule.get("rule_type", "direct_entry")
        price_pct = abs(price - entry_price) / entry_price if entry_price > 0 else 0

        def _fire(trigger_kind: str):
            # Compound-condition gate (volume surge / retest). Price condition
            # met but confirmation pending -> wait, do not trigger.
            if not _confirm_satisfied(rule, asset, price):
                logger.info(f"Entry price met but confirm pending: {asset} ({trigger_kind})")
                return
            triggered.append({
                **rule,
                "trigger_type": trigger_kind,
                "trigger_price": price,
                "trigger_time": datetime.now().isoformat(),
            })
            rule["status"] = "triggered"
            rule["triggered_at"] = datetime.now().isoformat()
            logger.info(f"ENTRY triggered: {asset} {signal} @ {price} (entry target {entry_price}, kind {trigger_kind})")

        if rule_type == "direct_entry":
            # Direct entry: price within 1% of entry price
            if price_pct < 0.01:
                _fire("entry")
        elif rule_type == "opportunity_dip_buy":
            # Opportunity: price dropped TO or BELOW support level
            if price <= entry_price:
                _fire("opportunity_entry")
                if rule["status"] == "triggered":
                    logger.info(f"OPPORTUNITY dip-buy: {asset} LONG @ {price} (support {entry_price})")
        elif rule_type == "opportunity_rally_sell":
            # Opportunity: price rose TO or ABOVE resistance level
            if price >= entry_price:
                _fire("opportunity_entry")
                if rule["status"] == "triggered":
                    logger.info(f"OPPORTUNITY rally-sell: {asset} SHORT @ {price} (resistance {entry_price})")
        elif rule_type == "news_triggered":
            # News-triggered: same as opportunity — price crosses entry level
            if signal == "LONG" and price <= entry_price:
                _fire("news_entry")
            elif signal == "SHORT" and price >= entry_price:
                _fire("news_entry")
        elif rule_type == "post_entry_opportunity":
            # Post-entry LLM suggested next opportunity: same logic as opportunity
            if signal == "LONG" and price <= entry_price:
                _fire("post_entry")
            elif signal == "SHORT" and price >= entry_price:
                _fire("post_entry")
        else:
            # Fallback: old behavior
            if price_pct < 0.01:
                _fire("entry")

    # Multi-rule contract: when one rule for an asset fires and opens a
    # position, deactivate that asset's other still-pending rules so two plans
    # on the same instrument cannot both trigger.
    fired_assets = {t["asset"] for t in triggered}
    for rule in condition_rules:
        if (rule.get("asset") in fired_assets and rule.get("status") == "active"):
            rule["status"] = "superseded"
            rule["superseded_at"] = datetime.now().isoformat()

    return triggered


def check_stop_loss_take_profit(
    positions: dict[str, dict],
    current_prices: dict[str, float],
) -> list[dict]:
    """Check stop-loss and take-profit for open positions.

    Returns list of triggered exits.
    """
    triggered = []

    for asset, pos in positions.items():
        price = current_prices.get(asset)
        if price is None:
            continue

        entry_price = pos.get("entry_price", 0)
        side = pos.get("side", "long")

        # Get stop-loss and take-profit from position info
        # These should be stored when the position was opened
        stop_loss = pos.get("stop_loss")
        take_profit = pos.get("take_profit")

        # Stop-loss check
        if stop_loss and stop_loss > 0:
            if side == "long" and price <= stop_loss:
                triggered.append({
                    "asset": asset,
                    "trigger_type": "stop_loss",
                    "trigger_price": price,
                    "stop_loss": stop_loss,
                    "side": side,
                    "trigger_time": datetime.now().isoformat(),
                })
                logger.warning(f"STOP-LOSS triggered: {asset} @ {price} (SL={stop_loss})")
            elif side == "short" and price >= stop_loss:
                triggered.append({
                    "asset": asset,
                    "trigger_type": "stop_loss",
                    "trigger_price": price,
                    "stop_loss": stop_loss,
                    "side": side,
                    "trigger_time": datetime.now().isoformat(),
                })
                logger.warning(f"STOP-LOSS triggered: {asset} @ {price} (SL={stop_loss})")

        # Take-profit check
        if take_profit and take_profit > 0:
            if side == "long" and price >= take_profit:
                triggered.append({
                    "asset": asset,
                    "trigger_type": "take_profit",
                    "trigger_price": price,
                    "take_profit": take_profit,
                    "side": side,
                    "trigger_time": datetime.now().isoformat(),
                })
                logger.info(f"TAKE-PROFIT triggered: {asset} @ {price} (TP={take_profit})")
            elif side == "short" and price <= take_profit:
                triggered.append({
                    "asset": asset,
                    "trigger_type": "take_profit",
                    "trigger_price": price,
                    "take_profit": take_profit,
                    "side": side,
                    "trigger_time": datetime.now().isoformat(),
                })
                logger.info(f"TAKE-PROFIT triggered: {asset} @ {price} (TP={take_profit})")

    return triggered


def check_trailing_stop(
    positions: dict[str, dict],
    current_prices: dict[str, float],
    trailing_pct: float = 0.03,
) -> list[dict]:
    """Check trailing stop-loss for positions in profit.

    If position is in profit, move stop-loss up to lock in gains.
    """
    adjustments = []

    for asset, pos in positions.items():
        price = current_prices.get(asset)
        if price is None:
            continue

        entry_price = pos.get("entry_price", 0)
        if entry_price <= 0:
            continue

        side = pos.get("side", "long")
        pnl_pct = (price - entry_price) / entry_price if side == "long" else (entry_price - price) / entry_price

        # Only trail if in profit > 2%
        if pnl_pct > 0.02:
            if side == "long":
                new_stop = price * (1 - trailing_pct)
                old_stop = pos.get("stop_loss", 0)
                if new_stop > old_stop:
                    adjustments.append({
                        "asset": asset,
                        "action": "update_stop_loss",
                        "old_stop": old_stop,
                        "new_stop": round(new_stop, 4),
                        "current_price": price,
                    })
            elif side == "short":
                new_stop = price * (1 + trailing_pct)
                old_stop = pos.get("stop_loss", 0)
                if old_stop == 0 or new_stop < old_stop:
                    adjustments.append({
                        "asset": asset,
                        "action": "update_stop_loss",
                        "old_stop": old_stop,
                        "new_stop": round(new_stop, 4),
                        "current_price": price,
                    })

    return adjustments