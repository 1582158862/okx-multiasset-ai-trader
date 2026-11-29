"""Candlestick / volume / retest pattern library for compound entry confirm.

Every detector is a pure function over an OHLCV DataFrame (1H klines, last row
= the currently forming/closed bar) and returns True when the pattern holds.
The condition checker dispatches LLM-supplied ``confirm`` blocks to these by
``type``. All thresholds are centralised here so they can be tuned in one place.

Supported confirm types (the LLM white-list in fusion_agent mirrors these):
  volume_surge        current bar volume >= recent average * volume_ratio
  retest              level broken first, price now returned near it
  bearish_engulfing   current bearish body fully engulfs prior bullish body
  bullish_engulfing   mirror of the above
  long_upper_shadow   upper shadow >= body * shadow_mult (stalling / top)
  long_lower_shadow   lower shadow >= body * shadow_mult (probe / bottom)
  bearish_divergence price makes a higher high while volume makes a lower high
  bullish_divergence price makes a lower low while volume makes a lower low
"""
from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger("okx-multiasset-ai-trader.patterns")

# Shared tunables.
VOLUME_LOOKBACK = 20          # bars used for the average-volume baseline
RETEST_TOL = 0.01             # within 1% of the broken level counts as a retest
SHADOW_MULT_DEFAULT = 2.0     # shadow must be at least 2x the real body
DIVERGENCE_WINDOW = 10        # bars compared for a price/volume divergence
MIN_BODY_EPS = 1e-9           # guard against zero-body / zero-price divisions


def _valid(df, min_rows: int) -> bool:
    return isinstance(df, pd.DataFrame) and len(df) >= min_rows and all(
        c in df.columns for c in ("open", "high", "low", "close", "volume"))


def volume_surge(df: pd.DataFrame, volume_ratio: float = 1.5,
                 lookback: int = VOLUME_LOOKBACK) -> bool:
    """Latest-bar volume exceeds the trailing average by ``volume_ratio``."""
    if not _valid(df, lookback + 1):
        return False
    try:
        avg_vol = float(df["volume"].iloc[-(lookback + 1):-1].mean())
        cur_vol = float(df["volume"].iloc[-1])
        if avg_vol <= 0:
            return False
        return cur_vol >= avg_vol * float(volume_ratio)
    except Exception as e:
        logger.warning(f"volume_surge failed: {e}")
        return False


def retest(df: pd.DataFrame, break_level: float, signal: str,
           current_price: float, tol: float = RETEST_TOL) -> bool:
    """Price crossed ``break_level`` within recent bars and now sits near it."""
    if not _valid(df, 5) or break_level <= 0 or current_price <= 0:
        return False
    try:
        recent = df.tail(VOLUME_LOOKBACK)
        near = abs(current_price - break_level) / break_level <= tol
        sig = (signal or "").upper()
        if sig == "SHORT":
            # Downtrend continuation: price previously fell below the level
            # and has now bounced back up to retest it as resistance.
            crossed = float(recent["low"].min()) <= break_level
        else:
            # Uptrend continuation: price previously broke above the level
            # and has now pulled back to retest it as support.
            crossed = float(recent["high"].max()) >= break_level
        return bool(crossed and near)
    except Exception as e:
        logger.warning(f"retest failed: {e}")
        return False


def bearish_engulfing(df: pd.DataFrame) -> bool:
    """Current bearish bar's real body fully engulfs the prior bullish body."""
    if not _valid(df, 2):
        return False
    try:
        prev, cur = df.iloc[-2], df.iloc[-1]
        prev_bull = float(prev["close"]) > float(prev["open"])
        cur_bear = float(cur["close"]) < float(cur["open"])
        if not (prev_bull and cur_bear):
            return False
        return (float(cur["open"]) >= float(prev["close"])
                and float(cur["close"]) <= float(prev["open"]))
    except Exception as e:
        logger.warning(f"bearish_engulfing failed: {e}")
        return False


def bullish_engulfing(df: pd.DataFrame) -> bool:
    """Current bullish bar's real body fully engulfs the prior bearish body."""
    if not _valid(df, 2):
        return False
    try:
        prev, cur = df.iloc[-2], df.iloc[-1]
        prev_bear = float(prev["close"]) < float(prev["open"])
        cur_bull = float(cur["close"]) > float(cur["open"])
        if not (prev_bear and cur_bull):
            return False
        return (float(cur["open"]) <= float(prev["close"])
                and float(cur["close"]) >= float(prev["open"]))
    except Exception as e:
        logger.warning(f"bullish_engulfing failed: {e}")
        return False


def _long_shadow(df, which: str, mult: float) -> bool:
    """Shared shadow test. ``which`` is 'upper' or 'lower'."""
    if not _valid(df, 1):
        return False
    try:
        cur = df.iloc[-1]
        o, h, l, c = (float(cur["open"]), float(cur["high"]),
                      float(cur["low"]), float(cur["close"]))
        body = abs(c - o)
        # Doji-like tiny body: treat a small floor so shadow detection still
        # works rather than dividing by ~zero.
        body_ref = max(body, (h - l) * 0.05, MIN_BODY_EPS)
        if which == "upper":
            upper = h - max(o, c)
            return upper >= body_ref * mult
        lower = min(o, c) - l
        return lower >= body_ref * mult
    except Exception as e:
        logger.warning(f"long_shadow({which}) failed: {e}")
        return False


def long_upper_shadow(df: pd.DataFrame, mult: float = SHADOW_MULT_DEFAULT) -> bool:
    return _long_shadow(df, "upper", mult)


def long_lower_shadow(df: pd.DataFrame, mult: float = SHADOW_MULT_DEFAULT) -> bool:
    return _long_shadow(df, "lower", mult)


def bearish_divergence(df: pd.DataFrame, window: int = DIVERGENCE_WINDOW) -> bool:
    """Higher price high but lower volume high vs. the preceding window."""
    if not _valid(df, window * 2):
        return False
    try:
        recent = df.iloc[-window:]
        prior = df.iloc[-(window * 2):-window]
        price_higher = float(recent["high"].max()) > float(prior["high"].max())
        vol_lower = float(recent["volume"].max()) < float(prior["volume"].max())
        return bool(price_higher and vol_lower)
    except Exception as e:
        logger.warning(f"bearish_divergence failed: {e}")
        return False


def bullish_divergence(df: pd.DataFrame, window: int = DIVERGENCE_WINDOW) -> bool:
    """Lower price low on shrinking volume (selling exhaustion)."""
    if not _valid(df, window * 2):
        return False
    try:
        recent = df.iloc[-window:]
        prior = df.iloc[-(window * 2):-window]
        price_lower = float(recent["low"].min()) < float(prior["low"].min())
        vol_lower = float(recent["volume"].max()) < float(prior["volume"].max())
        return bool(price_lower and vol_lower)
    except Exception as e:
        logger.warning(f"bullish_divergence failed: {e}")
        return False


# Dispatch table consumed by condition_checker. Each entry maps the LLM
# confirm ``type`` to (function, list of extra param names it reads).
DISPATCH = {
    "volume_surge": (volume_surge, ("volume_ratio",)),
    "retest": (retest, ("break_level",)),
    "bearish_engulfing": (bearish_engulfing, ()),
    "bullish_engulfing": (bullish_engulfing, ()),
    "long_upper_shadow": (long_upper_shadow, ("shadow_mult",)),
    "long_lower_shadow": (long_lower_shadow, ("shadow_mult",)),
    "bearish_divergence": (bearish_divergence, ()),
    "bullish_divergence": (bullish_divergence, ()),
}

# Directional safety: a confirm type that only makes sense one way. The checker
# rejects a bullish pattern attached to a SHORT plan (and vice versa).
BEARISH_TYPES = {"bearish_engulfing", "long_upper_shadow", "bearish_divergence"}
BULLISH_TYPES = {"bullish_engulfing", "long_lower_shadow", "bullish_divergence"}
