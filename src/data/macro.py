"""Macroeconomic data via FRED API — v2.0 simplified for TradFi multi-asset.

Focus: VIX, SPY, DXY, US10Y — the 4 indicators that matter for cross-asset trading.
"""

import pandas as pd
from fredapi import Fred

from src.utils.config import get_settings

# v2.0: simplified to 4 core indicators
SERIES_MAP = {
    "vix": "VIXCLS",           # CBOE VIX — fear gauge
    "dxy": "DTWEXBGS",         # Trade-Weighted USD Index (Broad)
    "treasury_10y": "DGS10",   # 10-Year Treasury yield
    "treasury_2y": "DGS2",     # 2-Year Treasury yield (for spread)
    "fed_funds": "FEDFUNDS",   # Federal Funds Rate (kept for Fed Agent)
}


def get_fred() -> Fred:
    """Initialize FRED API client."""
    return Fred(api_key=get_settings().fred_api_key)


def fetch_macro_data() -> dict:
    """Fetch core macro indicators for v2.0.

    Returns:
        {indicator_name: {"code": ..., "series": pd.Series, "current": float, "available": bool}}
    """
    fred = get_fred()
    data = {}
    for name, code in SERIES_MAP.items():
        try:
            s = fred.get_series(code)
            s = s.dropna().iloc[-120:]
            data[name] = {
                "code": code,
                "series": s,
                "current": s.iloc[-1] if len(s) > 0 else None,
                "available": len(s) > 1,
            }
        except Exception:
            data[name] = None
    return data


def _yoy(series: pd.Series, periods: int = 12) -> float | None:
    """Year-over-year % change."""
    if len(series) <= periods:
        return None
    cur = series.iloc[-1]
    prev = series.iloc[-periods]
    if prev == 0:
        return None
    return (cur / prev - 1) * 100


def _trend(series: pd.Series, window: int = 20) -> tuple[float, str]:
    """Current vs moving average, returns (pct_change, direction)."""
    if len(series) < window:
        w = min(3, len(series))
    else:
        w = window
    ma = series.iloc[-w:].mean()
    if ma == 0:
        return 0, "neutral"
    pct = (series.iloc[-1] - ma) / ma * 100
    if pct > 1:
        return pct, "rising"
    elif pct < -1:
        return pct, "falling"
    return pct, "stable"


def assess_vix(macro: dict) -> dict | None:
    """VIX: 20-25 caution, 25-30 fear, >30 extreme fear, <15 complacency."""
    vix = macro.get("vix")
    if not vix or not vix.get("available"):
        return None

    s = vix["series"]
    if s is None or len(s) == 0:
        # Fallback to current value if no series
        val = vix.get("current", 15)
        if val is None:
            return None
        ma30 = val
    else:
        val = s.iloc[-1]
        ma30 = s.iloc[-30:].mean() if len(s) >= 30 else val

    if val > 30:
        regime, impact = "extreme_fear", -2
    elif val > 25:
        regime, impact = "high_fear", -1
    elif val > 20:
        regime, impact = "elevated", 0
    elif val > 15:
        regime, impact = "normal", 1
    else:
        regime, impact = "complacency", 1

    return {
        "indicator": "VIX",
        "current": round(val, 1),
        "ma30": round(ma30, 1),
        "regime": regime,
        "impact": impact,
        "reasoning": f"VIX={val:.1f} (30d MA={ma30:.1f}), {regime}",
    }


def assess_dxy(macro: dict) -> dict | None:
    """DXY: strong dollar = headwind for risk assets, tailwind for gold."""
    dxy = macro.get("dxy")
    if not dxy or not dxy.get("available"):
        return None

    s = dxy["series"]
    if s is None or len(s) == 0:
        val = dxy.get("current", 100)
        if val is None:
            return None
        ma20 = val
    else:
        val = s.iloc[-1]
        ma20 = s.iloc[-20:].mean() if len(s) >= 20 else val
    chg = (val / ma20 - 1) * 100 if ma20 > 0 else 0

    if chg > 2:
        regime, impact = "strong_usd", -1
    elif chg < -2:
        regime, impact = "weak_usd", 1
    else:
        regime, impact = "stable", 0

    return {
        "indicator": "DXY",
        "current": round(val, 2),
        "ma20": round(ma20, 2),
        "change_pct": round(chg, 1),
        "regime": regime,
        "impact": impact,
        "reasoning": f"DXY={val:.2f} (vs 20d MA {chg:+.1f}%), {regime}",
    }


def assess_treasury_curve(macro: dict) -> dict | None:
    """10Y-2Y spread: inverted = recession signal, steepening = growth."""
    t10y = macro.get("treasury_10y")
    t2y = macro.get("treasury_2y")
    if not t10y or not t2y or not t10y.get("available") or not t2y.get("available"):
        return None

    spread = t10y["current"] - t2y["current"]

    if spread < -0.5:
        regime, impact = "deep_inversion", -2
    elif spread < 0:
        regime, impact = "inverted", -1
    elif spread < 0.5:
        regime, impact = "flattening", 0
    else:
        regime, impact = "normal", 1

    return {
        "indicator": "10Y-2Y Spread",
        "current": round(spread * 100, 0),
        "unit": "bp",
        "regime": regime,
        "impact": impact,
        "reasoning": f"10Y={t10y['current']:.2f}% - 2Y={t2y['current']:.2f}% = {spread*100:.0f}bp, {regime}",
    }


def assess_fed_funds(macro: dict) -> dict | None:
    """Fed Funds rate: direction and level."""
    ff = macro.get("fed_funds")
    if not ff or not ff.get("available"):
        return None

    s = ff["series"]
    if s is None or len(s) == 0:
        rate = ff.get("current", 5.0)
        if rate is None:
            return None
        delta = 0
    else:
        rate = s.iloc[-1]
        rate_6m = s.iloc[-6] if len(s) >= 6 else rate
        delta = rate - rate_6m

    if delta > 0.25:
        regime, impact = "hiking", -1
    elif delta < -0.25:
        regime, impact = "cutting", 1
    else:
        regime, impact = "pause", 0

    return {
        "indicator": "Fed Funds Rate",
        "current": round(rate, 2),
        "delta_6m": round(delta, 2),
        "regime": regime,
        "impact": impact,
        "reasoning": f"Rate={rate:.2f}%, 6m change={delta:+.2f}%, {regime}",
    }


def run_macro_assessment(macro_data: dict) -> tuple:
    """Run simplified macro assessment across 4 indicators.

    Returns:
        (overall_impact: int, summary_text: str, details: list[dict])
        impact range: -8 to +8, where positive = risk-on, negative = risk-off
    """
    details = []
    total_impact = 0

    for assess_fn in [assess_vix, assess_dxy, assess_treasury_curve, assess_fed_funds]:
        result = assess_fn(macro_data)
        if result:
            details.append(result)
            total_impact += result.get("impact", 0)

    # Build summary
    if total_impact >= 3:
        bias = "RISK_ON"
    elif total_impact <= -3:
        bias = "RISK_OFF"
    else:
        bias = "NEUTRAL"

    summary = f"宏观偏向: {bias} (得分={total_impact}), " + ", ".join(
        f"{d['indicator']}={d['regime']}" for d in details
    )

    return total_impact, bias, summary, details