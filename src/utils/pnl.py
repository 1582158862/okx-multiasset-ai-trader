"""P&L tracking and attribution — compute last week's signal accuracy."""

from datetime import datetime

import pandas as pd

from src.utils.db import get_db_connection


def compute_weekly_pnl(
    last_report: dict | None,
    current_market_data: dict,
    current_report: dict,
) -> dict:
    """
    Compute the P&L for last week's signals based on current price data.

    Logic:
    - If last week's signal was LONG and price went UP → positive P&L
    - If last week's signal was SHORT and price went DOWN → positive P&L
    - If signal was HOLD → neutral (small negative, opportunity cost)
    - P&L is scaled by the recommended position percentage
    """
    if not last_report:
        return {
            "week": "",
            "btc_pnl": 0, "xau_pnl": 0, "total_pnl": 0,
            "btc_signal_given": None, "xau_signal_given": None,
            "btc_position_pct": 0, "xau_position_pct": 0,
            "btc_price_change": 0, "xau_price_change": 0,
            "btc_correct": None, "xau_correct": None, "is_correct": None,
            "btc_attribution": "首次报告无P&L",
            "xau_attribution": "首次报告无P&L",
            "reflection": "首次报告，待建立历史表现",
        }

    # Get price changes from current market data (current week close vs last week close)
    btc_df = current_market_data.get("btc", {}).get("daily")
    xau_df = current_market_data.get("xauusd", {}).get("daily")

    btc_pct_change = 0
    xau_pct_change = 0

    if btc_df is not None and not btc_df.empty and len(btc_df) >= 7:
        # Week-over-week change (~7 days)
        close_now = btc_df["close"].iloc[-1]
        close_old = btc_df["close"].iloc[-7] if len(btc_df) >= 7 else btc_df["close"].iloc[0]
        btc_pct_change = (close_now / close_old - 1) * 100 if close_old > 0 else 0

    if xau_df is not None and not xau_df.empty and len(xau_df) >= 7:
        close_now_x = xau_df["close"].iloc[-1]
        close_old_x = xau_df["close"].iloc[-7] if len(xau_df) >= 7 else xau_df["close"].iloc[0]
        xau_pct_change = (close_now_x / close_old_x - 1) * 100 if close_old_x > 0 else 0

    # Extract last week's signals
    btc_signal = last_report.get("btc_signal", "HOLD")
    xau_signal = last_report.get("xau_signal", "HOLD")
    btc_pos_pct = last_report.get("btc_position_pct", 0) or 0
    xau_pos_pct = last_report.get("xau_position_pct", 0) or 0

    # Compute P&L for each
    btc_pnl, btc_correct, btc_attrib = _single_pnl(
        btc_signal, btc_pos_pct, btc_pct_change, "BTC"
    )
    xau_pnl, xau_correct, xau_attrib = _single_pnl(
        xau_signal, xau_pos_pct, xau_pct_change, "XAU"
    )

    total_pnl = btc_pnl + xau_pnl

    # Reflection generation
    reflections = []
    if btc_correct is False:
        reflections.append(f"BTC做错了: {btc_signal}但价格{btc_pct_change:+.1f}%")
    if xau_correct is False:
        reflections.append(f"XAU做错了: {xau_signal}但价格{xau_pct_change:+.1f}%")
    if btc_correct and xau_correct is None:
        reflections.append("BTC正确，TA或宏观中有一个方向正确")
    if not reflections and (btc_correct is None):
        reflections.append("上周为首次报告，本次无对错判断")
    elif not reflections:
        reflections.append("上周信号方向正确" if (btc_correct or xau_correct) else "上周信号方向错误，需检视TA子策略表现")

    last_week = last_report.get("week", "")
    current_week = f"{datetime.now().strftime('%Y')}-W{pd.Timestamp.now().isocalendar()[1]}"

    return {
        "week": last_week,
        "evaluated_at": current_week,
        "btc_pnl": round(btc_pnl, 2),
        "xau_pnl": round(xau_pnl, 2),
        "total_pnl": round(total_pnl, 2),
        "grid_pnl": 0,  # placeholder, tracked via OKX positions
        "btc_signal_given": btc_signal,
        "xau_signal_given": xau_signal,
        "btc_position_pct": btc_pos_pct,
        "xau_position_pct": xau_pos_pct,
        "btc_price_change": round(btc_pct_change, 2),
        "xau_price_change": round(xau_pct_change, 2),
        "btc_correct": btc_correct,
        "xau_correct": xau_correct,
        "is_correct": btc_correct if btc_correct == xau_correct else (
            btc_correct if xau_correct is None else xau_correct
        ),
        "btc_attribution": btc_attrib,
        "xau_attribution": xau_attrib,
        "reflection": "；".join(reflections),
    }


def _single_pnl(signal: str, pos_pct: int, price_change_pct: float, symbol: str) -> tuple[float, bool | None, str]:
    """
    Compute P&L for a single asset.
    Returns (pnl_dollar, is_correct, attribution_text).
    """
    if signal == "HOLD" or pos_pct == 0:
        attribution = f"{symbol}上周观望，无盈亏"
        return 0, None, attribution

    # Determine if signal was correct
    if signal == "LONG":
        correct = price_change_pct > 0
        if correct:
            pnl = (price_change_pct / 100) * pos_pct  # rough dollar equivalent
            attribution = f"{symbol}: 做多正确，价格{price_change_pct:+.2f}%，仓位{pos_pct}%"
        else:
            pnl = (price_change_pct / 100) * pos_pct
            attribution = f"{symbol}: 做多错误，价格下跌{price_change_pct:.2f}%，仓位{pos_pct}%"
    elif signal == "SHORT":
        correct = price_change_pct < 0
        if correct:
            pnl = abs(price_change_pct / 100) * pos_pct
            attribution = f"{symbol}: 做空正确，价格下跌{abs(price_change_pct):.2f}%，仓位{pos_pct}%"
        else:
            pnl = -(price_change_pct / 100) * pos_pct
            attribution = f"{symbol}: 做空错误，价格上涨{price_change_pct:+.2f}%，仓位{pos_pct}%"
    else:
        return 0, None, f"{symbol}: 未知信号 {signal}"

    return round(pnl, 2), correct, attribution


def get_performance_summary() -> dict:
    """Get aggregate performance metrics from P&L history."""
    conn = get_db_connection()
    try:
        rows = conn.execute(
            "SELECT * FROM pnl_tracking ORDER BY week DESC LIMIT 12"
        ).fetchall()
    except Exception:
        conn.close()
        return {"available": False, "note": "P&L表不存在或无数据"}

    if not rows:
        conn.close()
        return {"available": False, "note": "暂无历史盈亏记录"}

    records = [dict(r) for r in rows]
    total_pnl = sum(r["total_pnl"] or 0 for r in records)
    correct_count = sum(1 for r in records if r.get("is_correct") == 1)
    total_with_result = sum(1 for r in records if r.get("is_correct") is not None)
    win_rate = correct_count / total_with_result if total_with_result > 0 else 0

    # Drawdown
    cumulative = 0
    max_drawdown = 0
    peak = 0
    for r in reversed(records):
        cumulative += r["total_pnl"] or 0
        if cumulative > peak:
            peak = cumulative
        dd = peak - cumulative
        if dd > max_drawdown:
            max_drawdown = dd

    conn.close()

    return {
        "available": True,
        "total_weeks": len(records),
        "cumulative_pnl": round(total_pnl, 2),
        "win_rate": round(win_rate, 2),
        "correct_count": correct_count,
        "total_count": total_with_result,
        "max_drawdown": round(max_drawdown, 2),
        "recent_records": records[:5],  # most recent first
    }
