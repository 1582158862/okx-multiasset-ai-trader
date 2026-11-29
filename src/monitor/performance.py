"""Live-trading performance metrics for the dashboard.

All metrics are computed ONLY from live trades. The live era starts at the
first live order (XAUUSDT, 2026-11-20); every position closed before that
timestamp is demo/test data and is excluded.

Source of truth for settled trades: OKX `privateGetAccountPositionsHistory`
(one record per closed position, with realizedPnl in USDT and pnlRatio as the
per-trade return on margin). Open-position unrealised P&L is added on top so
that "total P&L" = every settled live trade + current floating P&L.
"""
from __future__ import annotations

import math
import threading
import time
from datetime import datetime

from src.data import okx_trader as T
import json
import os

# First live trade: 2026-11-20 00:00 local time. Anything before is test/demo.
LIVE_START_TS = datetime(2026, 11, 20, 0, 0, 0).timestamp()

# Manually-closed erroneous positions are excluded from performance stats.
# Keyed by OKX update timestamp (uTime, ms) of the close record: a single
# position id can carry multiple partial-close rows (earlier normal closes vs.
# the manual one), so posId alone cannot distinguish them. Persisted across runs.
_MANUAL_EXCLUDE_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data", "manual_excluded_positions.json")


def _load_excluded_close_ts() -> set[str]:
    try:
        with open(_MANUAL_EXCLUDE_FILE, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return set(str(x) for x in payload.get("close_utime_ms", []))
    except Exception:
        return set()


def exclude_positions_from_stats(close_utime_ms: list[str], reason: str = "") -> None:
    """Persist manually-closed record timestamps so performance stats skip them."""
    existing = _load_excluded_close_ts()
    existing.update(str(x) for x in close_utime_ms if x)
    os.makedirs(os.path.dirname(_MANUAL_EXCLUDE_FILE), exist_ok=True)
    with open(_MANUAL_EXCLUDE_FILE, "w", encoding="utf-8") as f:
        json.dump({"close_utime_ms": sorted(existing), "reason": reason,
                   "updated_at": datetime.now().isoformat()}, f,
                  ensure_ascii=False, indent=2)

_CACHE_TTL = 60.0
_cache_lock = threading.Lock()
_cache: dict = {"ts": 0.0, "data": None}


def _fetch_live_closed_trades() -> list[dict]:
    """Return closed positions since LIVE_START_TS, oldest first."""
    ex = T.get_trade_exchange()
    T.ensure_markets(ex)
    excluded = _load_excluded_close_ts()
    resp = ex.privateGetAccountPositionsHistory({"instType": "SWAP", "limit": "100"})
    trades = []
    for p in resp.get("data", []):
        close_ms = int(p.get("uTime") or p.get("cTime") or 0)
        close_ts = close_ms / 1000
        if close_ts < LIVE_START_TS:
            continue
        # Skip manually-closed erroneous positions (excluded by close uTime).
        if str(close_ms) in excluded:
            continue
        # Only real closed positions (must have an average close price).
        if not p.get("closeAvgPx"):
            continue
        try:
            realized = float(p.get("realizedPnl", 0) or 0)
        except (TypeError, ValueError):
            realized = 0.0
        try:
            ratio = float(p.get("pnlRatio", 0) or 0)
        except (TypeError, ValueError):
            ratio = 0.0
        trades.append({
            "inst_id": p.get("instId", ""),
            "close_ts": close_ts,
            "realized_pnl": realized,
            "pnl_ratio": ratio,
            "type": p.get("type", ""),
        })
    trades.sort(key=lambda x: x["close_ts"])
    return trades


def _max_drawdown(equity_points: list[float]) -> float:
    """Largest peak-to-trough decline (USDT) over a cumulative P&L curve."""
    if not equity_points:
        return 0.0
    peak = equity_points[0]
    max_dd = 0.0
    for v in equity_points:
        peak = max(peak, v)
        max_dd = min(max_dd, v - peak)  # negative number
    return max_dd


def get_performance(unrealized_pnl: float = 0.0) -> dict:
    """Aggregate live performance metrics. Cached for _CACHE_TTL seconds.

    unrealized_pnl: current floating P&L across open positions (USDT).
    """
    with _cache_lock:
        if _cache["data"] is not None and (time.time() - _cache["ts"]) < _CACHE_TTL:
            base = dict(_cache["data"])
        else:
            try:
                trades = _fetch_live_closed_trades()
            except Exception as e:  # network/API failure: degrade gracefully
                from src.utils.config import get_settings  # noqa: F401
                import logging
                logging.getLogger("okx-multiasset-ai-trader.dashboard").error(
                    f"performance history fetch failed: {e}")
                trades = []

            realized = [t["realized_pnl"] for t in trades]
            wins = [x for x in realized if x > 0]
            losses = [x for x in realized if x < 0]
            n = len(realized)
            n_win = len(wins)
            n_loss = len(losses)

            total_realized = sum(realized)
            win_rate = (n_win / n * 100.0) if n else 0.0

            # Profit/loss ratio = avg win / avg loss (magnitude).
            avg_win = (sum(wins) / n_win) if n_win else 0.0
            avg_loss = (sum(losses) / n_loss) if n_loss else 0.0
            pl_ratio = (avg_win / abs(avg_loss)) if avg_loss < 0 else (
                float("inf") if avg_win > 0 else 0.0)

            # Max drawdown over the cumulative realized-P&L equity curve.
            curve: list[float] = []
            running = 0.0
            for x in realized:
                running += x
                curve.append(running)
            max_dd = _max_drawdown(curve)

            # Sharpe ratio on per-trade returns (pnlRatio), per-trade frequency.
            ratios = [t["pnl_ratio"] for t in trades]
            sharpe = 0.0
            if len(ratios) >= 2:
                mean_r = sum(ratios) / len(ratios)
                var_r = sum((r - mean_r) ** 2 for r in ratios) / (len(ratios) - 1)
                std_r = math.sqrt(var_r)
                if std_r > 0:
                    sharpe = mean_r / std_r  # rf=0; trade-level, not annualised

            # Daily P&L: settled trades from local 00:00 today.
            today_start = datetime.now().replace(
                hour=0, minute=0, second=0, microsecond=0).timestamp()
            daily_realized = sum(
                t["realized_pnl"] for t in trades if t["close_ts"] >= today_start)

            base = {
                "closed_trades": n,
                "win_trades": n_win,
                "loss_trades": n_loss,
                "total_realized_pnl": round(total_realized, 4),
                "win_rate": round(win_rate, 1),
                "profit_loss_ratio": round(pl_ratio, 2) if math.isfinite(pl_ratio) else None,
                "max_drawdown": round(max_dd, 4),
                "daily_realized_pnl": round(daily_realized, 4),
                "sharpe": round(sharpe, 2),
                "live_start": datetime.fromtimestamp(LIVE_START_TS).strftime("%Y-%m-%d"),
            }
            _cache["data"] = dict(base)
            _cache["ts"] = time.time()

    # Add the live, non-cached floating component.
    base["unrealized_pnl"] = round(unrealized_pnl, 4)
    base["total_pnl"] = round(base["total_realized_pnl"] + unrealized_pnl, 4)
    base["daily_pnl"] = round(base["daily_realized_pnl"] + unrealized_pnl, 4)
    return base
