"""Read trade_history.json and return summary stats + recent records.

Used by weekly report generator to show closed-position performance.
"""
import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
HISTORY_PATH = DATA_DIR / "trade_history.json"


def load_history() -> list[dict]:
    if not HISTORY_PATH.exists():
        return []
    try:
        return json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


def summary_stats() -> dict:
    """Aggregate closed-position stats."""
    records = load_history()
    closed = [r for r in records if r.get("exit_type") in ("stop_loss", "take_profit")]
    if not closed:
        return {"total": 0, "wins": 0, "losses": 0, "win_rate": 0.0,
                "total_pnl_usd": 0.0, "avg_pnl_pct": 0.0}

    wins = [r for r in closed if r.get("pnl_usd", 0) > 0]
    losses = [r for r in closed if r.get("pnl_usd", 0) <= 0]
    total_pnl = sum(r.get("pnl_usd", 0) for r in closed)
    avg_pct = sum(r.get("pnl_pct", 0) for r in closed) / len(closed)

    return {
        "total": len(closed),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": round(len(wins) / len(closed) * 100, 1),
        "total_pnl_usd": round(total_pnl, 2),
        "avg_pnl_pct": round(avg_pct, 2),
    }


def recent_records(n: int = 10) -> list[dict]:
    """Get the N most recent closed-position records."""
    records = load_history()
    closed = [r for r in records if r.get("exit_type") in ("stop_loss", "take_profit")]
    # Sort by exit_time descending
    closed.sort(key=lambda r: r.get("exit_time", ""), reverse=True)
    return closed[:n]
