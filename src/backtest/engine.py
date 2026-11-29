"""Backtest engine (placeholder for future development).

Current focus is signal generation for manual trading.
Backtest will be used to validate strategy historically.
"""


def run_backtest(signals: list[dict], historical_data: dict) -> dict:
    """Placeholder: run backtest against hypothetical signals."""
    return {
        "status": "not_implemented",
        "message": "Backtest engine needs historical data and strategy parameters",
    }


def record_manual_trade(
    week: str,
    symbol: str,
    side: str,
    entry_price: float,
    exit_price: float | None = None,
    pnl: float | None = None,
    notes: str = "",
):
    """Record a manual trade to the database for tracking."""
    from src.utils.db import get_db_connection

    conn = get_db_connection()
    conn.execute(
        """
        INSERT INTO trade_logs (week, symbol, side, entry_price, exit_price, pnl, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (week, symbol, side, entry_price, exit_price, pnl, notes),
    )
    pnl_pct = (
        ((exit_price - entry_price) / entry_price * 100)
        if exit_price and entry_price
        else None
    )
    conn.execute(
        "UPDATE trade_logs SET pnl_pct = ? WHERE id = last_insert_rowid()",
        (pnl_pct,),
    )
    conn.commit()
    conn.close()
