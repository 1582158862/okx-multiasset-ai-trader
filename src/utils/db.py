"""SQLite database utilities."""

import sqlite3
from pathlib import Path

from src.utils.config import get_settings


def _migrate_db(conn: sqlite3.Connection):
    """Add new columns to existing tables if they don't exist."""
    cursor = conn.execute("PRAGMA table_info(weekly_reports)")
    existing_cols = set(r["name"] for r in cursor.fetchall())

    if "grid_enabled" not in existing_cols:
        conn.execute("ALTER TABLE weekly_reports ADD COLUMN grid_enabled INTEGER DEFAULT 0")
    if "grid_params" not in existing_cols:
        conn.execute("ALTER TABLE weekly_reports ADD COLUMN grid_params TEXT")

    try:
        cursor2 = conn.execute("PRAGMA table_info(pnl_tracking)")
        pnl_cols = set(r["name"] for r in cursor2.fetchall())
    except Exception:
        return
    if "grid_pnl" not in pnl_cols:
        conn.execute("ALTER TABLE pnl_tracking ADD COLUMN grid_pnl REAL DEFAULT 0")
    if "grid_enabled" not in pnl_cols:
        conn.execute("ALTER TABLE pnl_tracking ADD COLUMN grid_enabled INTEGER DEFAULT 0")

    try:
        cursor3 = conn.execute("PRAGMA table_info(weekly_reports)")
        wr_cols = set(r["name"] for r in cursor3.fetchall())
    except Exception:
        return
    if "volatility_regime" not in wr_cols:
        conn.execute("ALTER TABLE weekly_reports ADD COLUMN volatility_regime TEXT")
    if "vix_proxy" not in wr_cols:
        conn.execute("ALTER TABLE weekly_reports ADD COLUMN vix_proxy REAL")
    if "btc_grid" not in wr_cols:
        conn.execute("ALTER TABLE weekly_reports ADD COLUMN btc_grid TEXT")
    if "xau_grid" not in wr_cols:
        conn.execute("ALTER TABLE weekly_reports ADD COLUMN xau_grid TEXT")
    if "ta_macro_split" not in wr_cols:
        conn.execute("ALTER TABLE weekly_reports ADD COLUMN ta_macro_split TEXT")
    if "btc_ta_details" not in wr_cols:
        conn.execute("ALTER TABLE weekly_reports ADD COLUMN btc_ta_details TEXT")
    if "xau_ta_details" not in wr_cols:
        conn.execute("ALTER TABLE weekly_reports ADD COLUMN xau_ta_details TEXT")
    if "btc_fusion_details" not in wr_cols:
        conn.execute("ALTER TABLE weekly_reports ADD COLUMN btc_fusion_details TEXT")
    if "xau_fusion_details" not in wr_cols:
        conn.execute("ALTER TABLE weekly_reports ADD COLUMN xau_fusion_details TEXT")
    if "fed_signal" not in wr_cols:
        conn.execute("ALTER TABLE weekly_reports ADD COLUMN fed_signal TEXT")
    if "fed_confidence" not in wr_cols:
        conn.execute("ALTER TABLE weekly_reports ADD COLUMN fed_confidence INTEGER")
    if "news_analysis" not in wr_cols:
        conn.execute("ALTER TABLE weekly_reports ADD COLUMN news_analysis TEXT")


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS weekly_reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    week TEXT NOT NULL UNIQUE,
    analysis_date TEXT NOT NULL,
    btc_signal TEXT,
    btc_confidence INTEGER,
    btc_position_pct INTEGER,
    btc_stop_loss REAL,
    btc_reasoning TEXT,
    xau_signal TEXT,
    xau_confidence INTEGER,
    xau_position_pct INTEGER,
    xau_stop_loss REAL,
    xau_reasoning TEXT,
    last_week_btc_signal TEXT,
    last_week_status TEXT,
    macro_summary TEXT,
    ta_summary TEXT,
    notes TEXT,
    grid_enabled INTEGER DEFAULT 0,
    grid_params TEXT
);

CREATE TABLE IF NOT EXISTS position_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    week TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    account_balance REAL,
    btc_position REAL,
    btc_unrealized_pnl REAL,
    xau_position REAL,
    xau_unrealized_pnl REAL
);

CREATE TABLE IF NOT EXISTS trade_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    week TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    entry_price REAL,
    exit_price REAL,
    pnl REAL,
    pnl_pct REAL,
    notes TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS pnl_tracking (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    week TEXT NOT NULL UNIQUE,
    btc_pnl REAL,
    xau_pnl REAL,
    total_pnl REAL,
    btc_signal_given TEXT,
    xau_signal_given TEXT,
    btc_position_pct INTEGER,
    xau_position_pct INTEGER,
    btc_price_change REAL,
    xau_price_change REAL,
    btc_correct INTEGER,
    xau_correct INTEGER,
    is_correct INTEGER,
    btc_attribution TEXT,
    xau_attribution TEXT,
    reflection TEXT,
    grid_pnl REAL DEFAULT 0,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS agent_accuracy (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    week TEXT NOT NULL,
    agent_name TEXT NOT NULL,
    signal TEXT,
    actual_direction TEXT,
    is_correct INTEGER,
    confidence INTEGER,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
"""


def get_db_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """Get a database connection with Row factory."""
    if db_path is None:
        db_path = get_settings().db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initialize database with schema + migrations."""
    conn = get_db_connection()
    conn.executescript(SCHEMA_SQL)
    _migrate_db(conn)
    conn.commit()
    conn.close()


def save_weekly_report(report: dict):
    """Save a weekly report to database."""
    conn = get_db_connection()
    _migrate_db(conn)
    import json
    btc_grid = report.get("btc", {}).get("grid_recommendation", {})
    xau_grid = report.get("xauusd", {}).get("grid_recommendation", {})
    grid_enabled = 1 if (btc_grid.get("enabled") or xau_grid.get("enabled")) else 0
    grid_params = json.dumps({"btc": btc_grid, "xau": xau_grid})

    # Regime info
    risk = report.get("risk_assessment", {})
    volatility_regime = risk.get("volatility_regime", "")
    vix_proxy = risk.get("vix_proxy", 0)

    # Weight split summary
    fusion_btc = report.get("btc", {}).get("fusion_details", {})
    ta_macro_split = {
        "ta_weight": fusion_btc.get("ta_weight", 0),
        "macro_weight": fusion_btc.get("macro_weight", 0),
        "fed_weight": fusion_btc.get("fed_weight", 0),
    }

    # Serialize detail fields for persistence
    btc_ta_details = report.get("btc", {}).get("ta_details", [])
    xau_ta_details = report.get("xauusd", {}).get("ta_details", [])
    btc_fusion_details = report.get("btc", {}).get("fusion_details", {})
    xau_fusion_details = report.get("xauusd", {}).get("fusion_details", {})
    news_analysis = report.get("news_analysis")

    conn.execute(
        """
        INSERT OR REPLACE INTO weekly_reports
        (week, analysis_date, btc_signal, btc_confidence, btc_position_pct,
         btc_stop_loss, btc_reasoning, xau_signal, xau_confidence,
         xau_position_pct, xau_stop_loss, xau_reasoning,
         last_week_btc_signal, last_week_status, macro_summary, ta_summary, notes,
         grid_enabled, grid_params, volatility_regime, vix_proxy, btc_grid, xau_grid, ta_macro_split,
         btc_ta_details, xau_ta_details, btc_fusion_details, xau_fusion_details,
         fed_signal, fed_confidence, news_analysis)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            report["week"],
            report["analysis_date"],
            report.get("btc", {}).get("signal"),
            report.get("btc", {}).get("confidence"),
            report.get("btc", {}).get("position_pct"),
            report.get("btc", {}).get("stop_loss"),
            report.get("btc", {}).get("reasoning"),
            report.get("xauusd", {}).get("signal"),
            report.get("xauusd", {}).get("confidence"),
            report.get("xauusd", {}).get("position_pct"),
            report.get("xauusd", {}).get("stop_loss"),
            report.get("xauusd", {}).get("reasoning"),
            report.get("last_week", {}).get("btc_signal"),
            report.get("last_week", {}).get("status"),
            report.get("macro_summary"),
            report.get("ta_summary"),
            report.get("notes"),
            grid_enabled,
            grid_params,
            volatility_regime,
            vix_proxy,
            json.dumps(btc_grid) if btc_grid.get("enabled") else None,
            json.dumps(xau_grid) if xau_grid.get("enabled") else None,
            json.dumps(ta_macro_split),
            json.dumps(btc_ta_details) if btc_ta_details else None,
            json.dumps(xau_ta_details) if xau_ta_details else None,
            json.dumps(btc_fusion_details) if btc_fusion_details else None,
            json.dumps(xau_fusion_details) if xau_fusion_details else None,
            report.get("fed_signal"),
            report.get("fed_confidence"),
            json.dumps(news_analysis) if news_analysis else None,
        ),
    )
    conn.commit()
    conn.close()


def save_position_history(position: dict):
    """Save position history to database."""
    conn = get_db_connection()
    conn.execute(
        """
        INSERT INTO position_history
        (week, timestamp, account_balance, btc_position, btc_unrealized_pnl,
         xau_position, xau_unrealized_pnl)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            position["week"],
            position["timestamp"],
            position.get("account_balance"),
            position.get("btc_position"),
            position.get("btc_unrealized_pnl"),
            position.get("xau_position"),
            position.get("xau_unrealized_pnl"),
        ),
    )
    conn.commit()
    conn.close()


def save_pnl_record(pnl: dict):
    """Save P&L record for a week."""
    conn = get_db_connection()
    conn.execute(
        """INSERT OR REPLACE INTO pnl_tracking
        (week, btc_pnl, xau_pnl, total_pnl, btc_signal_given, xau_signal_given,
         btc_position_pct, xau_position_pct, btc_price_change, xau_price_change,
         btc_correct, xau_correct, is_correct, btc_attribution, xau_attribution, reflection)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            pnl["week"],
            pnl.get("btc_pnl"),
            pnl.get("xau_pnl"),
            pnl.get("total_pnl"),
            pnl.get("btc_signal_given"),
            pnl.get("xau_signal_given"),
            pnl.get("btc_position_pct"),
            pnl.get("xau_position_pct"),
            pnl.get("btc_price_change"),
            pnl.get("xau_price_change"),
            1 if pnl.get("btc_correct") else 0,
            1 if pnl.get("xau_correct") else 0,
            1 if pnl.get("is_correct") else 0,
            pnl.get("btc_attribution", ""),
            pnl.get("xau_attribution", ""),
            pnl.get("reflection", ""),
        ),
    )
    conn.commit()
    conn.close()


def get_pnl_history(limit: int = 8) -> list[dict]:
    """Get recent P&L records."""
    conn = get_db_connection()
    rows = conn.execute(
        "SELECT * FROM pnl_tracking ORDER BY week DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_last_report() -> dict | None:
    """Get the most recent weekly report with detail fields reconstructed."""
    import json
    conn = get_db_connection()
    row = conn.execute(
        "SELECT * FROM weekly_reports ORDER BY week DESC LIMIT 1"
    ).fetchone()
    conn.close()
    if row is None:
        return None
    report = dict(row)

    # 反序列化明细字段，拼接成与 portfolio_agent 输出一致的结构
    # 这样 _record_accuracy_for_weight_adjustment 可以直接使用
    btc_ta = None
    xau_ta = None
    btc_fusion = None
    xau_fusion = None
    news = None

    if report.get("btc_ta_details"):
        try:
            btc_ta = json.loads(report["btc_ta_details"])
        except (json.JSONDecodeError, TypeError):
            btc_ta = None
    if report.get("xau_ta_details"):
        try:
            xau_ta = json.loads(report["xau_ta_details"])
        except (json.JSONDecodeError, TypeError):
            xau_ta = None
    if report.get("btc_fusion_details"):
        try:
            btc_fusion = json.loads(report["btc_fusion_details"])
        except (json.JSONDecodeError, TypeError):
            btc_fusion = None
    if report.get("xau_fusion_details"):
        try:
            xau_fusion = json.loads(report["xau_fusion_details"])
        except (json.JSONDecodeError, TypeError):
            xau_fusion = None
    if report.get("news_analysis"):
        try:
            news = json.loads(report["news_analysis"])
        except (json.JSONDecodeError, TypeError):
            news = None

    # 拼接成与 portfolio_agent 输出一致的嵌套结构
    # _record_accuracy_for_weight_adjustment 使用方式：
    #   last_report.get("btc", {}).get("ta_details", [])
    #   last_report.get("xauusd", {}).get("ta_details", [])
    #   last_report.get("fusion_btc_details", {})
    #   last_report.get("fed_signal")
    #   last_report.get("news_analysis")
    report["btc"] = {
        "ta_details": btc_ta or [],
    }
    report["xauusd"] = {
        "ta_details": xau_ta or [],
    }
    if btc_fusion:
        report["fusion_btc_details"] = btc_fusion
    if xau_fusion:
        report["fusion_xau_details"] = xau_fusion
    if news:
        report["news_analysis"] = news

    return report
