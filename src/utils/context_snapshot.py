"""Context Snapshot — generates weekly snapshot of weights, accuracy, and market regime.

Outputs:
- data/context_snapshot.json — full state for system recovery/analysis
- Includes: current weights, top/bottom performers, regime history, grid status
"""

import json
import sqlite3
from datetime import datetime
from pathlib import Path

from src.utils.config import get_settings
from src.utils.weight_adjuster import get_weight_adjuster, INITIAL_CONFIG


def generate_snapshot(output_path: Path | None = None) -> dict:
    """Generate a complete context snapshot of the system state."""
    settings = get_settings()
    snapshot_path = output_path or (settings.db_path.parent / "context_snapshot.json")
    db_path = settings.db_path

    weight_adjuster = get_weight_adjuster()

    # 1. Current weights
    ta_split, mac_split = weight_adjuster.get_ta_macro_split()
    fed_weight = weight_adjuster.get_fed_weight()
    news_factor = weight_adjuster.get_news_weight_factor()

    current_weights = {
        "ta_weights": {k: round(v, 2) for k, v in
                       weight_adjuster.weights["ta_weights"].items()},
        "macro_weights": {k: round(v, 2) for k, v in
                          weight_adjuster.weights["macro_weights"].items()
                          if abs(v - 1.0) > 0.05},
        "ta_macro_split": {
            "ta": round(ta_split, 3),
            "macro": round(mac_split, 3),
        },
        "fed_weight": round(fed_weight, 3),
        "news_weight_factor": round(news_factor, 3),
        "active_fusion_formula": f"fused = TA×{ta_split * (1 - fed_weight):.3f} + Macro×{mac_split * (1 - fed_weight):.3f} + Fed×{fed_weight:.3f}",
    }

    # 2. Accuracy summary (last 8 weeks)
    accuracy_summary = _get_accuracy_summary(db_path)

    # 3. Recent performance (pnl_tracking)
    recent_pnl = _get_recent_pnl(db_path)

    # 4. Weight history (last 5 snapshots)
    weight_history = _get_weight_history(db_path)

    # 5. Regime history (from recent reports)
    regime_history = _get_regime_history(db_path)

    # 6. Grid tracking (enabled/rejected history)
    grid_history = _get_grid_history(db_path)

    snapshot = {
        "generated_at": datetime.now().isoformat(),
        "version": "1.1",
        "current_weights": current_weights,
        "accuracy_summary": accuracy_summary,
        "recent_pnl": recent_pnl,
        "weight_history": weight_history,
        "regime_history": regime_history,
        "grid_history": grid_history,
    }

    # Persist to JSON
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    with open(snapshot_path, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, ensure_ascii=False, indent=2)

    return snapshot


def _get_accuracy_summary(db_path: Path) -> dict:
    """Get strategy accuracy summary from strategy_accuracy table."""
    try:
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row

        rows = conn.execute("""
            SELECT strategy_type, strategy_name,
                   COUNT(*) as total_weeks,
                   SUM(CASE WHEN is_correct = 1 THEN 1 ELSE 0 END) as correct,
                   MAX(win_streak) as best_win_streak,
                   MAX(loss_streak) as worst_loss_streak
            FROM strategy_accuracy
            GROUP BY strategy_type, strategy_name
            ORDER BY strategy_type, strategy_name
        """).fetchall()

        result = {
            "ta_strategies": [],
            "macro_indicators": [],
            "news": [],
            "fed": [],
        }
        for row in rows:
            entry = {
                "name": row["strategy_name"],
                "weeks": row["total_weeks"],
                "correct": row["correct"],
                "accuracy": round(row["correct"] / max(row["total_weeks"], 1), 2),
                "best_win_streak": row["best_win_streak"],
                "worst_loss_streak": row["worst_loss_streak"],
            }
            if row["strategy_type"] == "ta":
                result["ta_strategies"].append(entry)
            elif row["strategy_type"] == "macro":
                result["macro_indicators"].append(entry)
            elif row["strategy_type"] == "news":
                result["news"].append(entry)
            elif row["strategy_type"] == "fed":
                result["fed"].append(entry)

        # Overall accuracy
        overall = conn.execute("""
            SELECT COUNT(*) as total, SUM(CASE WHEN is_correct = 1 THEN 1 ELSE 0 END) as correct
            FROM strategy_accuracy
        """).fetchone()

        result["overall"] = {
            "total": overall["total"],
            "correct": overall["correct"],
            "accuracy": round(overall["correct"] / max(overall["total"], 1), 2),
        }

        conn.close()
        return result
    except Exception:
        return {"error": "No accuracy data available yet"}


def _get_recent_pnl(db_path: Path, limit: int = 8) -> dict:
    """Get recent P&L records."""
    try:
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM pnl_tracking ORDER BY week DESC LIMIT ?", (limit,)
        ).fetchall()
        conn.close()

        records = []
        for row in rows:
            records.append({
                "week": row["week"],
                "btc_signal": row.get("btc_signal_given", ""),
                "xau_signal": row.get("xau_signal_given", ""),
                "btc_pnl": row["btc_pnl"],
                "xau_pnl": row["xau_pnl"],
                "total_pnl": row["total_pnl"],
                "btc_correct": row.get("btc_correct"),
                "xau_correct": row.get("xau_correct"),
            })

        total_pnl = sum(r["total_pnl"] or 0 for r in records)
        return {"weeks": len(records), "cumulative_pnl": round(total_pnl, 2), "records": records}
    except Exception:
        return {"error": "No P&L data available yet"}


def _get_weight_history(db_path: Path, limit: int = 5) -> list:
    """Get recent weight snapshots."""
    try:
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT week, ta_weights, macro_weights, fed_weight, news_weight, "
            "ta_macro_fed_split, performance_summary "
            "FROM weight_history ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        conn.close()

        result = []
        for row in rows:
            result.append({
                "week": row["week"],
                "ta_weights": json.loads(row["ta_weights"]) if row["ta_weights"] else {},
                "macro_weights": {k: v for k, v in
                                  json.loads(row["macro_weights"]).items()
                                  if abs(v - 1.0) > 0.05} if row["macro_weights"] else {},
                "fed_weight": row["fed_weight"],
                "ta_macro_split": json.loads(row["ta_macro_fed_split"]).get("ta_macro_split", {})
                if row["ta_macro_fed_split"] else {},
            })
        return result
    except Exception:
        return []


def _get_regime_history(db_path: Path, limit: int = 8) -> list:
    """Extract volatility regime from weekly_reports table."""
    try:
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        # Use grid_params JSON which is always available as fallback for regime info
        rows = conn.execute(
            "SELECT week, analysis_date, volatility_regime, vix_proxy, grid_params "
            "FROM weekly_reports ORDER BY week DESC LIMIT ?", (limit,)
        ).fetchall()
        conn.close()
        result = []
        for row in rows:
            try:
                regime = row.get("volatility_regime") or ""
                vix = row.get("vix_proxy") or 0
                result.append({
                    "week": row["week"],
                    "analysis_date": row["analysis_date"],
                    "regime": regime,
                    "vix_proxy": vix,
                })
            except Exception:
                continue
        return result
    except Exception:
        return []


def _get_grid_history(db_path: Path, limit: int = 5) -> list:
    """Get recent grid recommendations from weekly_reports."""
    try:
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT week, btc_grid, xau_grid FROM weekly_reports "
            "WHERE btc_grid IS NOT NULL OR xau_grid IS NOT NULL "
            "ORDER BY week DESC LIMIT ?", (limit,)
        ).fetchall()
        conn.close()
        result = []
        for row in rows:
            try:
                btc_grid_row = row.get("btc_grid")
                xau_grid_row = row.get("xau_grid")
                result.append({
                    "week": row["week"],
                    "grid_btc": json.loads(btc_grid_row) if btc_grid_row else None,
                    "grid_xau": json.loads(xau_grid_row) if xau_grid_row else None,
                })
            except Exception:
                continue
        return result
    except Exception:
        return []


if __name__ == "__main__":
    snapshot = generate_snapshot()
    print(json.dumps(snapshot, ensure_ascii=False, indent=2))
