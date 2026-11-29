"""Trading Terminal Dashboard — v2.0

Quantitative trading terminal web UI.
Flask backend serves JSON APIs; frontend is a single-page app.
"""
import json
import logging
import os
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from src.utils.config import get_settings, ASSETS, asset_to_symbol

logger = logging.getLogger("okx-multiasset-ai-trader.dashboard")

ROOT = Path(__file__).resolve().parents[2]
app = Flask(__name__, template_folder=str(Path(__file__).parent / "templates"))

_ASSET_NAMES = {
    "TSLAUSDT": "Tesla", "ADBEUSDT": "Adobe", "MSFTUSDT": "Microsoft",
    "HOODUSDT": "Robinhood", "SPYUSDT": "S&P 500", "NVDAUSDT": "NVIDIA",
    "BTCUSDT": "Bitcoin", "XAUUSDT": "Gold", "OPENAIUSDT": "OpenAI",
    "PLTRUSDT": "Palantir", "GOOGLUSDT": "Alphabet",
}


def _asset_name(asset):
    return _ASSET_NAMES.get(asset, asset)


def _load_condition_rules():
    p = ROOT / "data" / "condition_rules.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return []


def _save_condition_rules(rules):
    p = ROOT / "data" / "condition_rules.json"
    p.write_text(json.dumps(rules, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_monitor_state():
    p = ROOT / "data" / "monitor_state.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def _get_prices():
    from src.data.fetcher import fetch_prices_batch
    try:
        return fetch_prices_batch()
    except Exception:
        return {}


def _get_balance():
    from src.data.okx_trader import get_balance
    try:
        b = get_balance()
        usdt = b.get("USDT", {}) if b else {}
        return {"total": float(usdt.get("total", 0)), "free": float(usdt.get("free", 0))}
    except Exception:
        return {"total": 0, "free": 0}


def _get_positions():
    from src.data.okx_trader import get_open_positions_dict
    try:
        return get_open_positions_dict()
    except Exception:
        return {}


def _get_price_history(asset, limit=100, timeframe="1h"):
    """Fetch recent OHLCV for charting."""
    from src.data.fetcher import get_okx_exchange
    try:
        ex = get_okx_exchange()
        symbol = asset_to_symbol(asset)
        ohlcv = ex.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        return [{"t": int(c[0]/1000), "o": c[1], "h": c[2], "l": c[3], "c": c[4], "v": c[5]} for c in ohlcv]
    except Exception as e:
        logger.debug(f"Price history fetch failed for {asset}: {e}")
        return []


def _load_last_report():
    """Load the most recent weekly report from reports/ dir."""
    reports_dir = ROOT / "reports"
    if not reports_dir.exists():
        return {}
    htmls = sorted(reports_dir.glob("report_*.html"), key=os.path.getmtime, reverse=True)
    if not htmls:
        return {}
    # Also check for JSON snapshot
    return {"path": str(htmls[0]), "name": htmls[0].name, "time": datetime.fromtimestamp(htmls[0].stat().st_mtime).isoformat()}


def _list_reports():
    """List recent reports."""
    reports_dir = ROOT / "reports"
    if not reports_dir.exists():
        return []
    htmls = sorted(reports_dir.glob("report_*.html"), key=os.path.getmtime, reverse=True)[:10]
    return [
        {"path": str(p), "name": p.name, "time": datetime.fromtimestamp(p.stat().st_mtime).isoformat(), "size": p.stat().st_size}
        for p in htmls
    ]


def _load_condition_rules_for_asset(asset):
    """Get condition rules for a specific asset.

    Returns active rules for watch/entry display. For a held asset the entry
    rules are deliberately superseded (duplicate guard), so the latest
    triggered/superseded rule is also returned separately for LLM context.
    """
    rules = _load_condition_rules()
    return [r for r in rules if r.get("asset") == asset and r.get("status") == "active"]


def _load_asset_rules_all(asset):
    """All rules for an asset regardless of status (newest first)."""
    rules = [r for r in _load_condition_rules() if r.get("asset") == asset]
    return sorted(rules, key=lambda r: r.get("triggered_at") or r.get("superseded_at") or r.get("created_at") or "", reverse=True)


def _load_llm_analysis(asset):
    """Load LLM analysis from condition rules + latest report context.

    Selection priority: a actually-triggered rule first (it reflects the real
    filled position and its direction), then any other rule with reasoning.
    Searching purely by recency is wrong: an un-triggered opposite-direction
    plan (e.g. a dip-buy LONG) can be newer than the filled SHORT rule and
    would otherwise mislabel a short position as long.
    """
    all_rules = _load_asset_rules_all(asset)
    ordered = sorted(
        all_rules,
        key=lambda r: (
            0 if r.get("status") == "triggered" else 1,
            r.get("triggered_at") or r.get("superseded_at") or r.get("created_at") or "",
        ),
    )
    for r in ordered:
        if r.get("llm_reasoning"):
            return {
                "reasoning": r.get("llm_reasoning", ""),
                "key_risks": r.get("key_risks", []),
                "catalysts": r.get("catalysts", []),
                "signal_validity_assessment": r.get("signal_validity_assessment"),
                "consensus_analysis": r.get("consensus_analysis", ""),
                "strongest_counterargument": r.get("strongest_counterargument", ""),
                "confidence_justification": r.get("confidence_justification", ""),
                "condition_desc": r.get("condition_desc", ""),
                "entry_price": r.get("entry_price", 0),
                "stop_loss": r.get("stop_loss", 0),
                "take_profit": r.get("take_profit", 0),
                "signal": r.get("signal", "HOLD"),
                "confidence": r.get("confidence", 0),
                "rule_type": r.get("rule_type", ""),
                "rule_status": r.get("status", ""),
            }
    return None


@app.route("/")
def index():
    return render_template("dashboard.html")


@app.route("/api/overview")
def api_overview():
    """Global portfolio overview — top bar + summary cards."""
    balance = _get_balance()
    positions = _get_positions()
    prices = _get_prices()
    rules = _load_condition_rules()
    state = _load_monitor_state()

    # Calculate position P&L
    total_unrealized = 0
    pos_list = []
    for asset, pos in positions.items():
        entry = pos.get("entry_price", 0)
        current = prices.get(asset, 0)
        pnl = float(pos.get("unrealized_pnl", 0))
        total_unrealized += pnl
        pnl_pct = (current - entry) / entry * 100 if entry > 0 else 0
        if pos.get("side") == "short":
            pnl_pct = -pnl_pct
        pos_list.append({
            "asset": asset, "name": _asset_name(asset),
            "side": pos.get("side", ""), "entry": entry, "current": current,
            "pnl": pnl, "pnl_pct": round(pnl_pct, 2),
            "leverage": pos.get("leverage", 1),
        })

    active_rules = [r for r in rules if r.get("status") == "active"]

    # Live-era performance: settled trades since the first live order plus the
    # current floating P&L of open positions.
    try:
        from src.monitor.performance import get_performance
        perf = get_performance(unrealized_pnl=total_unrealized)
    except Exception as e:
        logger.error(f"performance metrics failed: {e}")
        perf = {}

    return jsonify({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "balance": balance,
        "positions": pos_list,
        "position_count": len(pos_list),
        "max_positions": 6,
        "unrealized_pnl": round(total_unrealized, 2),
        "active_rules": len(active_rules),
        "monitor_status": "running" if state else "unknown",
        "performance": perf,
    })


@app.route("/api/assets")
def api_assets():
    """11-asset grid data — all assets with price, signal, status."""
    prices = _get_prices()
    positions = _get_positions()
    rules = _load_condition_rules()
    state = _load_monitor_state()

    # Build per-asset state
    asset_states = []
    for asset in ASSETS:
        price = prices.get(asset, 0)
        pos = positions.get(asset)
        rule = next((r for r in rules if r.get("asset") == asset and r.get("status") == "active"), None)

        # Determine status
        if pos:
            status = "holding"
        elif rule:
            status = "watching"
        else:
            status = "idle"

        signal = rule.get("signal", "HOLD") if rule else "HOLD"
        confidence = rule.get("confidence", 0) if rule else 0
        entry = rule.get("entry_price", 0) if rule else 0
        distance_pct = 0
        if entry > 0 and price > 0:
            distance_pct = round((price - entry) / entry * 100, 2)

        asset_states.append({
            "asset": asset,
            "name": _asset_name(asset),
            "price": price,
            "signal": signal,
            "confidence": confidence,
            "status": status,
            "entry_price": entry,
            "stop_loss": rule.get("stop_loss", 0) if rule else 0,
            "take_profit": rule.get("take_profit", 0) if rule else 0,
            "distance_pct": distance_pct,
            "rule_type": rule.get("rule_type", "") if rule else "",
            "condition_desc": rule.get("condition_desc", "") if rule else "",
            "is_position": bool(pos),
            "side": pos.get("side", "") if pos else "",
            "unrealized_pnl": float(pos.get("unrealized_pnl", 0)) if pos else 0,
        })

    return jsonify({"assets": asset_states, "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})


@app.route("/api/asset/<asset>")
def api_asset_detail(asset):
    """Single asset detail — price history + LLM analysis + condition rules."""
    prices = _get_prices()
    current = prices.get(asset, 0)

    # Price history (60 x 1h candles)
    history = _get_price_history(asset, limit=60)

    # Condition rules for this asset (active = watch/entry plans)
    rules = _load_condition_rules_for_asset(asset)

    # Live position, if any: its exchange-side SL/TP are the authoritative
    # levels once a position is open (entry rules get superseded on fill).
    positions = _get_positions()
    position = positions.get(asset)
    display_rules = list(rules)
    if position:
        # Surface the filled rule's levels so the chart draws SL/TP lines even
        # though the underlying rule is no longer active.
        filled = next((r for r in _load_asset_rules_all(asset)
                       if r.get("status") in ("triggered", "superseded")), None)
        display_rules.append({
            "asset": asset,
            "signal": "LONG" if position.get("side") == "long" else "SHORT",
            "rule_type": "open_position",
            "status": "open_position",
            "entry_price": position.get("entry_price", 0),
            "stop_loss": position.get("stop_loss", 0),
            "take_profit": position.get("take_profit", 0),
            "condition_desc": (filled or {}).get("condition_desc", "当前持仓的交易所止损/止盈"),
            "llm_reasoning": (filled or {}).get("llm_reasoning", ""),
            "key_risks": (filled or {}).get("key_risks", []),
            "catalysts": (filled or {}).get("catalysts", []),
            "confidence": (filled or {}).get("confidence", 0),
        })

    # LLM analysis (searches all rule statuses, including the filled one)
    llm = _load_llm_analysis(asset)

    return jsonify({
        "asset": asset,
        "name": _asset_name(asset),
        "current_price": current,
        "history": history,
        "rules": display_rules,
        "position": position,
        "llm_analysis": llm,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })


@app.route("/api/positions")
def api_positions():
    """Portfolio positions — 6-slot display."""
    positions = _get_positions()
    prices = _get_prices()
    state = _load_monitor_state()

    slots = []
    for i in range(6):
        if i < len(positions):
            asset = list(positions.keys())[i]
            pos = positions[asset]
            entry = pos.get("entry_price", 0)
            current = prices.get(asset, 0)
            pnl = float(pos.get("unrealized_pnl", 0))
            pnl_pct = (current - entry) / entry * 100 if entry > 0 else 0
            if pos.get("side") == "short":
                pnl_pct = -pnl_pct
            slots.append({
                "slot": i + 1, "occupied": True, "asset": asset,
                "name": _asset_name(asset), "side": pos.get("side", ""),
                "entry": entry, "current": current, "pnl": round(pnl, 2),
                "pnl_pct": round(pnl_pct, 2), "leverage": pos.get("leverage", 1),
            })
        else:
            slots.append({"slot": i + 1, "occupied": False})

    return jsonify({"slots": slots, "total_occupied": len(positions), "max": 6})


@app.route("/api/reports")
def api_reports():
    """Recent reports list."""
    return jsonify({"reports": _list_reports()})


@app.route("/api/manual_refresh")
def api_manual_refresh():
    """Trigger a manual price refresh."""
    prices = _get_prices()
    return jsonify({"status": "ok", "prices_fetched": len(prices), "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})


@app.route("/reports/<path:filename>")
def serve_report(filename):
    """Serve report files for download."""
    from flask import send_from_directory
    reports_dir = ROOT / "reports"
    return send_from_directory(str(reports_dir), filename)


def main():
    print("Dashboard starting on http://localhost:8888")
    app.run(host="127.0.0.1", port=8888, debug=False)


if __name__ == "__main__":
    main()
