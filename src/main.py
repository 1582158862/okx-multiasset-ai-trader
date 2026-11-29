"""BTC/Gold Weekly Analysis System v2.0 — Entry point.

Modes:
  run       — Execute weekly analysis cycle
  schedule  — Start APScheduler (Friday 21:00)
  monitor   — Start 7x24 monitor daemon
"""

import logging
import sys
from datetime import datetime

from apscheduler.schedulers.blocking import BlockingScheduler

from src.utils.config import get_settings, ASSETS
from src.data.fetcher import fetch_all_market_data
from src.data.macro import fetch_macro_data
from src.data.fed_policy import fetch_fed_policy_data
from src.account.okx_read import get_account_snapshot
from src.report.html import generate_html_report
from src.report.telegram import send_telegram
from src.report.markdown_writer import write_markdown_report
from src.utils.db import init_db, save_weekly_report, save_position_history, get_last_report, save_pnl_record
from src.utils.pnl import compute_weekly_pnl, get_performance_summary
from src.workflow.graph import run_weekly_analysis
from src.state import AgentState

import json
from pathlib import Path


def setup_logging():
    """Configure rotating file handler + console output."""
    settings = get_settings()
    settings.log_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except (AttributeError, Exception):
        pass

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(settings.log_path, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


def weekly_run(manual: bool = False):
    """Execute a full v2.0 weekly analysis cycle."""
    settings = get_settings()
    logger = logging.getLogger("okx-multiasset-ai-trader")

    logger.info("Starting v2.0 weekly analysis cycle...")
    logger.info(f"Assets: {len(ASSETS)} — {', '.join(ASSETS[:5])}...")

    # 1. Fetch market data for all 11 assets
    logger.info("Fetching market data from OKX...")
    market_data = fetch_all_market_data()

    available = [a for a in ASSETS if market_data.get(a) is not None]
    unavailable = [a for a in ASSETS if market_data.get(a) is None]
    logger.info(f"Available: {len(available)} | Unavailable: {len(unavailable)}")
    if unavailable:
        logger.warning(f"Unavailable assets: {', '.join(unavailable)}")

    # 2. Fetch macro data
    logger.info("Fetching macro data from FRED...")
    macro_data = fetch_macro_data()

    # 3. Fetch account snapshot
    logger.info("Fetching account snapshot...")
    try:
        account_data = get_account_snapshot()
    except Exception:
        account_data = {}

    # 4. Save position history
    balance = account_data.get("balance", {}) if account_data else {}
    positions = account_data.get("positions", []) if account_data else {}
    week_num = f"{datetime.now().strftime('%Y')}-W{datetime.now().isocalendar()[1]}"

    save_position_history({
        "week": week_num,
        "timestamp": datetime.now().isoformat(),
        "account_balance": balance.get("total", 0),
        "btc_position": 0,
        "btc_unrealized_pnl": 0,
        "xau_position": 0,
        "xau_unrealized_pnl": 0,
    })

    # 5. Load last report
    last_report = get_last_report()

    # 6. Compute P&L for last week's signals
    pnl_record = compute_weekly_pnl(last_report, market_data, {})
    if pnl_record.get("week"):
        save_pnl_record(pnl_record)

    # 7. Get performance summary
    performance_summary = get_performance_summary()

    # 8. Fetch Fed policy data
    logger.info("Fetching Fed policy data...")
    try:
        fed_policy_data = fetch_fed_policy_data()
    except Exception:
        fed_policy_data = {"available": False}

    # 9. Build state and run workflow
    state: AgentState = {
        "market_data": market_data,
        "macro_data": macro_data,
        "account_data": account_data,
        "fear_greed": market_data.get("fear_greed"),
        "news_analysis": None,
        "news_articles": None,
        "asset_results": {},
        "selected_assets": [],
        "asset_fusion": {},
        "macro_signal": None,
        "macro_details": None,
        "macro_bias": "NEUTRAL",
        "risk_assessment": None,
        "pnl_record": pnl_record,
        "performance_summary": performance_summary,
        "final_report": None,
        "last_report": last_report,
        "fed_attitude": None,
        "fed_details": fed_policy_data,
        # v1.x compat
        "ta_btc": None,
        "ta_xauusd": None,
        "ta_btc_details": None,
        "ta_xauusd_details": None,
        "fusion_btc": None,
        "fusion_xau": None,
        "fusion_btc_details": None,
        "fusion_xau_details": None,
        "grid_btc": None,
        "grid_xau": None,
        "news_turn": None,
    }

    logger.info("Running v2.0 analysis workflow...")
    report = run_weekly_analysis(state)
    logger.info(f"Analysis complete. Selected: {report.get('selected_assets', [])}")

    # 10. Save report to database
    save_weekly_report(report)

    # 11. Save condition rules for monitor daemon
    condition_rules = report.get("condition_rules", [])
    if condition_rules:
        rules_path = Path(settings.db_path).parent / "condition_rules.json"
        rules_path.parent.mkdir(parents=True, exist_ok=True)
        rules_path.write_text(json.dumps(condition_rules, indent=2, default=str), encoding="utf-8")
        logger.info(f"Saved {len(condition_rules)} condition rules for monitor daemon")

    # 12. Generate reports
    try:
        logger.info("Generating HTML report...")
        generate_html_report(report, market_data)
    except Exception as e:
        logger.error(f"HTML report failed: {e}")

    try:
        logger.info("Generating Markdown report...")
        write_markdown_report(report, pnl_record, performance_summary)
    except Exception as e:
        logger.error(f"Markdown report failed: {e}")

    try:
        logger.info("Sending Telegram notification...")
        send_telegram(report)
    except Exception as e:
        logger.error(f"Telegram failed: {e}")

    # 13. Print summary
    selected = report.get("selected_assets", [])
    print("\n" + "=" * 60)
    print(f"  {report.get('week', '?')} v2.0 Weekly Analysis Complete")
    print("=" * 60)
    print(f"  Available assets: {len(available)}/{len(ASSETS)}")
    print(f"  Selected for trading: {', '.join(selected) if selected else 'NONE (all HOLD)'}")
    for asset in selected:
        ar = report.get("assets", {}).get(asset, {})
        print(f"    {asset}: {ar.get('signal', '?')} ({ar.get('confidence', 0)}%) | "
              f"SL={ar.get('stop_loss', 0)} TP={ar.get('take_profit', 0)}")
    if performance_summary and performance_summary.get("available"):
        print(f"  累计胜率: {performance_summary.get('win_rate', 0):.0%}, "
              f"累计P&L: {performance_summary.get('cumulative_pnl', 0):.2f}")
    print("=" * 60 + "\n")

    return report


def run_scheduler():
    """Start APScheduler for weekly runs (Friday 21:00)."""
    settings = get_settings()

    scheduler = BlockingScheduler()
    scheduler.add_job(
        weekly_run,
        trigger="cron",
        day_of_week=settings.schedule_day,
        hour=settings.schedule_hour,
    )
    logging.info(
        f"Scheduled weekly run: {settings.schedule_day} {settings.schedule_hour}:00"
    )
    logging.info("Press Ctrl+C to stop")

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logging.info("Scheduler stopped")


def main():
    """CLI entry point."""
    setup_logging()
    init_db()

    if len(sys.argv) > 1:
        cmd = sys.argv[1]
        if cmd == "run":
            logger = logging.getLogger("okx-multiasset-ai-trader")
            logger.info("Manual trigger: running v2.0 weekly analysis...")
            weekly_run(manual=True)
        elif cmd == "schedule":
            logger = logging.getLogger("okx-multiasset-ai-trader")
            logger.info("Starting v2.0 scheduler...")
            run_scheduler()
        elif cmd == "monitor":
            from src.monitor.daemon import main as monitor_main
            monitor_main()
        else:
            print("Usage:")
            print("  python -m src.main run       # Run weekly analysis now")
            print("  python -m src.main schedule  # Start weekly scheduler (Fri 21:00)")
            print("  python -m src.main monitor   # Start 7x24 monitor daemon")
    else:
        print("BTC/Gold Weekly v2.0")
        print("Usage:")
        print("  python -m src.main run       # Run weekly analysis now")
        print("  python -m src.main schedule  # Start weekly scheduler (Fri 21:00)")
        print("  python -m src.main monitor   # Start 7x24 monitor daemon")


if __name__ == "__main__":
    main()