"""Monitor Daemon — v2.0: 7x24 background process.

Runs as pythonw (no console window), polls every 5 minutes.
- Checks entry/stop-loss/take-profit conditions
- Fetches RSS news + FinBERT sentiment
- Triggers auto-trading and LLM re-evaluation
- Sends Telegram notifications on triggers
"""

import json
import logging
import os
import signal as sig
import sys
import time
from datetime import datetime
from pathlib import Path

from src.utils.config import get_settings, ASSETS
from src.data.fetcher import fetch_prices_batch
from src.data.okx_trader import (
    get_open_positions_dict,
    place_market_order,
    close_position,
    fetch_position_for_asset,
)
from src.monitor import cash_manager
from src.data.news_fetcher import fetch_rss_articles
from src.data.finbert_analyzer import analyze_articles_batch, aggregate_sentiment
from src.monitor.condition_checker import (
    check_entry_conditions,
    check_stop_loss_take_profit,
    check_trailing_stop,
)
from src.monitor.state_machine import PortfolioStateMachine, PositionState
from src.report.telegram import send_telegram
from src.utils.rule_validator import validate_rule

logger = logging.getLogger("okx-multiasset-ai-trader.monitor")

# State persistence
STATE_FILE = Path(__file__).resolve().parents[2] / "data" / "monitor_state.json"
CONDITION_RULES_FILE = Path(__file__).resolve().parents[2] / "data" / "condition_rules.json"
# v2.1 queue: LLM entry signals that fired while all 6 slots were full.
ENTRY_QUEUE_FILE = Path(__file__).resolve().parents[2] / "data" / "entry_queue.json"


def _load_entry_queue() -> list[dict]:
    if ENTRY_QUEUE_FILE.exists():
        try:
            return json.loads(ENTRY_QUEUE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def _save_entry_queue(queue: list[dict]):
    try:
        ENTRY_QUEUE_FILE.parent.mkdir(parents=True, exist_ok=True)
        ENTRY_QUEUE_FILE.write_text(json.dumps(queue, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as e:
        logger.error(f"Failed to save entry queue: {e}")


def _enqueue_entry(rule: dict, price: float):
    """Park a fired LLM entry signal while the 6 position slots are full.

    One queued item per asset (newer signal replaces the older). Only LLM-sourced
    rules are ever queued; watch_only ATR rules cannot reach this point.
    """
    queue = _load_entry_queue()
    queue = [q for q in queue if q.get("rule", {}).get("asset") != rule.get("asset")]
    queue.append({
        "rule": rule,
        "queued_price": price,
        "queued_at": datetime.now().isoformat(),
        "confidence": float(rule.get("confidence", 0) or 0),
    })
    _save_entry_queue(queue)
    logger.info(f"Entry queued (slots full): {rule.get('asset')} confidence={rule.get('confidence')}")
    _send_notification(
        f"⏳ 信号排队（仓位已满6/6）: {rule.get('asset')} {rule.get('signal')}\n"
        f"触发价: {price}，置信度: {rule.get('confidence')}%\n"
        f"腾出空位后将按置信度优先补位，不主动平仓。"
    )

_running = True

_ASSET_NAMES = {
    "TSLAUSDT": "Tesla", "ADBEUSDT": "Adobe", "MSFTUSDT": "Microsoft",
    "HOODUSDT": "Robinhood", "SPYUSDT": "S&P 500", "NVDAUSDT": "NVIDIA",
    "BTCUSDT": "Bitcoin", "XAUUSDT": "Gold", "OPENAIUSDT": "OpenAI",
    "PLTRUSDT": "Palantir", "GOOGLUSDT": "Alphabet",
}


def _asset_name(asset: str) -> str:
    return _ASSET_NAMES.get(asset, asset)


def _setup_logging():
    """Configure logging to file + console."""
    settings = get_settings()
    settings.monitor_log_path.parent.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(settings.monitor_log_path, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


def _load_state() -> PortfolioStateMachine:
    """Load portfolio state from disk."""
    if STATE_FILE.exists():
        try:
            data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            return PortfolioStateMachine.from_dict(data)
        except Exception:
            logger.warning("Failed to load state, starting fresh")
    return PortfolioStateMachine()


def _save_state(psm: PortfolioStateMachine):
    """Save portfolio state to disk."""
    try:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        STATE_FILE.write_text(json.dumps(psm.to_dict(), indent=2), encoding="utf-8")
    except Exception as e:
        logger.error(f"Failed to save state: {e}")


def _load_condition_rules() -> list[dict]:
    """Load active condition rules from weekly analysis."""
    if CONDITION_RULES_FILE.exists():
        try:
            return json.loads(CONDITION_RULES_FILE.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def _save_condition_rules(rules: list[dict]):
    """Save condition rules for next cycle."""
    try:
        CONDITION_RULES_FILE.parent.mkdir(parents=True, exist_ok=True)
        CONDITION_RULES_FILE.write_text(json.dumps(rules, indent=2), encoding="utf-8")
    except Exception as e:
        logger.error(f"Failed to save condition rules: {e}")


def _send_notification(message: str):
    """Send Telegram notification."""
    try:
        send_telegram({"week": "MONITOR", "notification": message})
    except Exception:
        pass


def _handle_entry_trigger(rule: dict, price: float, psm: PortfolioStateMachine):
    """Handle entry condition trigger: place order."""
    asset = rule["asset"]
    signal = rule.get("signal", "LONG")
    stop_loss = rule.get("stop_loss", 0)
    take_profit = rule.get("take_profit", 0)
    position_usd = rule.get("position_usd", 0)

    if not psm.can_open_new():
        # v2.1 plan A: never silently drop an LLM signal. Park it in the
        # entry queue; when a slot frees, the highest-confidence queued
        # signal fills it. No existing position is force-closed.
        logger.info(f"Max positions reached, queueing entry for {asset}")
        if rule.get("source") == "llm":
            _enqueue_entry(rule, price)
        return

    # v2.1 hard guard: never open a second position in an asset already held.
    # Adding to an existing position is exclusively the LLM ADD path with its
    # own 2x/profit checks; entry rules must never stack a duplicate order.
    sm = psm.get(asset)
    if sm.state in (PositionState.HOLDING, PositionState.PENDING):
        logger.info(f"{asset} already {sm.state.value}, entry rule skipped (no duplicate open)")
        return
    try:
        from src.data import okx_trader as _T
        live_positions = _T.get_open_positions_dict()
        if asset in live_positions:
            logger.info(f"{asset} has a live OKX position, entry rule skipped (no duplicate open)")
            return
    except Exception as e:
        logger.error(f"Live position check failed for {asset}: {e}")
        return

    # v2.0: If position_usd is 0 (HOLD-originated rule), calculate from total
    # whole-wallet equity (trading + funding + Earn). The sweep module parks
    # most idle cash in flexible Earn, so a trading-account-only base would
    # understate capital ~90% and push notional under the exchange min lot.
    if position_usd <= 0:
        try:
            from src.monitor import cash_manager
            total_equity = cash_manager.total_wallet_equity_usdt()
            if total_equity <= 0:
                # Fallback to the trading-account balance if wallet reads fail.
                from src.data.okx_trader import get_balance
                balance = get_balance()
                total_field = balance.get("total", 0)
                total_equity = float(
                    total_field.get("USDT", 0) if isinstance(total_field, dict)
                    else (total_field or 0))
            if total_equity <= 0:
                logger.warning(f"Cannot determine position size: balance=0")
                return
            # 15% of whole-wallet equity per position, max 6 positions.
            position_usd = total_equity * 0.15
            logger.info(
                f"Sizing {asset}: whole-wallet equity={total_equity:.2f} "
                f"-> target notional={position_usd:.2f}")
        except Exception as e:
            logger.error(f"Failed to get balance for position sizing: {e}")
            return

    # Recall idle cash from funding/Earn so the trading sub-account can cover
    # this notional before the order is placed (margin is drawn from trading).
    try:
        from src.monitor import cash_manager
        fund_res = cash_manager.fund_notional(position_usd)
        if fund_res.get("action") != "none":
            logger.info(f"Pre-entry funding for {asset}: {fund_res}")
    except Exception as e:
        logger.error(f"Pre-entry liquidity recall failed for {asset}: {e}")

    side = "buy" if signal == "LONG" else "sell"

    logger.info(f"Placing {side} order for {asset}: ${position_usd} @ {price}")
    order = place_market_order(
        asset=asset,
        side=side,
        amount_usdt=position_usd,
        leverage=3,
        stop_loss=stop_loss if stop_loss > 0 else None,
        take_profit=take_profit if take_profit > 0 else None,
    )

    if order:
        sm.set_pending(price, stop_loss, take_profit, side, position_usd)
        sm.set_holding()
        _save_state(psm)

        _send_notification(
            f"🔔 入场触发: {asset} {signal}\n"
            f"价格: {price}\n"
            f"止损: {stop_loss}\n"
            f"止盈: {take_profit}\n"
            f"金额: ${position_usd}"
        )

        # v2.0: Capture live TA + news + macro context AT entry time
        # This data is attached to the trade_log record and used by the report.
        # Fast synchronous fetch (single asset, ~2 seconds).
        entry_context = _capture_entry_context(asset, signal, price)
        try:
            log_path = Path(__file__).resolve().parent.parent.parent / "data" / "trade_log.json"
            if log_path.exists():
                log = json.loads(log_path.read_text(encoding="utf-8"))
                if log and log[-1].get("asset") == asset and log[-1].get("timestamp", "").startswith(datetime.now().strftime("%Y-%m-%d")):
                    log[-1].update(entry_context)
                    log_path.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception as e:
            logger.warning(f"Failed to attach entry_context to trade_log: {e}")

        # v2.0: Post-entry LLM analysis runs ASYNC so the monitor loop is not blocked
        import threading
        threading.Thread(
            target=_post_entry_llm_analysis,
            args=(asset, signal, price, stop_loss, take_profit, entry_context),
            daemon=True,
        ).start()

        # v2.0: Generate per-asset entry report (uses entry_context + LLM result)
        try:
            from src.report.entry_report import generate_entry_report_from_rule
            report_path = generate_entry_report_from_rule(rule, position_usd)
            _send_notification(f"📄 开仓报告: {report_path}")
        except Exception as e:
            logger.error(f"Entry report failed for {asset}: {e}")

        # Mark rule as triggered
        rule["status"] = "triggered"
        rule["triggered_at"] = datetime.now().isoformat()

        # v2.0: Append to trade_log.json so weekly run can include this entry
        try:
            trade_log_path = Path(__file__).resolve().parent.parent.parent / "data" / "trade_log.json"
            trade_log_path.parent.mkdir(parents=True, exist_ok=True)
            if trade_log_path.exists():
                log = json.loads(trade_log_path.read_text(encoding="utf-8"))
            else:
                log = []
            log.append({
                "asset": asset,
                "signal": signal,
                "side": side,
                "entry_price": price,
                "stop_loss": stop_loss,
                "take_profit": take_profit,
                "position_usd": round(position_usd, 2),
                "timestamp": datetime.now().isoformat(),
                "source": "monitor",
                "llm_reasoning": rule.get("llm_reasoning", "")[:200],
            })
            trade_log_path.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception as e:
            logger.warning(f"Failed to write trade log: {e}")

        # v2.0: Post-entry LLM analysis for this single asset
        # Analyze next opportunity + adjust stop/take profit levels
        _post_entry_llm_analysis(asset, signal, price, stop_loss, take_profit)
    else:
        logger.error(f"Order failed for {asset}")
        # Roll back the state machine so a failed/rejected order never leaves
        # a ghost holding that permanently occupies one of the 6 slots.
        psm.get(asset).reset()
        _save_state(psm)
        _send_notification(f"❌ 下单失败: {asset} {signal} @ {price}（含止损挂单失败触发的保护性平仓）")


def _handle_exit_trigger(trigger: dict, psm: PortfolioStateMachine):
    """Handle stop-loss or take-profit trigger: close position."""
    asset = trigger["asset"]
    trigger_type = trigger["trigger_type"]
    price = trigger["trigger_price"]

    logger.info(f"Closing {asset}: {trigger_type} @ {price}")

    order = close_position(asset)
    sm = psm.get(asset)
    sm.set_closing(trigger_type)
    sm.set_closed()

    _send_notification(
        f"{'🛑' if trigger_type == 'stop_loss' else '✅'} 平仓触发: {asset}\n"
        f"类型: {trigger_type}\n"
        f"价格: {price}\n"
        f"{'止损' if trigger_type == 'stop_loss' else '止盈'}: {trigger.get(trigger_type, 0)}"
    )

    # v2.0: Generate per-asset exit report
    try:
        from src.report.entry_report import generate_entry_report
        side_label = "buy" if trigger.get("side", "sell") == "buy" else "sell"
        entry_price = trigger.get("entry_price", 0) or sm.entry_price if hasattr(sm, 'entry_price') else 0
        report_path = generate_entry_report(
            asset=asset,
            side=side_label,
            entry_price=entry_price,
            stop_loss=trigger.get("stop_loss", 0),
            take_profit=trigger.get("take_profit", 0),
            position_usd=trigger.get("position_usd", 0),
            extra_notes=f"**{'止损' if trigger_type == 'stop_loss' else '止盈'}触发**\n"
                        f"平仓价: {price}\n"
                        f"原因: {trigger_type} (原计划 {trigger.get(trigger_type, 0)})",
        )
        _send_notification(f"📄 平仓报告: {report_path}")
    except Exception as e:
        logger.error(f"Exit report failed for {asset}: {e}")

    # v2.0: Write completed-position record to trade_history.json (P&L included)
    pnl_pct = 0
    pnl_usd = 0
    entry_price_real = 0
    side_real = "sell"
    try:
        history_path = Path(__file__).resolve().parent.parent.parent / "data" / "trade_history.json"
        history_path.parent.mkdir(parents=True, exist_ok=True)
        if history_path.exists():
            history = json.loads(history_path.read_text(encoding="utf-8"))
        else:
            history = []

        # Look up original entry from trade_log.json
        trade_log_path = history_path.parent / "trade_log.json"
        original_entry = None
        if trade_log_path.exists():
            trade_log = json.loads(trade_log_path.read_text(encoding="utf-8"))
            for e in reversed(trade_log):
                if e.get("asset") == asset:
                    original_entry = e
                    break

        entry_price_real = (original_entry or {}).get("entry_price", entry_price)
        position_usd_real = (original_entry or {}).get("position_usd", trigger.get("position_usd", 0))
        side_real = (original_entry or {}).get("side", side_label)

        # Calculate P&L
        if entry_price_real > 0 and price > 0 and position_usd_real > 0:
            if side_real == "buy":
                pnl_pct = (price - entry_price_real) / entry_price_real
            else:  # sell/short
                pnl_pct = (entry_price_real - price) / entry_price_real
            pnl_usd = position_usd_real * pnl_pct
        else:
            pnl_pct = 0
            pnl_usd = 0

        history.append({
            "asset": asset,
            "side": side_real,
            "entry_price": entry_price_real,
            "exit_price": price,
            "position_usd": round(position_usd_real, 2),
            "stop_loss": trigger.get("stop_loss", 0),
            "take_profit": trigger.get("take_profit", 0),
            "exit_type": trigger_type,  # stop_loss / take_profit
            "pnl_pct": round(pnl_pct * 100, 2),
            "pnl_usd": round(pnl_usd, 2),
            "entry_time": (original_entry or {}).get("timestamp", ""),
            "exit_time": datetime.now().isoformat(),
            "llm_reasoning": (original_entry or {}).get("llm_reasoning", "")[:200],
        })
        history_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")

        pnl_emoji = "📈" if pnl_usd >= 0 else "📉"
        _send_notification(
            f"{pnl_emoji} 平仓完成: {asset}\n"
            f"类型: {trigger_type}\n"
            f"盈亏: {pnl_pct*100:+.2f}% (${pnl_usd:+.2f})\n"
            f"入价: {entry_price_real:.4f} → 出价: {price:.4f}"
        )
    except Exception as e:
        logger.error(f"Trade history write failed for {asset}: {e}")

    # v2.0: Post-exit LLM analysis — find next opportunity for this asset
    try:
        _post_exit_llm_analysis(asset, side_real, entry_price_real, price, pnl_usd, pnl_pct)
    except Exception as e:
        logger.error(f"Post-exit LLM analysis failed for {asset}: {e}")

    # Reset state machine for this asset
    sm.reset()
    _save_state(psm)


def _capture_entry_context(asset: str, signal: str, entry_price: float) -> dict:
    """Capture live TA + news + macro context for a single asset at entry time.

    Fast synchronous fetch (~2s total for one asset):
    - TA: 1d + 1h klines, run analyze_ta() for indicator snapshot
    - News: 5 most recent articles + FinBERT sentiment aggregate
    - Macro: fear & greed + funding rate snapshot (asset-specific if crypto)

    Returns a dict to be attached to trade_log and used by the entry report.
    """
    import time
    t0 = time.time()
    context = {
        "ta": {},
        "news": {"articles": [], "avg_sentiment": 0.0, "polarity": "neutral", "count": 0},
        "macro": {},
    }

    # 1. TA: 1d klines for trend + 1h klines for momentum
    # OKX symbol format is BASE/USDT:USDT, not BASEUSDT
    okx_symbol = asset
    if "USDT" in asset and "/" not in asset:
        base = asset.replace("USDT", "")
        okx_symbol = f"{base}/USDT:USDT"
    try:
        from src.data.fetcher import fetch_klines
        from src.agents.ta_agent import analyze_ta

        df_daily = fetch_klines(okx_symbol, "1d", 100)
        if df_daily is not None and len(df_daily) >= 30:
            ta_result = analyze_ta(okx_symbol, df_daily)
            # analyze_ta returns (SignalResult, [strategy_results])
            # Each strategy has 'indicators' dict with raw TA values
            if ta_result and len(ta_result) >= 2:
                strategy_list = ta_result[1] if isinstance(ta_result, tuple) else []
                if isinstance(strategy_list, list) and strategy_list:
                    # Flatten all indicators across strategies
                    all_indicators = {}
                    for s in strategy_list:
                        if isinstance(s, dict):
                            for k, v in s.get("indicators", {}).items():
                                all_indicators[k] = v
                    context["ta"] = {
                        "strategies_count": len(strategy_list),
                        "aggregated_signal": ta_result[0].signal if len(ta_result) > 0 else "N/A",
                        "confidence": ta_result[0].confidence if len(ta_result) > 0 else 0,
                        "indicators": all_indicators,
                    }
        df_1h = fetch_klines(okx_symbol, "1h", 100)
        if df_1h is not None and len(df_1h) >= 20:
            ta_1h = analyze_ta(okx_symbol, df_1h)
            if ta_1h and len(ta_1h) >= 2 and isinstance(ta_1h[1], list) and ta_1h[1]:
                all_indicators_1h = {}
                for s in ta_1h[1]:
                    if isinstance(s, dict):
                        for k, v in s.get("indicators", {}).items():
                            all_indicators_1h[k] = v
                context["ta_1h"] = {
                    "strategies_count": len(ta_1h[1]),
                    "indicators": all_indicators_1h,
                }
    except Exception as e:
        logger.warning(f"_capture_entry_context: TA fetch failed for {asset}: {e}")

    # 2. News: fetch all RSS, filter by asset keywords, run FinBERT
    try:
        from src.data.news_fetcher import fetch_rss_articles, get_articles_for_asset
        from src.data.finbert_analyzer import analyze_articles_batch

        all_articles = fetch_rss_articles(days=1) or []
        # Filter to articles relevant to this asset
        asset_articles = get_articles_for_asset(all_articles, asset)[:5]

        if asset_articles:
            sentiments = analyze_articles_batch(asset_articles)
            scores = [s.get("polarity", 0) for s in sentiments if s]
            if scores:
                avg = sum(scores) / len(scores)
                polarity = "positive" if avg > 0.2 else "negative" if avg < -0.2 else "neutral"
                context["news"] = {
                    "articles": [
                        {
                            "title": a.get("title", "")[:120],
                            "source": a.get("source", ""),
                            "published": a.get("published", ""),
                            "sentiment": s.get("sentiment", "neutral"),
                            "polarity": round(s.get("polarity", 0), 3),
                        }
                        for a, s in zip(asset_articles[:5], sentiments[:5])
                    ],
                    "avg_sentiment": round(avg, 3),
                    "polarity": polarity,
                    "count": len(asset_articles),
                }
    except Exception as e:
        logger.warning(f"_capture_entry_context: news fetch failed for {asset}: {e}")

    # 3. Macro: fear & greed + funding rate
    try:
        from src.data.fetcher import fetch_fear_greed_index
        fng = fetch_fear_greed_index(limit=7)
        if fng is not None and len(fng) > 0:
            latest = fng.iloc[-1]
            context["macro"]["fear_greed"] = {
                "value": int(latest.get("value", 50)),
                "classification": str(latest.get("value_classification", "Neutral")),
            }
    except Exception as e:
        logger.warning(f"_capture_entry_context: macro fetch failed for {asset}: {e}")

    elapsed = time.time() - t0
    logger.info(f"_capture_entry_context for {asset} done in {elapsed:.1f}s "
                f"(TA={'yes' if context['ta'] else 'no'}, "
                f"News={context['news']['count']} articles, "
                f"Macro={'yes' if context['macro'] else 'no'})")
    return context


def _post_entry_llm_analysis(asset: str, signal: str, entry_price: float,
                              stop_loss: float, take_profit: float,
                              entry_context: dict = None):
    """Post-entry single-asset LLM analysis.

    Called AFTER order is placed. Asks LLM to:
    1. Assess this entry — is the stop/take profit reasonable?
    2. Identify the next opportunity level for this asset
    3. Suggest adjusted stop/take profit if current ones are suboptimal

    Results are saved as a new condition rule for future monitoring.
    """
    try:
        from src.utils.config import get_settings
        from openai import OpenAI

        settings = get_settings()
        if not settings.openai_api_key or not settings.openai_base_url:
            return

        client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url, timeout=60)
        asset_name = _asset_name(asset)

        prompt = f"""你是一名交易员。刚对 {asset_name} ({asset}) 下了一个 {signal} 订单。
当前入场价: {entry_price}
止损: {stop_loss}
止盈: {take_profit}

请分析:
1. 这个止损止盈是否合理？如果不合理，给出建议调整值
2. 下一个机会点位在哪里？（如果价格继续朝有利方向走，下一个加仓/止盈位在哪？如果朝不利方向走，在哪里还有第二入场点？）
3. 关键风险和催化剂

只输出JSON:
{{"adjust_stop_loss": float或0(0=不调整), "adjust_take_profit": float或0, "next_opportunity": {{"level": float, "direction": "LONG/SHORT", "desc": "string"}}, "key_risks": ["string"], "reasoning": "string"}}"""

        resp = client.chat.completions.create(
            model=settings.openai_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=2000,
            extra_body={"reasoning": {"enabled": False}},
        )

        import json as _json
        import re
        raw = resp.choices[0].message.content
        if not raw or not raw.strip():
            logger.warning(f"Post-entry LLM returned empty content for {asset}, skipping")
            return
        match = re.search(r'\{[\s\S]*\}', raw)
        if match:
            result = _json.loads(match.group(0))
            logger.info(f"Post-entry LLM analysis for {asset}: {result}")

            # Save as new condition rule for next opportunity
            next_opp = result.get("next_opportunity", {})
            if next_opp.get("level", 0) > 0:
                # Re-read immediately before writing and merge, so this async
                # thread never overwrites status changes (triggered/superseded)
                # the main monitor cycle may have persisted after we started.
                rules = _load_condition_rules()
                new_rule = {
                    "asset": asset,
                    "signal": next_opp.get("direction", signal),
                    "entry_price": round(next_opp["level"], 4),
                    "stop_loss": round(result.get("adjust_stop_loss", 0), 4) or stop_loss,
                    "take_profit": round(result.get("adjust_take_profit", 0), 4) or take_profit,
                    "position_usd": 0,
                    "confidence": 50,
                    "rule_type": "post_entry_opportunity",
                    "condition_desc": next_opp.get("desc", ""),
                    "llm_reasoning": result.get("reasoning", "")[:200],
                    "created_at": datetime.now().isoformat(),
                    "status": "active",
                    "expires_at": None,
                }
                # Attach live context (TA + news + macro) so next cycle has data
                if entry_context:
                    new_rule["ta_summary"] = entry_context.get("ta", {})
                    new_rule["news_summary"] = entry_context.get("news", {})
                    new_rule["macro_summary"] = entry_context.get("macro", {})
                # De-dupe: skip if an active rule for this asset already
                # targets (within 0.5%) the same opportunity level, so repeated
                # post-entry runs do not pile up identical rules.
                lvl = float(new_rule["entry_price"])
                duplicate = any(
                    r.get("asset") == asset
                    and r.get("status") == "active"
                    and r.get("rule_type") == "post_entry_opportunity"
                    and abs(float(r.get("entry_price", 0) or 0) - lvl) / lvl <= 0.005
                    for r in rules
                )
                if not duplicate:
                    rules.append(validate_rule(new_rule))
                    _save_condition_rules(rules)

            # v2.0: Regenerate entry report WITH live context + LLM result
            try:
                from src.report.entry_report import generate_entry_report
                ta_data = (entry_context or {}).get("ta", {})
                news_data = (entry_context or {}).get("news", {})
                macro_data = (entry_context or {}).get("macro", {})
                report_notes = (
                    f"**LLM 实时分析 (异步)**\n\n"
                    f"入场价: {entry_price}\n止损: {stop_loss}\n止盈: {take_profit}\n\n"
                    f"**LLM 推理**: {result.get('reasoning', 'N/A')}\n\n"
                    f"**关键风险**: {'; '.join(result.get('key_risks', []))}\n\n"
                    f"**催化剂**: {next_opp.get('desc', 'N/A')}\n\n"
                    f"**下一机会点**: {next_opp.get('level', 0)} ({next_opp.get('direction', 'N/A')})"
                )
                # Build merged context for the report: macro shown as notes since
                # entry_report doesn't have a dedicated macro section
                macro_notes = ""
                fng = macro_data.get("fear_greed", {})
                if fng:
                    macro_notes = f"\n\n**宏观环境**\n- 恐惧贪婪指数: {fng.get('value', '?')} ({fng.get('classification', 'N/A')})"
                report_path = generate_entry_report(
                    asset=asset,
                    side=signal,
                    entry_price=entry_price,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    position_usd=0,
                    ta_indicators=ta_data,
                    news_sentiment=news_data,
                    llm_analysis={"reasoning": result.get("reasoning", "")},
                    extra_notes=report_notes + macro_notes,
                )
                _send_notification(f"📊 入场后分析报告: {report_path}")
            except Exception as e:
                logger.warning(f"Regenerated entry report failed: {e}")

            # Act on suggested level adjustments. A stop suggestion is applied
            # to the live order via move_stop_loss (which itself only moves the
            # stop toward profit and re-attaches atomically). Re-check the live
            # position first so a suggestion arriving after the position closed
            # is discarded rather than acting on a stale snapshot.
            adj_sl = result.get("adjust_stop_loss", 0) or 0
            adj_tp = result.get("adjust_take_profit", 0) or 0
            applied_note = ""
            if adj_sl:
                try:
                    from src.data import okx_trader as _T2
                    live = _T2.get_open_positions_dict()
                    pos = live.get(asset)
                    if not pos:
                        logger.info(f"Post-entry SL suggestion for {asset} discarded: no live position")
                    else:
                        # Directional safety: SHORT stop must stay above price but
                        # below entry (toward profit); LONG stop below price but
                        # above entry. move_stop_loss enforces the same again.
                        side_l = (signal or "").lower()
                        safe = (
                            (side_l == "short" and 0 < adj_sl < entry_price) or
                            (side_l == "long" and entry_price < adj_sl)
                        )
                        contracts = float(pos.get("contracts", 0) or 0)
                        ccxt_side = "buy" if side_l == "short" else "sell"
                        if safe and contracts > 0 and _T2.move_stop_loss(
                                asset, ccxt_side, contracts, float(adj_sl)):
                            applied_note += f"止损已调整为 {adj_sl}（已在交易所生效）\n"
                            stop_loss = float(adj_sl)
                        else:
                            applied_note += f"止损建议 {adj_sl} 未执行（方向不安全或重挂失败，维持原止损）\n"
                except Exception as e:
                    logger.error(f"Post-entry SL apply failed for {asset}: {e}")
                    applied_note += f"止损建议 {adj_sl} 未执行（处理异常，维持原止损）\n"

            if adj_sl or adj_tp:
                msg = f"📊 {asset_name} 入场后分析\n"
                if adj_sl:
                    msg += f"止损: {result.get('adjust_stop_loss', 0)}\n"
                if adj_tp:
                    # TP edits are not auto-executed (no dedicated safe re-attach
                    # path yet); report as advisory only.
                    msg += f"止盈建议（未自动执行）: {take_profit} → {adj_tp}\n"
                if applied_note:
                    msg += applied_note
                risks = result.get("key_risks", [])
                if risks:
                    msg += f"风险: {'; '.join(risks[:2])}\n"
                msg += f"下一机会: {next_opp.get('level', 'N/A')} ({next_opp.get('direction', 'N/A')})"
                _send_notification(msg)

    except Exception as e:
        logger.error(f"Post-entry LLM analysis failed for {asset}: {e}")


def _post_exit_llm_analysis(asset: str, side: str, entry_price: float,
                              exit_price: float, pnl_usd: float, pnl_pct: float,
                              exit_kind: str = "local_stop_or_target",
                              stop_loss: float = 0.0, take_profit: float = 0.0):
    """Post-exit single-asset LLM analysis.

    Called AFTER a position is closed (stop-loss, take-profit, or an
    exchange-side fill reconciled locally). Two weighted jobs:
      (>=50%) diagnose THIS exit — what broke the thesis (esp. a stop-loss):
              which level was hit, what market structure/news invalidated it.
      (<=50%) produce the next trade plan with concrete levels.
    The fresh rule it writes is source=llm and re-enters normal monitoring,
    so the asset does not go dormant until the next weekly run.
    """
    try:
        from src.utils.config import get_settings
        from openai import OpenAI
        import json as _json
        import re
        from src.report.entry_report import generate_entry_report

        settings = get_settings()
        if not settings.openai_api_key or not settings.openai_base_url:
            return

        client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url, timeout=60)
        asset_name = _asset_name(asset)
        pnl_sign = "盈利" if pnl_usd >= 0 else "亏损"
        exit_label = "止损" if "stop" in exit_kind else ("止盈" if "target" in exit_kind else "平仓")

        prompt = f"""你是一名交易员，正在复盘刚平仓的 {asset_name} ({asset})。

本次交易事实:
方向: {side}（buy=做多 / sell=做空）
入场价: {entry_price}
平仓价: {exit_price}
原定止损: {stop_loss or '未知'}
原定止盈: {take_profit or '未知'}
本次浮动盈亏: {pnl_pct*100:+.2f}% (${pnl_usd:+.2f}) {pnl_sign}
平仓类型: {exit_label}

分析权重要求（务必遵守）:
本次平仓结果的复盘诊断必须占你分析内容的一半以上（≥50%），尤其是被止损时，要讲清楚是什么破坏了开仓逻辑。
然后才是下一次机会，篇幅不超过一半。

请用中文完成两部分:
第一部分（重点，≥50%）本次{exit_label}复盘:
1. 价格触及的是止损还是止盈？相对入场价朝不利/有利方向走了多少？
2. 是什么破坏了原开仓逻辑（趋势反转、关键支撑阻力被突破、假突破插针、宏观/新闻催化剂、止损设得过近被正常波动扫出等），给出最可能的具体原因。
3. 原止损/止盈位设置是否合理，本次结果对后续该资产的点位设置有什么教训。
第二部分（≤50%）下一次机会:
4. 用 entry_plans 给出你认可的全部入场方案（可以1个或多个，方向可不同），每个方案含具体入场价、止损、止盈和触发情景。若当前无清晰机会，返回空数组。
5. 每个方案可带 confirm 复合确认（单个对象或对象数组，数组=AND全部满足），只能从白名单选type：
   volume_surge(量能,带volume_ratio倍数)、retest(回踩,带break_level)、
   bearish_engulfing(看跌吞没,仅SHORT)、bullish_engulfing(看涨吞没,仅LONG)、
   long_upper_shadow(长上影滞涨,仅SHORT,带shadow_mult)、long_lower_shadow(长下影探底,仅LONG,带shadow_mult)、
   bearish_divergence(顶背离,仅SHORT)、bullish_divergence(底背离,仅LONG)。
   无附加确认时 confirm 给 null。例如跌破支撑放量回抽：[{{"type":"volume_surge","volume_ratio":1.5}},{{"type":"retest","break_level":55000}}]。
6. 点位质量硬性自检（不达标就重新给，直到达标再输出）：盈亏比=|入场-止盈|/|止损-入场|必须≥1.5；止损距入场必须在1%~10%之间；每个方案只输出最终确定的一套 entry/stop_loss/take_profit，禁止给"修改前+修改后"两套数或在desc里写备用价格，修正过程写进reasoning。

只输出JSON:
{{"close_reason": "string(中文，本次{exit_label}的具体原因诊断，要具体不要空话)",
  "thesis_failure": "string(中文，是什么破坏了开仓逻辑)",
  "entry_plans": [
    {{"direction": "LONG/SHORT", "entry": float, "stop_loss": float, "take_profit": float,
      "desc": "string(中文，触发情景)", "confirm": null}}
  ],
  "key_risks": ["string"], "reasoning": "string(中文，完整复盘，前半段讲本次平仓，后半段讲下次机会)"}}"""

        resp = client.chat.completions.create(
            model=settings.openai_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=2500,
            extra_body={"reasoning": {"enabled": False}},
        )

        raw = resp.choices[0].message.content
        if not raw or not raw.strip():
            logger.warning(f"Post-exit LLM returned empty content for {asset}, skipping")
            return
        match = re.search(r'\{[\s\S]*\}', raw)
        if not match:
            logger.warning(f"Post-exit LLM returned no JSON for {asset}")
            return
        try:
            result = _json.loads(match.group(0))
        except _json.JSONDecodeError:
            from json_repair import repair_json
            result = _json.loads(repair_json(match.group(0)))
            logger.info(f"Post-exit JSON recovered via json_repair for {asset}")

        # Generate post-exit report HTML
        try:
            report_path = generate_entry_report(
                asset=asset,
                side=side,
                entry_price=entry_price,
                stop_loss=0,
                take_profit=0,
                position_usd=0,
                extra_notes=f"**平仓后 LLM 分析**\n\n"
                            f"平仓价: {exit_price}\n"
                            f"本次盈亏: {pnl_pct*100:+.2f}% (${pnl_usd:+.2f}) {pnl_sign}\n\n"
                            f"**平仓原因**: {result.get('close_reason', 'N/A')}\n\n"
                            f"**下次机会点**:\n"
                            f"  方向: {result.get('next_direction', 'N/A')}\n"
                            f"  入场价: {result.get('next_entry_price', 0)}\n"
                            f"  止盈: {result.get('next_take_profit', 0)}\n"
                            f"  止损: {result.get('next_stop_loss', 0)}\n"
                            f"  说明: {result.get('next_opportunity_desc', 'N/A')}\n\n"
                            f"**关键风险**: {', '.join(result.get('key_risks', []))}\n\n"
                            f"**LLM 推理**: {result.get('reasoning', '')}",
            )
            _send_notification(f"📊 {asset_name} 平仓分析报告: {report_path}")
        except Exception as e:
            logger.warning(f"Post-exit report generation failed: {e}")

        # Add next opportunity as new condition rule(s). Prefer the multi-plan
        # entry_plans array; fall back to the legacy single-plan fields so an
        # older LLM response still yields one rule.
        from src.agents.fusion_agent import _sanitize_entry_plans
        plans = _sanitize_entry_plans(result.get("entry_plans"))
        if not plans:
            legacy_entry = result.get("next_entry_price", 0) or 0
            legacy_dir = result.get("next_direction", "HOLD")
            if legacy_entry > 0 and legacy_dir in ("LONG", "SHORT"):
                plans = _sanitize_entry_plans([{
                    "direction": legacy_dir,
                    "entry": float(legacy_entry),
                    "stop_loss": float(result.get("next_stop_loss", 0) or 0),
                    "take_profit": float(result.get("next_take_profit", 0) or 0),
                    "desc": result.get("next_opportunity_desc", ""),
                    "confirm": None,
                }])
        if plans:
            # Re-read + merge like other async writers to avoid clobbering rule
            # status changes made by the main monitor cycle (the 22-rule race).
            rules = _load_condition_rules()
            # Drop stale same-asset post-exit opportunities within 0.5% of any
            # new plan entry.
            new_entries = [float(p["entry"]) for p in plans]
            for existing in rules:
                if (existing.get("asset") == asset
                        and existing.get("rule_type") == "post_exit_opportunity"
                        and existing.get("status") == "active"):
                    ex_price = float(existing.get("entry_price", 0) or 0)
                    if any(ex_price > 0 and abs(ex_price - ne) / max(ne, 1e-9) < 0.005
                           for ne in new_entries):
                        existing["status"] = "superseded"
                        existing["superseded_at"] = datetime.now().isoformat()
                        existing["superseded_reason"] = "replaced_by_newer_post_exit_plan"
            from src.utils.rule_validator import make_rule_id
            diag = result.get("thesis_failure", "") or result.get("close_reason", "")
            for p in plans:
                next_rule = {
                    "asset": asset,
                    "signal": p["direction"],
                    "entry_price": round(float(p["entry"]), 4),
                    "stop_loss": round(float(p["stop_loss"] or 0), 4),
                    "take_profit": round(float(p["take_profit"] or 0), 4),
                    "position_usd": 0,
                    "confidence": 50,
                    "rule_type": "post_exit_opportunity",
                    "source": "llm",
                    "rule_id": make_rule_id(asset),
                    "condition_desc": p.get("desc", ""),
                    "confirm": p.get("confirm"),
                    "llm_reasoning": (f"[平仓诊断] {diag} | [下次计划] {result.get('reasoning', '')}")[:400],
                    "created_at": datetime.now().isoformat(),
                    "status": "active",
                    "expires_at": None,
                }
                rules.append(validate_rule(next_rule))
            _save_condition_rules(rules)
            logger.info(f"Post-exit LLM added {len(plans)} next-opportunity rule(s) for {asset}")

            # Telegram summary
            plan_lines = "\n".join(
                f"  {p['direction']} 入场{p['entry']} / 止盈{p['take_profit']} / 止损{p['stop_loss']}"
                + ("（含复合确认）" if p.get("confirm") else "")
                for p in plans)
            _send_notification(
                f"🎯 {asset_name} 下次机会点（{len(plans)}套）\n{plan_lines}"
            )
        else:
            logger.info(f"Post-exit LLM: no next opportunity for {asset}")

    except Exception as e:
        logger.error(f"Post-exit LLM analysis failed for {asset}: {e}")


def _check_news_sentiment() -> dict | None:
    """Fetch and analyze news sentiment per-asset. Returns None if no extreme sentiment.

    v2.0: Splits articles by asset keywords, runs FinBERT on each,
    and triggers per-asset alerts when sentiment is extreme.
    """
    try:
        from src.data.news_fetcher import get_articles_for_asset, ASSET_KEYWORDS
        articles = fetch_rss_articles(days=1)
        if not articles:
            return None

        articles = analyze_articles_batch(articles)

        # Check per-asset sentiment
        asset_alerts = {}
        for asset in ASSETS:
            asset_articles = get_articles_for_asset(articles, asset)
            if len(asset_articles) < 3:
                continue
            agg = aggregate_sentiment(asset_articles)
            if agg.get("extreme"):
                asset_alerts[asset] = agg

        if asset_alerts:
            result = aggregate_sentiment(articles)
            result["asset_alerts"] = asset_alerts
            logger.warning(f"Extreme news sentiment: global={result.get('sentiment')}, assets={list(asset_alerts.keys())}")
            return result

        return None
    except Exception as e:
        logger.debug(f"News check failed: {e}")
        return None


def _filter_stale_rules(rules: list[dict], prices: dict[str, float], max_dev: float = 0.30) -> list[dict]:
    """Deactivate rules whose entry target is wildly off the live price.

    Rules generated in another environment (demo vs live) or left over from a
    previous run can reference prices the market is nowhere near, and an
    opportunity rule would otherwise fire immediately on the wrong side.
    A rule deviating more than ``max_dev`` (30%) is marked stale once and
    skipped until a fresh weekly/LLM run replaces it.
    """
    changed = False
    for rule in rules:
        if rule.get("status") != "active":
            continue
        asset = rule.get("asset")
        entry = float(rule.get("entry_price", 0) or 0)
        current = prices.get(asset)
        if not entry or not current:
            continue
        if abs(current - entry) / entry > max_dev:
            rule["status"] = "stale"
            rule["stale_reason"] = f"entry {entry} deviates >{max_dev:.0%} from live {current}"
            changed = True
            logger.warning(
                "Rule marked stale: %s %s entry=%s live=%s",
                asset, rule.get("signal"), entry, current,
            )
            _send_notification(
                f"⚠️ 规则已停用（价位过期）: {asset} {rule.get('signal')} "
                f"目标{entry} vs 现价{current}"
            )
    if changed:
        _save_condition_rules(rules)
    return rules


# Throttle per-asset re-evaluation so a whipsawing price cannot spam LLM calls.
_REEVAL_COOLDOWN_SEC = 6 * 3600
_last_reeval: dict[str, float] = {}


def _reevaluate_asset(asset: str, current: float) -> list[dict]:
    """Re-run a single-asset LLM analysis and return fresh condition rules.

    Uses the same Judge as the weekly flow on live klines. Returns an empty
    list on any failure so the monitor never trades off a broken re-evaluation.
    """
    import time
    now = time.time()
    if now - _last_reeval.get(asset, 0) < _REEVAL_COOLDOWN_SEC:
        logger.info(f"Re-eval cooldown active for {asset}, skipping")
        return []
    _last_reeval[asset] = now
    try:
        from src.data.fetcher import fetch_klines
        from src.agents.ta_agent import analyze_ta
        from src.agents.fusion_agent import _llm_fusion_judge
        from src.utils.rule_validator import build_rule

        okx_symbol = asset.replace("USDT", "/USDT:USDT")
        df = fetch_klines(okx_symbol, "1d", 100)
        if df is None or len(df) < 30:
            return []
        ta_signal, ta_details = analyze_ta(asset, df)
        recent_high = float(df["high"].tail(20).max())
        recent_low = float(df["low"].tail(20).min())
        res = _llm_fusion_judge(
            ta_signal, None, {}, ta_details, [], None, None,
            current_price=current, recent_high=recent_high, recent_low=recent_low,
            asset_name=asset,
        )
        if not res or res.get("_error"):
            logger.warning(f"Re-eval LLM failed for {asset}")
            return []
        plans = res.get("entry_plans", [])
        new_rules = []
        for plan in plans:
            r = build_rule(
                asset, plan.get("direction", ""), plan.get("entry", 0),
                plan.get("stop_loss", 0), plan.get("take_profit", 0),
                "opportunity_rally_sell" if plan.get("direction") == "SHORT" else "opportunity_dip_buy",
                source="llm", confirm=plan.get("confirm"),
                condition_desc=plan.get("desc", ""), confidence=res.get("confidence", 0),
                extra={"llm_reasoning": res.get("llm_reasoning", ""), "reevaluated": True},
            )
            if r:
                new_rules.append(r)
        logger.info(f"Re-eval produced {len(new_rules)} fresh rules for {asset}")
        return new_rules
    except Exception as e:
        logger.error(f"Re-evaluate failed for {asset}: {e}")
        return []


def _expire_invalidated_rules(rules: list[dict], prices: dict[str, float]) -> list[dict]:
    """Mark rules expired once price has crossed their TP/SL without entry,
    then request a fresh single-asset LLM analysis to replace them (D).
    """
    from src.utils.rule_validator import is_rule_invalidated
    changed = False
    for rule in rules:
        if rule.get("status") != "active":
            continue
        asset = rule.get("asset")
        current = prices.get(asset)
        if not current or not is_rule_invalidated(rule, current):
            continue
        rule["status"] = "expired"
        rule["expired_reason"] = f"price {current} crossed TP/SL before entry"
        rule["expired_at"] = datetime.now().isoformat()
        changed = True
        logger.warning(f"Rule EXPIRED (target crossed pre-entry): {asset} {rule.get('signal')} live={current}")
        _send_notification(
            f"⏹ 规则失效并重评: {asset} 现价{current} 已越过止盈/止损（未开仓）"
        )
        fresh = _reevaluate_asset(asset, current)
        if fresh:
            rules.extend(fresh)
            changed = True
    if changed:
        _save_condition_rules(rules)
    return rules


# ---- v2.1 automated position management (add / reduce / move-stop / exit) ----
_POSITION_REEVAL_COOLDOWN_SEC = 8 * 3600
_last_position_reeval: dict[str, float] = {}
# Re-evaluate when price comes within this band of SL/TP, before a hard trigger.
EXIT_WARN_BAND = 0.015
# Stop may only be relaxed up to this multiple of ATR and toward profit.
MAX_STOP_RELAX_ATR = 2.0


def _position_llm_action(asset: str, pos: dict, current: float) -> dict | None:
    """Single-asset LLM review of an open position. Returns an action dict.

    Actions: HOLD / ADD / REDUCE / CLOSE_NOW / MOVE_STOP. Designed to call the
    LLM for just this one asset (never a full 11-asset run) to save tokens.
    """
    import time
    now = time.time()
    if now - _last_position_reeval.get(asset, 0) < _POSITION_REEVAL_COOLDOWN_SEC:
        return None
    _last_position_reeval[asset] = now
    try:
        from src.utils.config import get_settings
        from openai import OpenAI
        import json as _json, re as _re

        settings = get_settings()
        if not settings.openai_api_key or not settings.openai_base_url:
            return None
        client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url, timeout=60)
        side = pos.get("side", "")
        entry = pos.get("entry_price", 0)
        sl = pos.get("stop_loss", 0)
        tp = pos.get("take_profit", 0)
        pnl_pct = ((current - entry) / entry) if side == "long" else ((entry - current) / entry)

        prompt = f"""你是交易员，管理一个已开仓的 {asset} 持仓。
方向: {side}，入场价: {entry}，现价: {current}，浮动盈亏: {pnl_pct:+.2%}
止损: {sl}，止盈: {tp}

基于当前价位与上述水平，输出唯一JSON对象决定管理动作：
{{"action": "HOLD|ADD|REDUCE|CLOSE_NOW|MOVE_STOP",
  "reduce_fraction": 0.0到1.0的小数(仅REDUCE时,表示平仓比例),
  "new_stop_loss": 浮点数或0(仅MOVE_STOP时),
  "reasoning": "中文理由"}}
规则：加仓(ADD)只在趋势延续且浮盈时；减仓(REDUCE)给明确比例；移动止损只能向盈利方向、不得扩大亏损；不确定就HOLD。只输出JSON。"""

        resp = client.chat.completions.create(
            model=settings.openai_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1, max_tokens=1500,
            extra_body={"reasoning": {"enabled": False}},
        )
        raw = resp.choices[0].message.content
        if not raw or not raw.strip():
            return None
        m = _re.search(r'\{[\s\S]*\}', raw)
        if not m:
            return None
        action = _json.loads(m.group(0))
        action["_pnl_pct"] = pnl_pct
        return action
    except Exception as e:
        logger.error(f"Position LLM re-eval failed for {asset}: {e}")
        return None


def _manage_open_positions(okx_positions: dict, prices: dict[str, float], psm):
    """Event-driven, single-asset position management.

    Triggers a per-asset LLM review when price nears SL/TP or the 8h cooldown
    has elapsed, then executes the returned action within hard safety limits.
    """
    from src.data import okx_trader as T

    for asset, pos in okx_positions.items():
        current = prices.get(asset)
        if not current:
            continue
        entry = float(pos.get("entry_price", 0) or 0)
        sl = float(pos.get("stop_loss", 0) or 0)
        tp = float(pos.get("take_profit", 0) or 0)
        side = pos.get("side", "long")
        sm = psm.get(asset)

        # Event gate: near exit band, or cooldown elapsed for a timed review.
        near_exit = False
        if sl:
            near_exit = near_exit or abs(current - sl) / sl <= EXIT_WARN_BAND
        if tp:
            near_exit = near_exit or abs(current - tp) / tp <= EXIT_WARN_BAND
        import time
        cooled = (time.time() - _last_position_reeval.get(asset, 0)) >= _POSITION_REEVAL_COOLDOWN_SEC
        if not (near_exit or cooled):
            continue

        action = _position_llm_action(asset, pos, current)
        if not action:
            continue

        # Race guard: the LLM call takes time. The OKX protective SL/TP is a
        # live conditional order and can fill while we are waiting. Re-check
        # the authoritative exchange position before acting; if it is gone,
        # this analysis is stale and must be discarded (the reconcile path /
        # post-exit analysis owns that asset now), never applied to nothing.
        try:
            if asset not in T.get_open_positions_dict():
                logger.info(f"Discarding stale position action {action.get('action')} for {asset}: position closed during LLM call")
                continue
        except Exception as e:
            logger.error(f"Post-LLM position recheck failed for {asset}: {e}; skipping action for safety")
            continue

        kind = action.get("action", "HOLD")
        logger.info(f"Position action for {asset}: {kind} ({action.get('reasoning','')[:120]})")

        if kind == "HOLD":
            continue

        if kind == "CLOSE_NOW":
            if T.close_position(asset):
                _send_notification(f"🧠 LLM决策平仓: {asset} @ {current}\n{action.get('reasoning','')}")
            continue

        if kind == "REDUCE":
            frac = min(max(float(action.get("reduce_fraction", 0) or 0), 0.0), 1.0)
            if frac <= 0:
                continue
            order = T.reduce_position(asset, frac)
            if order:
                _send_notification(f"✂️ LLM减仓 {frac:.0%}: {asset} @ {current}")
                if frac >= 0.999:
                    sm.set_closing("llm_reduce_full"); sm.set_closed()
            continue

        if kind == "ADD":
            # Hard caps: at most one add-on, total notional <= 2x base, and
            # only when the position is in profit (trend continuation).
            if getattr(sm, "add_count", 0) >= 1:
                logger.info(f"ADD skipped for {asset}: 2x cap reached")
                continue
            if action.get("_pnl_pct", 0) <= 0:
                logger.info(f"ADD skipped for {asset}: not in profit")
                continue
            base = float(getattr(sm, "base_notional", 0) or sm.position_usd or 0)
            add_usd = min(base, float(sm.position_usd or base))
            order_side = "buy" if side == "long" else "sell"
            order = T.add_to_position(asset, order_side, add_usd)
            if order:
                sm.record_add(add_usd)
                _save_state(psm)
                _send_notification(f"➕ LLM加仓: {asset} +{add_usd:.1f}U @ {current}（累计≤2倍）")
            continue

        if kind == "MOVE_STOP":
            new_sl = float(action.get("new_stop_loss", 0) or 0)
            if new_sl <= 0:
                continue
            # Only allow moves toward profit; reject any loss-widening stop.
            if side == "long" and not (entry < new_sl):
                logger.info(f"MOVE_STOP rejected for long {asset}: must be above entry")
                continue
            if side == "short" and not (0 < new_sl < entry):
                logger.info(f"MOVE_STOP rejected for short {asset}: must be below entry")
                continue
            contracts = float(pos.get("contracts", 0) or 0)
            ccxt_side = "buy" if side == "short" else "sell"
            if T.move_stop_loss(asset, ccxt_side, contracts, new_sl):
                sm.update_stop_loss(new_sl)
                _save_state(psm)
                _send_notification(f"🛡 止损移动: {asset} → {new_sl}（仅向盈利方向）")
            else:
                # Re-attach failed: flatten to avoid an unprotected position.
                logger.critical(f"Stop re-attach failed for {asset}; emergency close")
                T.close_position(asset)
                _send_notification(f"🚨 止损重挂失败，保护性平仓: {asset}")
            continue


def _reconcile_positions(okx_positions: dict, psm: PortfolioStateMachine):
    """Reconcile local state machine with authoritative exchange positions.

    A missing position must be confirmed by TWO independent full snapshots and
    one instrument-specific query. OKX network failures or rate limits used to
    be swallowed as an empty position list, which caused every local HOLDING
    state to be falsely marked closed. Any uncertain result now skips the cycle.
    """
    candidates = []
    for asset, sm in psm.assets.items():
        if sm.state in (PositionState.HOLDING, PositionState.PENDING) and asset not in okx_positions:
            candidates.append((asset, sm))

    if not candidates:
        return []

    logger.warning(
        "Reconcile found %d locally-open asset(s) absent from first snapshot; starting confirmation",
        len(candidates))
    time.sleep(3)
    try:
        second_snapshot = get_open_positions_dict(raise_on_error=True, retries=3)
    except Exception as e:
        logger.error("Reconcile aborted: second position snapshot unavailable: %s", e)
        _send_notification("⚠️ 持仓对账跳过：OKX 持仓接口异常，未更改任何本地持仓状态")
        return []

    reconciled = []
    closed_meta = []
    for asset, sm in candidates:
        if asset in second_snapshot:
            logger.warning("Reconcile cancelled for %s: position present in second snapshot", asset)
            continue

        try:
            direct_position = fetch_position_for_asset(asset, retries=2)
        except Exception as e:
            logger.error("Reconcile skipped for %s: instrument query failed: %s", asset, e)
            continue

        if direct_position is not None:
            logger.warning("Reconcile cancelled for %s: direct instrument query found position", asset)
            continue

        entry = getattr(sm, "entry_price", 0) or 0
        side = getattr(sm, "side", "") or ""
        sl = getattr(sm, "stop_loss", 0) or 0
        tp = getattr(sm, "take_profit", 0) or 0
        logger.warning(
            f"RECONCILE CONFIRMED: {asset} absent on two snapshots and direct query; marking closed.")
        try:
            sm.set_closing("exchange_side_fill_reconcile_confirmed")
            sm.set_closed()
        except Exception as e:
            logger.error(f"Reconcile state update failed for {asset}: {e}")
            continue
        reconciled.append(asset)
        closed_meta.append({"asset": asset, "entry": entry, "side": side, "sl": sl, "tp": tp})
        _send_notification(
            f"🔄 持仓对账（二次确认）: {asset}\n"
            f"两次全量快照与单标的查询均确认交易所无持仓，本地状态同步为平仓。\n"
            f"原入场价: {entry}"
        )

    if reconciled:
        _save_state(psm)
        # Run the same single-asset post-exit analysis asynchronously and let it
        # write a fresh active rule. This only starts after triple confirmation.
        import threading
        for meta in closed_meta:
            threading.Thread(
                target=_run_post_exit_for_reconcile,
                args=(meta,),
                daemon=True,
            ).start()
    return reconciled


def _run_post_exit_for_reconcile(meta: dict):
    """Post-exit LLM analysis for a position closed by an exchange-side order.

    The exact fill price/P&L are not returned by the reconcile snapshot, so the
    review is driven by the recorded entry/SL/TP and current price; its main job
    is diagnosing why the stop/target was hit and producing the next plan.
    """
    asset = meta["asset"]
    try:
        prices = fetch_prices_batch()
        exit_price = float(prices.get(asset, 0) or 0)
        entry = float(meta.get("entry", 0) or 0)
        side = meta.get("side", "")
        pnl_pct = 0.0
        if entry > 0 and exit_price > 0:
            pnl_pct = (exit_price - entry) / entry
            if side == "sell":
                pnl_pct = -pnl_pct
        # Approximate dollar P&L is unknown without notional; pass 0 and let
        # the LLM focus on the directional outcome and exit diagnosis.
        _post_exit_llm_analysis(
            asset, side or "unknown", entry, exit_price, 0.0, pnl_pct,
            exit_kind="exchange_side_stop_or_target",
            stop_loss=meta.get("sl", 0), take_profit=meta.get("tp", 0),
        )
    except Exception as e:
        logger.error(f"Reconcile post-exit analysis failed for {asset}: {e}")


def _drain_entry_queue(psm: PortfolioStateMachine, prices: dict[str, float]):
    """Fill freed position slots from the entry queue (plan A).

    Runs after reconciliation each cycle. When a slot is open, take the
    highest-confidence queued LLM signal whose asset is not already held and
    whose original rule is still active, then open it through the normal
    guarded entry path. Stale queued items (rule no longer active / asset now
    held) are pruned rather than filled.
    """
    queue = _load_entry_queue()
    if not queue:
        return
    rules = {r.get("rule_id"): r for r in _load_condition_rules()}
    live = get_open_positions_dict()
    kept: list[dict] = []
    # Highest confidence first; stable order keeps earlier signals ahead on ties.
    for item in sorted(queue, key=lambda q: q.get("confidence", 0), reverse=True):
        rule = item.get("rule", {})
        asset = rule.get("asset")
        rid = rule.get("rule_id")
        disk_rule = rules.get(rid)

        # Prune: rule superseded/expired/triggered, or asset already holding.
        if disk_rule is None or disk_rule.get("status") != "active":
            logger.info(f"Queue prune (rule no longer active): {asset}")
            continue
        if asset in live or psm.get(asset).state in (PositionState.HOLDING, PositionState.PENDING):
            logger.info(f"Queue prune (asset now held): {asset}")
            continue
        # Re-check capacity after every fill: one freed slot must open exactly
        # one position, not drain the whole queue in a single cycle.
        if not psm.can_open_new():
            kept.append(item)  # still full; retain for a later cycle
            continue

        current = prices.get(asset) or item.get("queued_price")
        logger.info(f"Filling queued entry: {asset} confidence={item.get('confidence')}")
        _handle_entry_trigger(disk_rule, current, psm)
        # The entry path flips this asset's state machine to HOLDING, so the
        # next iteration's can_open_new() reflects the slot just consumed.
        # Refresh live view so subsequent queue items see the slot just used.
        try:
            live = get_open_positions_dict()
        except Exception:
            pass

    _save_entry_queue(kept)


def _monitor_cycle(psm: PortfolioStateMachine):
    """Run one monitoring cycle."""
    settings = get_settings()

    # 1. Fetch current prices for all assets
    prices = fetch_prices_batch()
    if not prices:
        logger.warning("No prices fetched, skipping cycle")
        return

    # 2. Get current open positions from OKX. An API failure must not become
    # an empty-wallet signal; skip state-changing steps until a snapshot works.
    try:
        okx_positions = get_open_positions_dict(raise_on_error=True, retries=3)
    except Exception as e:
        logger.error(f"Position snapshot unavailable, skipping reconcile/entry cycle: {e}")
        _send_notification("⚠️ OKX 持仓接口异常：本轮跳过对账与开仓，避免误判平仓")
        return

    # 2.5 Reconcile: exchange-side SL/TP fills close positions without the
    # local SL/TP check seeing them; sync the state machine before anything else.
    try:
        _reconcile_positions(okx_positions, psm)
    except Exception as e:
        logger.error(f"Position reconcile failed: {e}")

    # 2.55 Cash management — ensure liquidity BEFORE entries. If the entry
    # queue is non-empty or trading free cash is under the cushion, recall
    # funds from flexible Earn (funding first, then Earn redemption) so an
    # entry signal is never starved. Surplus is swept to Earn at cycle end.
    try:
        queue = _load_entry_queue()
        free_cash = cash_manager.trading_free_usdt()
        if queue or free_cash < cash_manager.BUFFER_USDT:
            # Reserve enough for one full new position (15% of equity) when a
            # signal is queued; otherwise just top back up to the cushion.
            target = free_cash
            if queue:
                from src.data.okx_trader import get_balance
                bal = get_balance()
                tot = bal.get("total", {})
                equity = float(tot.get("USDT", 0) or 0) if isinstance(tot, dict) else float(tot or 0)
                target = max(cash_manager.BUFFER_USDT, equity * 0.15)
            liq = cash_manager.ensure_liquidity(target)
            if liq.get("action") == "recall":
                _send_notification(
                    f"💸 调仓: 赎回赚币补充交易保证金，可用 {round(liq.get('free', 0), 2)} USDT"
                )
    except Exception as e:
        logger.error(f"Cash ensure_liquidity failed: {e}")

    # 2.6 Plan A: if a slot just freed, fill it from the queued LLM signals.
    try:
        _drain_entry_queue(psm, prices)
    except Exception as e:
        logger.error(f"Entry queue drain failed: {e}")

    # 3. Check entry conditions
    rules = _load_condition_rules()
    if rules:
        rules = _filter_stale_rules(rules, prices)
        rules = _expire_invalidated_rules(rules, prices)
        entry_triggers = check_entry_conditions(rules, prices)
        for trigger in entry_triggers:
            _handle_entry_trigger(trigger, trigger["trigger_price"], psm)
        # Save updated rules
        _save_condition_rules(rules)

    # 4. LLM-driven position management (add/reduce/move-stop) BEFORE the
    # hard SL/TP mechanical exit, so a near-touch gets a single-asset review.
    if okx_positions:
        try:
            _manage_open_positions(okx_positions, prices, psm)
        except Exception as e:
            logger.error(f"Position management cycle failed: {e}")
        # Refresh positions in case a reduce/close changed them.
        try:
            okx_positions = get_open_positions_dict(raise_on_error=True, retries=2)
        except Exception as e:
            logger.error(f"Post-management position refresh failed; retaining previous snapshot: {e}")

    # 5. Check stop-loss/take-profit for holding positions
    if okx_positions:
        exit_triggers = check_stop_loss_take_profit(okx_positions, prices)
        for trigger in exit_triggers:
            _handle_exit_trigger(trigger, psm)

    # 6. Check trailing stop
    if okx_positions:
        trailing = check_trailing_stop(okx_positions, prices)
        for adj in trailing:
            logger.info(f"Trailing stop update: {adj}")
            # Note: actual stop-loss update on OKX requires canceling and re-placing order

    # 6. Check news sentiment (per-asset)
    news_result = _check_news_sentiment()
    if news_result:
        asset_alerts = news_result.get("asset_alerts", {})
        msg_lines = [
            f"📰 紧急新闻情绪!",
            f"整体: {news_result.get('sentiment', 'N/A')} (polarity={news_result.get('avg_polarity', 0):+.2f})",
        ]
        for asset, agg in asset_alerts.items():
            name = _asset_name(asset)
            msg_lines.append(
                f"  {name}: {agg.get('sentiment','?')} pol={agg.get('avg_polarity',0):+.2f} "
                f"(正{agg.get('positive_count',0)}/负{agg.get('negative_count',0)})"
            )
        # Log only, don't spam Telegram for news alerts
        logger.info(f"News sentiment alert: {msg_lines}")

        # v2.0: For each alerted asset, add emergency condition rule
        rules = _load_condition_rules()
        for asset, agg in asset_alerts.items():
            sentiment = agg.get("sentiment", "NEUTRAL")
            polarity = agg.get("avg_polarity", 0)
            # Only add emergency rule if not already covered
            has_rule = any(r.get("asset") == asset and r.get("status") == "active" for r in rules)
            if not has_rule and sentiment in ("BULLISH", "BEARISH"):
                prices_now = prices
                current = prices_now.get(asset, 0)
                if current > 0:
                    if sentiment == "BULLISH":
                        emergency_signal = "LONG"
                        entry = round(current * 0.98, 4)  # 2% dip
                        sl = round(current * 0.96, 4)
                        tp = round(current * 1.05, 4)
                    else:
                        emergency_signal = "SHORT"
                        entry = round(current * 1.02, 4)  # 2% rally
                        sl = round(current * 1.04, 4)
                        tp = round(current * 0.95, 4)
                    rules.append(validate_rule({
                        "asset": asset,
                        "signal": emergency_signal,
                        "entry_price": entry,
                        "stop_loss": sl,
                        "take_profit": tp,
                        "position_usd": 0,
                        "confidence": min(int(abs(polarity) * 100), 80),
                        "rule_type": "news_triggered",
                        "condition_desc": f"新闻情绪触发: {sentiment} (polarity={polarity:+.2f})",
                        "created_at": datetime.now().isoformat(),
                        "status": "active",
                        "expires_at": None,
                    }))
                    logger.info(f"News-triggered rule added: {asset} {emergency_signal} @ {entry}")
        _save_condition_rules(rules)

    # 7. Save state
    _save_state(psm)

    # 7.5 Cash management — sweep trading surplus above the 20U cushion into
    # flexible Earn. Skipped (and cooldown reset) when entries are queued so
    # queued signals keep their cash available. Best-effort: never blocks.
    try:
        queue_size = len(_load_entry_queue())
        sweep = cash_manager.sweep_surplus(queue_size=queue_size)
        if sweep:
            logger.info(f"Cash sweep: {sweep}")
            _send_notification(
                f"💰 调仓: {sweep['amt']} USDT 闲置资金已申购活期赚币，"
                f"交易账户保留 {round(sweep['trading_free_after'], 2)} USDT 缓冲"
            )
    except Exception as e:
        logger.error(f"Cash sweep failed: {e}")

    # 8. Heartbeat log
    holding = psm.holding_count()
    pending = psm.pending_count()
    logger.info(f"Cycle complete: {holding} holding, {pending} pending, {len(prices)} prices")


def _signal_handler(signum, frame):
    """Graceful shutdown."""
    global _running
    logger.info(f"Signal {signum} received, shutting down...")
    _running = False


def main():
    """Main daemon loop."""
    _setup_logging()
    settings = get_settings()

    logger.info("=" * 50)
    logger.info("BTC/Gold Weekly Monitor Daemon v2.0")
    logger.info(f"Poll interval: {settings.monitor_interval_seconds}s")
    logger.info("=" * 50)

    # Register signal handlers
    sig.signal(sig.SIGINT, _signal_handler)
    sig.signal(sig.SIGTERM, _signal_handler)

    # Load state
    psm = _load_state()
    logger.info(f"Loaded state: {psm.holding_count()} holding, {psm.pending_count()} pending")

    logger.info("Monitor daemon started")

    # Main loop
    while _running:
        try:
            _monitor_cycle(psm)
        except Exception as e:
            logger.error(f"Monitor cycle error: {e}", exc_info=True)

        # Sleep in small increments to allow graceful shutdown
        sleep_remaining = settings.monitor_interval_seconds
        while sleep_remaining > 0 and _running:
            time.sleep(min(sleep_remaining, 5))
            sleep_remaining -= 5

    logger.info("Monitor daemon stopped")


if __name__ == "__main__":
    main()