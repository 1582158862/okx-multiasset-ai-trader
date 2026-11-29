"""Telegram Bot report push — operation-only."""

from src.utils.config import get_settings


def format_telegram_message(report: dict) -> str:
    """本周操作指令，不含分析过程。"""
    btc = report.get("btc", {})
    xau = report.get("xauusd", {})
    risk = report.get("risk_assessment", {})

    sig = report.get("week", "?")
    date_str = report.get("analysis_date", "")
    llm_warning = report.get("llm_warning")

    # 交易对简称
    sig_cn = {"LONG": "做多", "SHORT": "做空", "HOLD": "观望"}
    btc_sig = sig_cn.get(btc.get("signal"), "观望")
    xau_sig = sig_cn.get(xau.get("signal"), "观望")

    lines = [
        f"【{sig} 操作指令】{date_str}",
        "",
    ]

    # BTC
    stop_btc = btc.get("stop_loss", 0) or 0
    if stop_btc == 0:
        stop_btc_str = "无"
    else:
        stop_btc_str = f"{stop_btc:.0f}"
    lines.append(f"BTC/USDT: {btc_sig} 仓位{btc.get('position_pct', 0)}% 止损{stop_btc_str}")

    # XAU
    stop_xau = xau.get("stop_loss", 0) or 0
    if stop_xau == 0:
        stop_xau_str = "无"
    else:
        stop_xau_str = f"{stop_xau:.0f}"
    lines.append(f"XAU/USDT: {xau_sig} 仓位{xau.get('position_pct', 0)}% 止损{stop_xau_str}")

    # 网格策略
    if risk:
        g_btc = risk.get("grid_btc", {})
        g_xau = risk.get("grid_xau", {})
        if g_btc.get("enabled"):
            lines.append(f"BTC网格: 中轴{g_btc.get('center_price', 0):.0f} 层数{g_btc.get('layers', 0)} 每层{g_btc.get('per_layer_usd', 0):.1f}U")
        if g_xau.get("enabled"):
            lines.append(f"XAU网格: 中轴{g_xau.get('center_price', 0):.2f} 层数{g_xau.get('layers', 0)} 每层{g_xau.get('per_layer_usd', 0):.1f}U")

    # 网格策略审核状态
    for g, name in [(risk.get("grid_btc", {}), "BTC"), (risk.get("grid_xau", {}), "XAU")]:
        llm_r = g.get("llm_review")
        if llm_r and llm_r.get("verdict") in ("MODIFY", "REJECT"):
            fb = llm_r.get("auditor_feedback", "")[:50]
            if fb:
                lines.append(f"{name}网格审核反馈: {fb}")

    # LLM 不可用警告
    if llm_warning:
        lines.append("")
        lines.append(llm_warning)

    lines.append("\n以上仅供参考，不构成投资建议")
    return "\n".join(lines)


def send_telegram(report: dict):
    """Send weekly report or monitor notification via Telegram Bot."""
    settings = get_settings()
    if not settings.telegram_bot_token or not settings.telegram_chat_id:
        print("Telegram not configured, skipping...")
        return

    # If this is a monitor notification, send the raw message directly
    if report.get("week") == "MONITOR" and report.get("notification"):
        message = report["notification"]
    else:
        message = format_telegram_message(report)

    url = f"https://api.telegram.org/bot{settings.telegram_bot_token}/sendMessage"
    payload = {
        "chat_id": settings.telegram_chat_id,
        "text": message,
    }
    try:
        resp = __import__("httpx").post(url, json=payload)
        resp.raise_for_status()
        print("Telegram message sent successfully")
    except Exception as e:
        print(f"Telegram send failed: {e}")
