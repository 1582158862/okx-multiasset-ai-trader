"""OKX read-only API for account balance and positions."""

import ccxt

from src.utils.config import get_settings


def get_okx_exchange() -> ccxt.okx:
    """Initialize OKX exchange with credentials."""
    settings = get_settings()
    exchange_config = {
        "apiKey": settings.okx_api_key,
        "secret": settings.okx_secret_key,
        "password": settings.okx_passphrase,
        "enableRateLimit": True,
        "options": {"defaultType": "swap"},
    }
    if settings.ccxt_proxies:
        exchange_config["proxies"] = settings.ccxt_proxies
    exchange = ccxt.okx(exchange_config)
    # Must match okx_trader/fetcher so reads hit the same demo/live account.
    if settings.okx_demo:
        exchange.set_sandbox_mode(True)
    return exchange


def fetch_account_balance() -> dict:
    """Fetch total account balance."""
    exchange = get_okx_exchange()
    balance = exchange.fetch_balance()
    usdt = balance.get("USDT", {})
    return {
        "total": usdt.get("total", 0),
        "free": usdt.get("free", 0),
        "used": usdt.get("used", 0),
    }


def fetch_positions() -> list[dict]:
    """Fetch current open positions."""
    exchange = get_okx_exchange()
    positions = exchange.fetch_positions()
    result = []
    for pos in positions:
        if pos.get("contracts", 0) > 0:
            result.append({
                "symbol": pos.get("symbol"),
                "side": pos.get("side"),
                "contracts": pos.get("contracts"),
                "entry_price": pos.get("entryPrice"),
                "mark_price": pos.get("markPrice"),
                "unrealized_pnl": pos.get("unrealizedPnl", 0),
                "collateral": pos.get("collateral", 0),
            })
    return result


def get_account_snapshot() -> dict:
    """Full account snapshot for weekly report."""
    return {
        "balance": fetch_account_balance(),
        "positions": fetch_positions(),
    }
