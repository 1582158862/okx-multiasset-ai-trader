"""OKX market data fetching via CCXT — v2.0 multi-asset."""

import ccxt
import pandas as pd
import httpx
from typing import Optional

from src.utils.config import get_settings, ASSETS, asset_to_symbol


def get_okx_exchange(trade: bool = False) -> ccxt.okx:
    """Initialize CCXT OKX exchange with proxy. Set trade=True for trading endpoints."""
    settings = get_settings()
    opts: dict = {
        "enableRateLimit": True,
        "options": {"defaultType": "swap"},
    }
    if settings.ccxt_proxies:
        opts["proxies"] = settings.ccxt_proxies
    if settings.okx_api_key and settings.okx_secret_key:
        opts.update({
            "apiKey": settings.okx_api_key,
            "secret": settings.okx_secret_key,
            "password": settings.okx_passphrase,
        })
    exchange = ccxt.okx(opts)
    # Demo (sandbox) only when OKX_DEMO is true; must match okx_trader so reads
    # and writes hit the same account.
    if settings.okx_api_key and settings.okx_demo:
        exchange.set_sandbox_mode(True)
    return exchange


def fetch_klines(symbol: str, timeframe: str = "1d", limit: int = 100) -> pd.DataFrame:
    """Fetch OHLCV data from OKX."""
    exchange = get_okx_exchange()
    ohlcv = exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
    df = pd.DataFrame(ohlcv, columns=[
        "timestamp", "open", "high", "low", "close", "volume"
    ])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    return df


def fetch_funding_rate(symbol: str, limit: int = 30) -> pd.DataFrame:
    """Fetch funding rate history from OKX."""
    exchange = get_okx_exchange()
    rates = exchange.fetch_funding_rate_history(symbol, limit=limit)
    df = pd.DataFrame(rates)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    return df


def fetch_open_interest(symbol: str) -> dict:
    """Fetch current open interest from OKX."""
    exchange = get_okx_exchange()
    oi = exchange.fetch_open_interest(symbol)
    return {
        "open_interest": oi.get("openInterestAmount"),
        "timestamp": oi.get("timestamp"),
    }


def fetch_current_price(symbol: str) -> Optional[float]:
    """Fetch current ticker price."""
    exchange = get_okx_exchange()
    ticker = exchange.fetch_ticker(symbol)
    return ticker.get("last")


def fetch_all_market_data() -> dict:
    """v2.0: Fetch market data for all 11 assets.

    Returns:
        {
            "SNDKUSDT": {"daily": df, "hourly": df, "weekly": df, "funding": df, "open_interest": dict},
            "AAPLUSDT": {...},
            ...
            "fear_greed": df,
        }
    """
    data = {}
    for asset in ASSETS:
        symbol = asset_to_symbol(asset)
        try:
            data[asset] = {
                "daily": fetch_klines(symbol, "1d", limit=200),
                "hourly": fetch_klines(symbol, "1h", limit=100),
                "weekly": fetch_klines(symbol, "1w", limit=52),
                "funding": fetch_funding_rate(symbol, limit=30),
                "open_interest": fetch_open_interest(symbol),
            }
        except Exception:
            data[asset] = None  # skip unavailable assets gracefully

    data["fear_greed"] = fetch_fear_greed_index()
    return data


def fetch_fear_greed_index(limit: int = 30) -> pd.DataFrame:
    """Fetch Alternative.me Crypto Fear & Greed Index via proxy."""
    settings = get_settings()
    url = f"https://api.alternative.me/fng/?limit={limit}"
    resp = httpx.get(url, proxy=settings.httpx_proxy)
    data_json = resp.json()["data"]
    df = pd.DataFrame(data_json)
    df["value"] = df["value"].astype(int)
    df["value_classification"] = df["value_classification"].astype(str)
    df["timestamp"] = pd.to_datetime(df["timestamp"].astype("Int64"), unit="s")
    return df


def fetch_prices_batch(assets: list[str] = None) -> dict[str, float]:
    """Batch fetch current prices for monitoring. Returns {asset: price}."""
    if assets is None:
        assets = ASSETS
    prices = {}
    for asset in assets:
        symbol = asset_to_symbol(asset)
        try:
            price = fetch_current_price(symbol)
            if price is not None:
                prices[asset] = price
        except Exception:
            pass
    return prices