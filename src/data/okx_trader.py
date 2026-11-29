"""OKX Trading module — v2.0: order placement, position management, account query."""

import json
import logging
from pathlib import Path
from typing import Optional

import ccxt

from src.utils.config import get_settings, asset_to_symbol
from src.utils.rule_validator import validate_levels

logger = logging.getLogger("okx-multiasset-ai-trader.okx-trader")

# Reuse one ccxt instance for the whole process so market metadata (instruments,
# currencies, precision/lot rules) is fetched once and cached instead of being
# re-downloaded on every position query. Previously each get_positions() built a
# fresh exchange, whose implicit load_markets() hit the public instruments/
# currencies endpoints; a transient public-endpoint failure then surfaced as a
# spurious "Failed to fetch positions" even though private data was healthy.
_EXCHANGE_SINGLETON: Optional[ccxt.okx] = None
_MARKETS_LOADED_AT: float = 0.0
_MARKETS_TTL_SECONDS = 6 * 60 * 60  # refresh market rules at most every 6h


def get_trade_exchange() -> ccxt.okx:
    """Return the process-wide OKX exchange instance (singleton).

    The exchange object is constructed once with trading credentials and the
    sandbox/live mode fixed at first use. Market metadata is loaded lazily via
    :func:`ensure_markets` rather than on every call.
    """
    global _EXCHANGE_SINGLETON
    if _EXCHANGE_SINGLETON is not None:
        return _EXCHANGE_SINGLETON

    settings = get_settings()
    if not settings.okx_api_key or not settings.okx_secret_key:
        raise RuntimeError("OKX API credentials not configured. Set OKX_API_KEY, OKX_SECRET_KEY, OKX_PASSPHRASE in .env")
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
    # Demo/simulated trading only when OKX_DEMO is true (default).
    if settings.okx_demo:
        exchange.set_sandbox_mode(True)
        logger.info("OKX exchange running in DEMO (sandbox) mode")
    else:
        logger.warning("OKX exchange running in LIVE mode — real funds at risk")
    _EXCHANGE_SINGLETON = exchange
    return exchange


def ensure_markets(exchange: Optional[ccxt.okx] = None, force: bool = False) -> ccxt.okx:
    """Load OKX market metadata once, reusing the cache for ``_MARKETS_TTL_SECONDS``.

    With markets already populated, ccxt skips the implicit public-endpoint
    reload inside ``fetch_positions``/``fetch_balance``, so a public CDN hiccup
    no longer fails private position queries. ``force=True`` bypasses the TTL
    (used when a symbol is missing or the exchange signals stale markets).
    """
    global _MARKETS_LOADED_AT
    import time

    exchange = exchange or get_trade_exchange()
    fresh = (time.time() - _MARKETS_LOADED_AT) < _MARKETS_TTL_SECONDS
    if not force and fresh and exchange.markets:
        return exchange
    exchange.load_markets()
    _MARKETS_LOADED_AT = time.time()
    return exchange


def get_positions(raise_on_error: bool = False) -> list[dict]:
    """Get all current open positions.

    By default network/API errors are logged and returned as an empty list for
    backward compatibility. Reconciliation must pass ``raise_on_error=True`` so
    a transient OKX failure is never interpreted as "all positions closed".
    """
    exchange = get_trade_exchange()
    try:
        # Use cached markets when available; if the public market endpoint is
        # temporarily unreachable, still attempt the private position call —
        # fetch_positions works with raw symbols even without the local cache,
        # so a public-endpoint hiccup must not abort the position query.
        try:
            ensure_markets(exchange)
        except Exception as mkt_err:
            logger.warning(f"load_markets failed but continuing position fetch: {mkt_err}")
        positions = exchange.fetch_positions()
        return positions
    except Exception as e:
        logger.error(f"Failed to fetch positions: {e}")
        if raise_on_error:
            raise
        return []


def get_balance() -> dict:
    """Get account balance."""
    exchange = get_trade_exchange()
    try:
        try:
            ensure_markets(exchange)
        except Exception as mkt_err:
            logger.warning(f"load_markets failed but continuing balance fetch: {mkt_err}")
        balance = exchange.fetch_balance()
        return balance
    except Exception as e:
        logger.error(f"Failed to fetch balance: {e}")
        return {}


def place_market_order(
    asset: str,
    side: str,  # "buy" or "sell"
    amount_usdt: float,
    leverage: int = 3,
    stop_loss: Optional[float] = None,
    take_profit: Optional[float] = None,
) -> Optional[dict]:
    """Place a market order with optional stop-loss and take-profit.

    Args:
        asset: Short asset name (e.g., "BTCUSDT")
        side: "buy" (long) or "sell" (short)
        amount_usdt: Order size in USDT
        leverage: Leverage multiplier
        stop_loss: Stop-loss price
        take_profit: Take-profit price

    Returns:
        Order dict from OKX, or None on failure.
    """
    symbol = asset_to_symbol(asset)
    exchange = get_trade_exchange()

    try:
        # Set leverage first
        exchange.set_leverage(leverage, symbol)
        ensure_markets(exchange)
        market = exchange.market(symbol)

        # Get current price to calculate contract size
        ticker = exchange.fetch_ticker(symbol)
        price = ticker["last"]
        # OKX swaps are quoted in contracts, not raw base units. Convert the
        # USDT notional to a contract count, then snap to the exchange lot size
        # (e.g. NVDA min 0.01 contract) or the order is rejected.
        contract_size = float(market.get("contractSize") or 1.0)
        raw_contracts = amount_usdt / (price * contract_size)
        amount = float(exchange.amount_to_precision(symbol, raw_contracts))
        min_amount = float(market["limits"]["amount"]["min"] or 0)
        if amount < min_amount:
            # Snap UP to the exchange minimum lot instead of rejecting. The
            # sizing base now uses whole-wallet equity and cash is recalled up
            # front, so a sub-minimum result is only a rounding shortfall (e.g.
            # 0.0098 vs 0.01 BTC contracts). Bump to one minimum lot; if even a
            # single lot is unaffordable, reject rather than over-leverage.
            min_notional = min_amount * contract_size * price
            free_usdt = float(
                (exchange.fetch_balance().get("free", {}) or {}).get("USDT", 0) or 0)
            # At `leverage`x, required margin is notional / leverage.
            if free_usdt * leverage >= min_notional:
                logger.warning(
                    f"{asset} notional {amount_usdt:.2f} -> {amount} contracts below "
                    f"min {min_amount}; snapping up to one minimum lot "
                    f"(~{min_notional:.2f} USDT notional)"
                )
                amount = min_amount
            else:
                logger.error(
                    f"Order below minimum and unaffordable: {asset} needs "
                    f"{min_notional:.2f} notional, free {free_usdt:.2f} x{leverage}"
                )
                return None

        # Place market order
        order = exchange.create_order(
            symbol=symbol,
            type="market",
            side=side,
            amount=amount,
            params={"tdMode": "cross"},
        )
        logger.info(f"Order placed: {side} {amount:.4f} {symbol} @ ~{price}")

        # Re-validate SL/TP against the ACTUAL fill reference price. Rule
        # levels may come from a different environment (demo vs live) or stale
        # opportunity targets; a stop on the wrong side is rejected by OKX
        # (51278) and would leave the position unprotected. Repair via ATR.
        signal = "LONG" if side == "buy" else "SHORT"
        sl_ok = False
        if stop_loss or take_profit:
            stop_loss, take_profit, repaired = validate_levels(
                signal, price, stop_loss or 0, take_profit or 0, asset=asset
            )
            if repaired:
                logger.warning(f"SL/TP repaired against live price {price} for {symbol}")

        # Place stop-loss if provided
        if stop_loss:
            sl_side = "sell" if side == "buy" else "buy"
            try:
                exchange.create_order(
                    symbol=symbol,
                    type="stop_market",
                    side=sl_side,
                    amount=amount,
                    params={
                        "stopLossPrice": stop_loss,
                        "tdMode": "cross",
                        "reduceOnly": True,
                    },
                )
                sl_ok = True
                logger.info(f"Stop-loss set: {stop_loss} for {symbol}")
            except Exception as e:
                logger.error(f"Failed to set stop-loss: {e}")

        # Place take-profit if provided
        if take_profit:
            tp_side = "sell" if side == "buy" else "buy"
            try:
                tp_price = float(exchange.price_to_precision(symbol, take_profit))
                exchange.create_order(
                    symbol=symbol,
                    type="limit",
                    side=tp_side,
                    amount=amount,
                    price=tp_price,
                    params={
                        "tdMode": "cross",
                        "reduceOnly": True,
                    },
                )
                logger.info(f"Take-profit set: {tp_price} for {symbol}")
            except Exception as e:
                logger.error(f"Failed to set take-profit: {e}")

        # Safety gate: never leave a live position without a working stop.
        # If the SL algo order failed, flatten immediately and alert.
        if not sl_ok:
            logger.error(
                f"No protective stop for {symbol} after entry; closing position to avoid unprotected exposure"
            )
            try:
                close_side = "sell" if side == "buy" else "buy"
                exchange.create_order(
                    symbol=symbol,
                    type="market",
                    side=close_side,
                    amount=amount,
                    params={"tdMode": "cross", "reduceOnly": True},
                )
                logger.warning(f"Emergency close executed for {symbol} (SL attach failed)")
            except Exception as e:
                logger.critical(f"EMERGENCY CLOSE FAILED for {symbol}: {e} — manual intervention required")
            return None

        return order

    except Exception as e:
        logger.error(f"Order failed for {asset}: {e}")
        return None


def close_position(asset: str) -> Optional[dict]:
    """Close an open position for the given asset."""
    symbol = asset_to_symbol(asset)
    exchange = get_trade_exchange()

    try:
        positions = exchange.fetch_positions([symbol])
        for pos in positions:
            if pos.get("symbol") == symbol and float(pos.get("contracts", 0)) != 0:
                side = "sell" if pos["side"] == "long" else "buy"
                amount = abs(float(pos["contracts"]))
                order = exchange.create_order(
                    symbol=symbol,
                    type="market",
                    side=side,
                    amount=amount,
                    params={"tdMode": "cross", "reduceOnly": True},
                )
                logger.info(f"Position closed: {symbol}")
                return order
        logger.info(f"No open position for {symbol}")
        return None
    except Exception as e:
        logger.error(f"Failed to close position for {asset}: {e}")
        return None


def reduce_position(asset: str, fraction: float) -> Optional[dict]:
    """Partially close an open position by ``fraction`` (0 < fraction <= 1).

    fraction=1 closes the whole position (equivalent to close_position).
    Contract count is snapped to the exchange lot size and capped at the open
    amount. Returns the order dict, or None when nothing could be closed.
    """
    fraction = min(max(float(fraction), 0.0), 1.0)
    if fraction <= 0:
        return None
    symbol = asset_to_symbol(asset)
    exchange = get_trade_exchange()
    try:
        positions = exchange.fetch_positions([symbol])
        for pos in positions:
            if pos.get("symbol") != symbol or float(pos.get("contracts", 0)) == 0:
                continue
            open_contracts = abs(float(pos["contracts"]))
            raw = open_contracts * fraction
            amount = float(exchange.amount_to_precision(symbol, raw))
            min_amount = float(exchange.market(symbol)["limits"]["amount"]["min"] or 0)
            if amount < min_amount:
                logger.error(f"Reduce amount {amount} below min {min_amount} for {symbol}")
                return None
            side = "sell" if pos["side"] == "long" else "buy"
            order = exchange.create_order(
                symbol=symbol, type="market", side=side, amount=amount,
                params={"tdMode": "cross", "reduceOnly": True},
            )
            logger.info(f"Reduced {fraction:.0%} of {symbol}: {amount} contracts")
            return order
        logger.info(f"No open position to reduce for {symbol}")
        return None
    except Exception as e:
        logger.error(f"reduce_position failed for {asset}: {e}")
        return None


def add_to_position(asset: str, side: str, amount_usdt: float, leverage: int = 3) -> Optional[dict]:
    """Increase an existing position in the same direction (non-reducing).

    Reuses the market-order precision path. Caller is responsible for the
    2x cap and exposure limits enforced in the monitor layer.
    """
    return place_market_order(asset=asset, side=side, amount_usdt=amount_usdt,
                              leverage=leverage, stop_loss=None, take_profit=None)


def _native_inst_id(asset: str) -> str:
    """OKX native REST instId (BASE-USDT-SWAP) for privateGet/privatePost calls.

    ccxt unified symbols (BASE/USDT:USDT) work for create_order but the raw
    algo endpoints reject them with code 51000 'Parameter instId error'.
    """
    base = asset_to_symbol(asset).split("/")[0]
    return f"{base}-USDT-SWAP"


def move_stop_loss(asset: str, side: str, contracts: float, new_sl: float) -> bool:
    """Cancel the current protective stop and re-attach it at ``new_sl``.

    If the re-attach fails, returns False so the caller can fall back to an
    emergency market close rather than leave the position unprotected.
    """
    symbol = asset_to_symbol(asset)
    inst_id = _native_inst_id(asset)
    exchange = get_trade_exchange()
    try:
        # Cancel existing conditional (stop) orders for this instrument.
        pending = exchange.privateGetTradeOrdersAlgoPending(
            {"ordType": "conditional", "instId": inst_id}
        ).get("data", [])
        for algo in pending:
            if algo.get("slTriggerPx"):
                exchange.privatePostTradeCancelAlgos(
                    {"algoId": algo["algoId"], "instId": inst_id}
                )
                logger.info(f"Cancelled old stop {algo['algoId']} for {inst_id}")
        # Re-attach at the new level.
        sl_side = "sell" if side == "buy" else "buy"
        exchange.create_order(
            symbol=symbol, type="stop_market", side=sl_side, amount=contracts,
            params={"stopLossPrice": float(new_sl), "tdMode": "cross", "reduceOnly": True},
        )
        logger.info(f"Stop-loss moved to {new_sl} for {symbol}")
        return True
    except Exception as e:
        logger.critical(f"move_stop_loss failed for {asset}: {e}")
        return False


def fetch_position_for_asset(asset: str, retries: int = 2) -> Optional[dict]:
    """Fetch one instrument's position directly.

    Used as an independent confirmation before reconciling a position as
    closed. Returns None only after successful API calls prove there is no
    non-zero contract; raises if every request fails.
    """
    symbol = asset_to_symbol(asset)
    exchange = get_trade_exchange()
    last_error = None
    for attempt in range(max(1, retries)):
        try:
            rows = exchange.fetch_positions([symbol])
            for row in rows:
                if row.get("symbol") == symbol and float(row.get("contracts", 0) or 0) != 0:
                    return row
            return None
        except Exception as e:
            last_error = e
            if attempt < retries - 1:
                logger.warning(f"fetch {asset} position attempt {attempt + 1}/{retries} failed: {e}; retrying")
                import time
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Unable to confirm {asset} position after retries: {last_error}")


def get_pending_algo_orders(asset: Optional[str] = None) -> list[dict]:
    """List pending strategy (algo) orders — stop_market stops live here, not
    in fetch_open_orders. OKX requires ordType=conditional for this endpoint.

    Returns a normalised list with instId/side/slTriggerPx/tpTriggerPx/state.
    """
    exchange = get_trade_exchange()
    try:
        params = {"ordType": "conditional"}
        if asset:
            params["instId"] = _native_inst_id(asset)
        resp = exchange.privateGetTradeOrdersAlgoPending(params)
        return resp.get("data", []) if resp.get("code") == "0" else []
    except Exception as e:
        logger.error(f"Failed to fetch pending algo orders: {e}")
        return []


def _symbol_to_asset(symbol: str) -> str:
    """Inverse of config.asset_to_symbol.

    ccxt returns OKX swap symbols as ``BASE/USDT:USDT`` (and occasionally
    the legacy ``BASE-USDT-SWAP``). Extract BASE and normalise to ``BASEUSDT``
    so keys match condition_rules / monitor_state assets.
    """
    base = symbol
    for sep in ("/", "-", ":"):
        if sep in base:
            base = base.split(sep)[0]
    return f"{base}USDT"


def _load_local_exit_levels(asset: str) -> tuple[float, float]:
    """Recover SL/TP for an open position from local state and condition rules.

    OKX demo positions expose no stopLossPrice/takeProfitPrice once the
    attached algo orders are gone, so the monitor would otherwise never fire
    an exit. Prefer monitor_state (the levels used at entry), then any active
    rule for the asset.
    """
    root = Path(__file__).resolve().parents[2]
    # 1. monitor_state.json
    try:
        state_file = root / "data" / "monitor_state.json"
        if state_file.exists():
            state = json.loads(state_file.read_text(encoding="utf-8"))
            sm = state.get(asset)
            if sm and sm.get("state") == "holding":
                sl = float(sm.get("stop_loss", 0) or 0)
                tp = float(sm.get("take_profit", 0) or 0)
                if sl > 0 or tp > 0:
                    return sl, tp
    except Exception:
        pass
    # 2. condition_rules.json
    try:
        rules_file = root / "data" / "condition_rules.json"
        if rules_file.exists():
            for rule in json.loads(rules_file.read_text(encoding="utf-8")):
                if rule.get("asset") == asset and rule.get("status") == "active":
                    return float(rule.get("stop_loss", 0) or 0), float(rule.get("take_profit", 0) or 0)
    except Exception:
        pass
    return 0.0, 0.0


def get_open_positions_dict(raise_on_error: bool = False, retries: int = 3) -> dict[str, dict]:
    """Get open positions as {asset: position_info} dict.

    Keys are normalised asset names (e.g., ``SPYUSDT``), and each position
    carries stop_loss/take_profit recovered from exchange fields or local
    state so the monitor's exit checks can fire.

    A transient API failure must never look like an empty wallet. Retry first;
    when ``raise_on_error`` is set (reconciliation path), propagate the final
    error instead of returning an empty dict.
    """
    last_error = None
    for attempt in range(max(1, retries)):
        try:
            positions = get_positions(raise_on_error=True)
            break
        except Exception as e:
            last_error = e
            if attempt < retries - 1:
                logger.warning(f"fetch positions attempt {attempt + 1}/{retries} failed: {e}; retrying")
                import time
                time.sleep(1.5 * (attempt + 1))
            elif raise_on_error:
                raise
            else:
                return {}

    result = {}
    for pos in positions:
        symbol = pos.get("symbol", "")
        contracts = float(pos.get("contracts", 0))
        if contracts == 0:
            continue
        asset = _symbol_to_asset(symbol)

        # Prefer exchange-provided levels; fall back to local records.
        sl = float(pos.get("stopLossPrice") or 0)
        tp = float(pos.get("takeProfitPrice") or 0)
        if sl <= 0 or tp <= 0:
            local_sl, local_tp = _load_local_exit_levels(asset)
            sl = sl or local_sl
            tp = tp or local_tp

        result[asset] = {
            "symbol": symbol,
            "asset": asset,
            "side": pos.get("side", "unknown"),
            "contracts": contracts,
            "entry_price": float(pos.get("entryPrice", 0)),
            "stop_loss": sl,
            "take_profit": tp,
            "unrealized_pnl": float(pos.get("unrealizedPnl", 0)),
            "leverage": pos.get("leverage", 1),
            "liquidation_price": float(pos.get("liquidationPrice", 0)) if pos.get("liquidationPrice") else None,
        }
    return result