"""Automated idle-cash management via OKX Simple Earn (flexible).

Design (user-approved 2026-11-21):
- Keep a permanent BUFFER_USDT (20 USDT) cushion in the trading account.
- Sweep any trading-account USDT above the cushion into flexible Simple Earn,
  which earns hourly interest and supports instant redemption.
- Before entries are processed each cycle, if the entry queue is non-empty or
  the trading free balance falls below the cushion, redeem enough from Earn
  (and move it funding -> trading) so an entry signal is never starved of cash.
- Only flexible products are used. Fixed-term (locked) products are never used
  because they cannot be redeemed on demand.

Account-type codes (OKX v5):
    6  = Funding account (资金账户, where Simple Earn settles)
    18 = Trading account (统一交易账户, where swap margin is drawn)

Flow:
    Sweep:   trading(18) --transfer--> funding(6) --purchase--> Earn
    Recall:  Earn --redempt--> funding(6) --transfer--> trading(18)

Every write is best-effort and wrapped: a cash-management failure must never
block the trading loop, and a failed sweep leaves funds in the trading account
(the safe direction). All actions are logged and notified.
"""
from __future__ import annotations

import logging
import time
from typing import Optional

logger = logging.getLogger("okx-multiasset-ai-trader.cash-manager")

CCY = "USDT"
FUNDING_ACCT = "6"
TRADING_ACCT = "18"

# User-set permanent idle cushion kept in the trading account.
BUFFER_USDT = 20.0
# Don't dust-sweep amounts smaller than this (gas/rounding noise).
MIN_SWEEP_USDT = 5.0
# Don't redeem dust either.
MIN_REDEEM_USDT = 2.0
# Throttle: never issue more than one Earn purchase per asset per cooldown.
_SWEEP_COOLDOWN_SEC = 30 * 60
_last_sweep_ts = 0.0


def _exchange():
    from src.data.okx_trader import get_trade_exchange, ensure_markets
    ex = get_trade_exchange()
    ensure_markets(ex)
    return ex


# --------------------------------------------------------------------------- #
# Read-only balances
# --------------------------------------------------------------------------- #
def trading_free_usdt() -> float:
    """Free (un-margined) USDT in the trading account."""
    from src.data.okx_trader import get_balance
    b = get_balance()
    free = b.get("free", {})
    if isinstance(free, dict):
        return float(free.get(CCY, 0) or 0)
    return 0.0


def funding_usdt() -> float:
    """USDT sitting in the funding account (not yet in Earn)."""
    ex = _exchange()
    try:
        r = ex.privateGetAssetBalances({"ccy": CCY})
        for row in r.get("data", []):
            if row.get("ccy") == CCY:
                return float(row.get("availBal", 0) or 0)
    except Exception as e:
        logger.error(f"funding balance fetch failed: {e}")
    return 0.0


def earn_balance_usdt() -> float:
    """USDT currently held in flexible Simple Earn (amt field)."""
    ex = _exchange()
    try:
        r = ex.privateGetFinanceSavingsBalance({"ccy": CCY})
        data = r.get("data", [])
        if not data:
            return 0.0
        row = data[0]
        # `amt` = total held in Earn for this ccy.
        return float(row.get("amt", 0) or 0)
    except Exception as e:
        logger.error(f"earn balance fetch failed: {e}")
        return 0.0


# --------------------------------------------------------------------------- #
# Low-level transfers / Earn operations
# --------------------------------------------------------------------------- #
def _transfer(amt: float, from_acct: str, to_acct: str) -> bool:
    if amt <= 0:
        return False
    ex = _exchange()
    try:
        r = ex.privatePostAssetTransfer({
            "ccy": CCY, "amt": str(round(amt, 8)),
            "from": from_acct, "to": to_acct, "type": "0",
        })
        if r.get("code") == "0":
            logger.info(f"Transfer {round(amt,4)} USDT {from_acct}->{to_acct} ok")
            return True
        logger.error(f"Transfer {from_acct}->{to_acct} failed: {r.get('msg')} ({r.get('code')})")
    except Exception as e:
        logger.error(f"Transfer {from_acct}->{to_acct} exception: {e}")
    return False


def _earn_purchase(amt: float) -> bool:
    """Subscribe trading-surplus USDT into flexible Simple Earn."""
    if amt < MIN_SWEEP_USDT:
        return False
    ex = _exchange()
    try:
        r = ex.privatePostFinanceSavingsPurchaseRedempt({
            "ccy": CCY, "amt": str(round(amt, 8)), "side": "purchase",
        })
        if r.get("code") == "0":
            logger.info(f"Earn purchase {round(amt,4)} USDT ok")
            return True
        logger.error(f"Earn purchase failed: {r.get('msg')} ({r.get('code')})")
    except Exception as e:
        logger.error(f"Earn purchase exception: {e}")
    return False


def _earn_redeem(amt: float) -> bool:
    """Redeem flexible Earn back to the funding account (instant)."""
    if amt < MIN_REDEEM_USDT:
        return False
    ex = _exchange()
    try:
        r = ex.privatePostFinanceSavingsPurchaseRedempt({
            "ccy": CCY, "amt": str(round(amt, 8)), "side": "redempt",
        })
        if r.get("code") == "0":
            logger.info(f"Earn redeem {round(amt,4)} USDT ok")
            return True
        logger.error(f"Earn redeem failed: {r.get('msg')} ({r.get('code')})")
    except Exception as e:
        logger.error(f"Earn redeem exception: {e}")
    return False


# --------------------------------------------------------------------------- #
# High-level policy
# --------------------------------------------------------------------------- #
def ensure_liquidity(needed: float) -> dict:
    """Make sure the trading account has at least `needed` USDT free.

    Called BEFORE entry processing. Uses funding cash first, then Earn.
    Returns a small status dict for logging/notification.
    """
    global _last_sweep_ts
    free = trading_free_usdt()
    shortfall = needed - free
    if shortfall <= MIN_REDEEM_USDT:
        return {"action": "none", "free": free, "shortfall": 0.0}

    # 1) Use any USDT already sitting in the funding account first (free move).
    fund = funding_usdt()
    if fund > 0:
        moved = min(fund, shortfall)
        if _transfer(moved, FUNDING_ACCT, TRADING_ACCT):
            shortfall -= moved
            time.sleep(0.6)  # respect ~2 req/s transfer rate limit

    # 2) Redeem the remaining shortfall (plus a small cushion) from Earn.
    if shortfall > MIN_REDEEM_USDT:
        redeem_amt = min(earn_balance_usdt(), shortfall + BUFFER_USDT * 0.5)
        if redeem_amt >= MIN_REDEEM_USDT and _earn_redeem(redeem_amt):
            time.sleep(1.0)  # flexible redemption settles near-instantly
            # Sweep whatever landed in funding into trading.
            fund_after = funding_usdt()
            if fund_after > 0:
                _transfer(min(fund_after, shortfall + BUFFER_USDT),
                          FUNDING_ACCT, TRADING_ACCT)

    # A redemption just moved cash out of Earn; reset sweep cooldown so surplus
    # is not immediately re-swept in the same cycle.
    _last_sweep_ts = time.time()
    return {"action": "recall", "free": trading_free_usdt(), "needed": needed}


def sweep_surplus(queue_size: int = 0) -> Optional[dict]:
    """Move trading-account cash above the cushion into flexible Earn.

    Skips entirely when entries are queued (cash may be needed at any moment)
    and throttles sweeps to once per _SWEEP_COOLDOWN_SEC.
    """
    global _last_sweep_ts
    if queue_size > 0:
        return None
    now = time.time()
    if now - _last_sweep_ts < _SWEEP_COOLDOWN_SEC:
        return None

    free = trading_free_usdt()
    surplus = free - BUFFER_USDT
    if surplus < MIN_SWEEP_USDT:
        return None

    # trading -> funding, then funding -> Earn.
    if not _transfer(surplus, TRADING_ACCT, FUNDING_ACCT):
        return None
    time.sleep(0.6)
    fund = funding_usdt()
    if fund <= 0:
        logger.error("Sweep: transfer left no funding balance, aborting purchase")
        return None
    ok = _earn_purchase(fund)
    _last_sweep_ts = time.time()
    if ok:
        return {"action": "sweep", "amt": round(fund, 4),
                "trading_free_after": trading_free_usdt(),
                "earn_balance": earn_balance_usdt()}
    return None


def cash_snapshot() -> dict:
    """Read-only snapshot for the dashboard / logs."""
    return {
        "trading_free": round(trading_free_usdt(), 4),
        "funding": round(funding_usdt(), 4),
        "earn": round(earn_balance_usdt(), 4),
        "buffer": BUFFER_USDT,
    }


def total_wallet_equity_usdt() -> float:
    """Whole-wallet USDT equity across trading + funding + flexible Earn.

    Position sizing must use THIS number, not the trading-account-only
    fetch_balance() total: the sweep module parks most idle cash in Earn, so
    the trading sub-account alone understates the capital base by ~90% and
    drives notional below the exchange minimum lot (the BTC 0.01-contract
    rejection on 2026-11-21). Every read is best-effort and defaults to 0.
    """
    total = 0.0
    try:
        from src.data.okx_trader import get_balance
        b = get_balance()
        t = b.get("total", {})
        if isinstance(t, dict):
            total += float(t.get(CCY, 0) or 0)
    except Exception as e:
        logger.error(f"total equity: trading balance failed: {e}")
    try:
        total += funding_usdt()
    except Exception:
        pass
    try:
        total += earn_balance_usdt()
    except Exception:
        pass
    return total


def fund_notional(target_notional: float) -> dict:
    """Ensure the trading account can cover an entry of `target_notional`.

    Sizing is computed on whole-wallet equity (so the 15% rule reflects all
    capital incl. Earn), but margin is drawn from the trading sub-account.
    Before placing the order, recall enough from funding/Earn so the free
    trading balance meets the target notional (leverage is applied at order
    time, so holding the full notional is always a safe upper bound). No-op
    when the trading account already has enough.
    """
    free = trading_free_usdt()
    if free >= target_notional:
        return {"action": "none", "free": free, "target": target_notional}
    return ensure_liquidity(target_notional)
