"""State Machine — v2.0: tracks position lifecycle for each asset.

States:
  IDLE     → no position, waiting for entry condition
  PENDING  → entry condition set, monitoring price
  HOLDING  → position opened, monitoring stop-loss/take-profit
  CLOSING  → exit triggered, order being placed
  CLOSED   → position closed, logging result
"""

import logging
from datetime import datetime
from enum import Enum
from typing import Optional

logger = logging.getLogger("okx-multiasset-ai-trader.state-machine")


class PositionState(Enum):
    IDLE = "idle"
    PENDING = "pending"
    HOLDING = "holding"
    CLOSING = "closing"
    CLOSED = "closed"


class AssetStateMachine:
    """Per-asset state machine for position lifecycle."""

    def __init__(self, asset: str):
        self.asset = asset
        self.state = PositionState.IDLE
        self.entry_price: float = 0
        self.stop_loss: float = 0
        self.take_profit: float = 0
        self.side: str = ""  # "long" or "short"
        self.position_usd: float = 0
        self.add_count: int = 0          # number of add-on entries (cap enforced at 1 extra = 2x)
        self.base_notional: float = 0    # notional of the first fill, for 2x cap
        self.opened_at: Optional[str] = None
        self.closed_at: Optional[str] = None
        self.close_reason: str = ""

    def set_pending(self, entry_price: float, stop_loss: float, take_profit: float, side: str, position_usd: float):
        """Transition to PENDING: entry condition set."""
        self.state = PositionState.PENDING
        self.entry_price = entry_price
        self.stop_loss = stop_loss
        self.take_profit = take_profit
        self.side = side
        self.position_usd = position_usd
        logger.info(f"[{self.asset}] IDLE -> PENDING (entry={entry_price}, SL={stop_loss}, TP={take_profit})")

    def set_holding(self):
        """Transition to HOLDING: position opened."""
        self.state = PositionState.HOLDING
        self.opened_at = datetime.now().isoformat()
        self.add_count = 0
        self.base_notional = self.position_usd
        logger.info(f"[{self.asset}] PENDING -> HOLDING")

    def record_add(self, added_usd: float):
        """Track an add-on fill. Enforces the 2x notional cap at the caller."""
        self.add_count += 1
        self.position_usd += added_usd
        logger.info(f"[{self.asset}] add-on #{self.add_count}, notional={self.position_usd:.2f}")

    def set_closing(self, reason: str):
        """Transition to CLOSING: exit triggered."""
        self.state = PositionState.CLOSING
        self.close_reason = reason
        logger.info(f"[{self.asset}] HOLDING -> CLOSING (reason={reason})")

    def set_closed(self):
        """Transition to CLOSED: position closed."""
        self.state = PositionState.CLOSED
        self.closed_at = datetime.now().isoformat()
        logger.info(f"[{self.asset}] CLOSING -> CLOSED")

    def reset(self):
        """Reset to IDLE for next cycle."""
        old_state = self.state
        self.state = PositionState.IDLE
        self.entry_price = 0
        self.stop_loss = 0
        self.take_profit = 0
        self.side = ""
        self.position_usd = 0
        self.add_count = 0
        self.base_notional = 0
        self.opened_at = None
        self.closed_at = None
        self.close_reason = ""
        if old_state != PositionState.IDLE:
            logger.info(f"[{self.asset}] {old_state.value} -> IDLE (reset)")

    def update_stop_loss(self, new_stop: float):
        """Update stop-loss (trailing)."""
        old = self.stop_loss
        self.stop_loss = new_stop
        logger.info(f"[{self.asset}] Stop-loss updated: {old} -> {new_stop}")

    def to_dict(self) -> dict:
        return {
            "asset": self.asset,
            "state": self.state.value,
            "entry_price": self.entry_price,
            "stop_loss": self.stop_loss,
            "take_profit": self.take_profit,
            "side": self.side,
            "position_usd": self.position_usd,
            "add_count": self.add_count,
            "base_notional": self.base_notional,
            "opened_at": self.opened_at,
            "closed_at": self.closed_at,
            "close_reason": self.close_reason,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "AssetStateMachine":
        sm = cls(d.get("asset", ""))
        sm.state = PositionState(d.get("state", "idle"))
        sm.entry_price = d.get("entry_price", 0)
        sm.stop_loss = d.get("stop_loss", 0)
        sm.take_profit = d.get("take_profit", 0)
        sm.side = d.get("side", "")
        sm.position_usd = d.get("position_usd", 0)
        sm.add_count = d.get("add_count", 0)
        sm.base_notional = d.get("base_notional", d.get("position_usd", 0))
        sm.opened_at = d.get("opened_at")
        sm.closed_at = d.get("closed_at")
        sm.close_reason = d.get("close_reason", "")
        return sm


class PortfolioStateMachine:
    """Manages state machines for all assets."""

    def __init__(self):
        from src.utils.config import ASSETS
        self.assets: dict[str, AssetStateMachine] = {
            asset: AssetStateMachine(asset) for asset in ASSETS
        }

    def get(self, asset: str) -> AssetStateMachine:
        if asset not in self.assets:
            self.assets[asset] = AssetStateMachine(asset)
        return self.assets[asset]

    def holding_count(self) -> int:
        return sum(1 for sm in self.assets.values() if sm.state == PositionState.HOLDING)

    def pending_count(self) -> int:
        return sum(1 for sm in self.assets.values() if sm.state == PositionState.PENDING)

    def can_open_new(self) -> bool:
        """Check if we can open a new position (max 6 holding)."""
        return self.holding_count() < 6

    def to_dict(self) -> dict:
        return {asset: sm.to_dict() for asset, sm in self.assets.items()}

    @classmethod
    def from_dict(cls, d: dict) -> "PortfolioStateMachine":
        psm = cls()
        for asset, state_dict in d.items():
            psm.assets[asset] = AssetStateMachine.from_dict(state_dict)
        return psm