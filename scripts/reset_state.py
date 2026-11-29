"""Reset local trading state so the system starts bookkeeping from scratch.

Use when switching demo -> live, or whenever monitor_state has drifted from
the exchange (ghost positions occupying the 6 slots).

What it does:
  1. Archives monitor_state.json / condition_rules.json / trade_log.json
     into data/state_archive_<timestamp>/ (never deletes).
  2. Writes a fresh monitor_state.json with every asset IDLE.
  3. Writes an empty condition_rules.json and trade_log.json.

Does NOT touch trades.db (history/weight learning is kept) and never places
or cancels any exchange order. Stop the monitor daemon BEFORE running this,
then restart it, or the next cycle can overwrite the reset state.
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

sys.path.insert(0, str(ROOT))
from src.utils.config import ASSETS  # noqa: E402

RESET_FILES = ["monitor_state.json", "condition_rules.json", "trade_log.json"]


def main() -> None:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    archive = DATA / f"state_archive_{stamp}"
    archive.mkdir(parents=True, exist_ok=True)

    for name in RESET_FILES:
        src = DATA / name
        if src.exists():
            shutil.copy2(src, archive / name)
            print(f"archived {name} -> {archive.name}/")

    # Fresh IDLE state for every configured asset.
    idle_state = {
        asset: {
            "asset": asset,
            "state": "idle",
            "entry_price": 0,
            "stop_loss": 0,
            "take_profit": 0,
            "side": "",
            "position_usd": 0,
            "opened_at": None,
            "closed_at": None,
            "close_reason": "",
        }
        for asset in ASSETS
    }
    (DATA / "monitor_state.json").write_text(
        json.dumps(idle_state, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (DATA / "condition_rules.json").write_text("[]", encoding="utf-8")
    (DATA / "trade_log.json").write_text("[]", encoding="utf-8")

    holding = sum(1 for s in idle_state.values() if s["state"] == "holding")
    print(f"reset complete: {len(ASSETS)} assets IDLE, holding={holding}")
    print("NOTE: restart the monitor daemon now so it loads the fresh state.")


if __name__ == "__main__":
    main()
