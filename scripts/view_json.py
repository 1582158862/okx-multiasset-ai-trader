"""View JSON files in human-readable Chinese-friendly format."""
import sys, json
from pathlib import Path

# Resolve the project data directory relative to this script (scripts/ -> project root).
DATA = Path(__file__).resolve().parents[1] / "data"

def view_trade_log():
    p = DATA / "trade_log.json"
    if not p.exists():
        print("trade_log.json not found")
        return
    log = json.loads(p.read_text(encoding="utf-8"))
    print(f"=== trade_log.json (开仓记录，共 {len(log)} 条) ===")
    for i, e in enumerate(log, 1):
        print(f"[{i}] {e.get('timestamp','')}")
        print(f"    标的: {e.get('asset')}  方向: {e.get('side')}  信号: {e.get('signal')}")
        print(f"    入场价: {e.get('entry_price')}  仓位: ${e.get('position_usd')}")
        print(f"    止损: {e.get('stop_loss')}  止盈: {e.get('take_profit')}")
        if e.get('llm_reasoning'):
            print(f"    LLM: {e['llm_reasoning'][:80]}...")
        print()

def view_trade_history():
    p = DATA / "trade_history.json"
    if not p.exists():
        print("trade_history.json 暂无记录（还没有平仓）")
        return
    log = json.loads(p.read_text(encoding="utf-8"))
    closed = [e for e in log if e.get("exit_type") in ("stop_loss", "take_profit")]
    print(f"=== trade_history.json (平仓完成 {len(closed)} 条 / 总 {len(log)} 条) ===")
    total_pnl = sum(e.get("pnl_usd", 0) for e in closed)
    wins = sum(1 for e in closed if e.get("pnl_usd", 0) > 0)
    print(f"累计 P&L: ${total_pnl:+.2f}  胜率: {wins}/{len(closed)}")
    print()
    for i, e in enumerate(closed, 1):
        emoji = "📈" if e.get("pnl_usd", 0) >= 0 else "📉"
        print(f"[{i}] {emoji} {e.get('asset')}  {e.get('exit_type')}")
        print(f"    入价: {e.get('entry_price')} → 出价: {e.get('exit_price')}")
        print(f"    盈亏: {e.get('pnl_pct'):+.2f}% (${e.get('pnl_usd'):+.2f})")
        print(f"    入场: {e.get('entry_time')}  平仓: {e.get('exit_time')}")
        print()

def view_condition_rules():
    p = DATA / "condition_rules.json"
    if not p.exists():
        print("condition_rules.json not found")
        return
    rules = json.loads(p.read_text(encoding="utf-8"))
    active = [r for r in rules if r.get("status") == "active"]
    triggered = [r for r in rules if r.get("status") == "triggered"]
    print(f"=== condition_rules.json (条件单: {len(active)} active / {len(triggered)} triggered) ===")
    print()
    print("-- Active (待触发) --")
    for r in active:
        print(f"  {r['asset']:12s} {r['signal']:5s} 入场={r['entry_price']:<12} SL={r['stop_loss']:<10} TP={r['take_profit']}")
    print()
    print("-- Triggered (已开仓) --")
    for r in triggered:
        print(f"  {r['asset']:12s} {r['signal']:5s} 入场={r['entry_price']:<12} SL={r['stop_loss']:<10} TP={r['take_profit']}")

if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    if arg in ("log", "trade_log", "all"):
        view_trade_log()
    if arg in ("history", "trade_history", "all"):
        view_trade_history()
    if arg in ("rules", "condition_rules", "all"):
        view_condition_rules()
