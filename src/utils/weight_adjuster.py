"""Dynamic weight adjustment system with learning from historical accuracy.

Features:
1. TA sub-strategy dynamic weights with win/loss streaks
2. Macro indicator accuracy tracking
3. News sentiment weight adjustment
4. TA vs Macro weight split dynamic shifting (40-70% boundaries)
5. Missed opportunity reflection (空仓错过反思)
6. All weights persisted to SQLite and context snapshot
"""

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.utils.config import get_settings


# TA sub-strategy names and initial weights (from ta_agent.py)
TA_STRATEGY_WEIGHTS = {
    "trend": 25,
    "mean_reversion": 20,
    "momentum": 20,
    "volume_flow": 15,
    "volatility_breakout": 10,
    "market_structure": 10,
    "trend_enhanced": 15,
    "reversal": 15,
}

# Macro indicator names (from macro.py)
MACRO_INDICATORS = [
    "CPI",
    "US10Y",
    "VIX 恐慌指数",
    "金油比",
    "美元指数(DXY)",
    "就业",
    "制造业PMI",
    "新闻情绪",  # Added as 8th indicator
]

# Initial configuration
INITIAL_CONFIG = {
    "ta_weights": TA_STRATEGY_WEIGHTS,
    "macro_weights": {ind: 1.0 for ind in MACRO_INDICATORS},  # 1.0 = base weight
    "news_weight_factor": 1.0,  # Multiplier for news sentiment overlay
    "ta_macro_split": {"ta": 0.6, "macro": 0.4},  # TA:Macro ratio (sum to 1.0)
    "fed_weight": 0.2,  # Fed baseline weight (20% of total fusion)
    "news_weight": 0.0,  # Initial News weight (will be embedded in macro)
    "learning_rate": 0.05,  # Base adjustment per correct/incorrect
    "streak_bonus": 0.1,  # Extra bonus for consecutive wins
    "streak_penalty": 0.1,  # Extra penalty for consecutive losses
    "min_ta_weight": 0.1,  # Minimum weight for TA sub-strategies
    "min_macro_weight": 0.1,  # Minimum weight for macro indicators
    "ta_macro_boundaries": (0.4, 0.7),  # TA weight min/max (Macro = 1 - TA)
    "fed_weight_bounds": (0.1, 0.35),  # Min/max Fed weight
    "last_updated": None,
    "version": "1.1",
}


class WeightAdjuster:
    """Dynamic weight manager with learning capabilities."""

    def __init__(self, db_path: Path | None = None):
        self.settings = get_settings()
        self.db_path = db_path or self.settings.db_path
        self.weights = self._load_current_weights()
        self._init_tables()

    def _init_tables(self):
        """Initialize database tables for weight tracking."""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()

        # Weight history table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS weight_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                week TEXT NOT NULL,
                ta_weights TEXT NOT NULL,  -- JSON dict
                macro_weights TEXT NOT NULL,  -- JSON dict
                fed_weight REAL DEFAULT 0.0,
                news_weight REAL DEFAULT 0.0,
                ta_macro_fed_split TEXT NOT NULL,  -- JSON dict
                performance_summary TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Strategy accuracy tracking (more granular than agent_accuracy)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS strategy_accuracy (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                week TEXT NOT NULL,
                strategy_type TEXT NOT NULL,  -- 'ta', 'macro', 'news', 'fed'
                strategy_name TEXT NOT NULL,
                signal_given TEXT,  -- LONG/SHORT/HOLD
                actual_result TEXT,  -- UP/DOWN/FLAT (based on price change)
                is_correct INTEGER,  -- 1/0
                confidence INTEGER,
                streak_count INTEGER DEFAULT 0,
                win_streak INTEGER DEFAULT 0,
                loss_streak INTEGER DEFAULT 0,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.commit()
        conn.close()

    def _load_current_weights(self) -> Dict[str, Any]:
        """Load current weights from database or use initial config."""
        try:
            conn = sqlite3.connect(str(self.db_path))
            cursor = conn.cursor()
            cursor.execute(
                "SELECT ta_weights, macro_weights, fed_weight, news_weight, ta_macro_fed_split "
                "FROM weight_history ORDER BY week DESC LIMIT 1"
            )
            row = cursor.fetchone()
            conn.close()

            if row:
                split_data = json.loads(row[4])
                return {
                    "ta_weights": json.loads(row[0]),
                    "macro_weights": json.loads(row[1]),
                    "fed_weight": row[2] or INITIAL_CONFIG["fed_weight"],
                    "news_weight": row[3],
                    "ta_macro_split": split_data.get("ta_macro_split", {"ta": 0.6, "macro": 0.4}),
                    "fed_weight_raw": split_data.get("fed", INITIAL_CONFIG["fed_weight"]),
                }
        except (sqlite3.Error, json.JSONDecodeError):
            pass

        # Return initial config
        return INITIAL_CONFIG.copy()

    def record_accuracy(self, week: str, strategy_type: str, strategy_name: str,
                       signal_given: str, actual_result: str, is_correct: bool,
                       confidence: int = 50):
        """Record accuracy of a specific strategy/indicator."""
        # Get current streak
        streak_info = self._get_streak_info(strategy_type, strategy_name)
        streak_count = streak_info["streak_count"]
        win_streak = streak_info["win_streak"] + 1 if is_correct else 0
        loss_streak = streak_info["loss_streak"] + 1 if not is_correct else 0

        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO strategy_accuracy
            (week, strategy_type, strategy_name, signal_given, actual_result,
             is_correct, confidence, streak_count, win_streak, loss_streak)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (week, strategy_type, strategy_name, signal_given, actual_result,
              1 if is_correct else 0, confidence, streak_count, win_streak, loss_streak))
        conn.commit()
        conn.close()

        # Update weights based on accuracy
        self._update_weights(strategy_type, strategy_name, is_correct,
                            streak_count, win_streak, loss_streak)

    def _get_streak_info(self, strategy_type: str, strategy_name: str) -> Dict[str, Any]:
        """Get current streak information for a strategy."""
        try:
            conn = sqlite3.connect(str(self.db_path))
            cursor = conn.cursor()
            cursor.execute("""
                SELECT win_streak, loss_streak, streak_count
                FROM strategy_accuracy
                WHERE strategy_type = ? AND strategy_name = ?
                ORDER BY week DESC LIMIT 1
            """, (strategy_type, strategy_name))
            row = cursor.fetchone()
            conn.close()

            if row:
                return {
                    "win_streak": row[0] or 0,
                    "loss_streak": row[1] or 0,
                    "streak_count": row[2] or 0,
                }
        except sqlite3.Error:
            pass

        return {"win_streak": 0, "loss_streak": 0, "streak_count": 0}

    def _update_weights(self, strategy_type: str, strategy_name: str,
                       is_correct: bool, streak_count: int,
                       win_streak: int, loss_streak: int):
        """Update weights based on performance."""
        learning_rate = self.weights.get("learning_rate", 0.05)
        streak_bonus = self.weights.get("streak_bonus", 0.1)
        streak_penalty = self.weights.get("streak_penalty", 0.1)

        # Calculate adjustment factor
        if is_correct:
            # Correct: increase weight
            streak_multiplier = 1.0 + (streak_bonus * min(win_streak, 5) / 5.0)
            adjustment = learning_rate * streak_multiplier
        else:
            # Incorrect: decrease weight
            streak_multiplier = 1.0 + (streak_penalty * min(loss_streak, 5) / 5.0)
            adjustment = -learning_rate * streak_multiplier

        # Apply adjustment to appropriate weight
        if strategy_type == "ta":
            if strategy_name in self.weights["ta_weights"]:
                current = self.weights["ta_weights"][strategy_name]
                new_weight = current * (1.0 + adjustment)
                # Apply bounds
                min_weight = self.weights.get("min_ta_weight", 0.1)
                max_weight = 50  # Upper bound (from initial max 25)
                self.weights["ta_weights"][strategy_name] = max(min_weight, min(new_weight, max_weight))

        elif strategy_type == "macro":
            if strategy_name in self.weights["macro_weights"]:
                current = self.weights["macro_weights"][strategy_name]
                new_weight = current * (1.0 + adjustment)
                # Apply bounds
                min_weight = self.weights.get("min_macro_weight", 0.1)
                max_weight = 3.0  # Upper bound (3x base weight)
                self.weights["macro_weights"][strategy_name] = max(min_weight, min(new_weight, max_weight))

        elif strategy_type == "news":
            # News weight factor adjustment
            current = self.weights.get("news_weight_factor", 1.0)
            new_factor = current * (1.0 + adjustment)
            self.weights["news_weight_factor"] = max(0.5, min(new_factor, 2.0))

        # Update TA vs Macro split based on overall performance
        self._update_ta_macro_split()

    def _update_ta_macro_split(self):
        """Dynamically adjust TA vs Macro weight split based on recent performance."""
        # Get recent accuracy for TA and Macro
        ta_perf = self._get_recent_performance("ta")
        macro_perf = self._get_recent_performance("macro")

        if ta_perf["total"] == 0 or macro_perf["total"] == 0:
            return  # Not enough data

        ta_win_rate = ta_perf["correct"] / ta_perf["total"]
        macro_win_rate = macro_perf["correct"] / macro_perf["total"]

        # Calculate weight shift (positive favors TA, negative favors Macro)
        # If TA performs better, increase TA weight; if Macro performs better, increase Macro weight
        perf_diff = ta_win_rate - macro_win_rate

        # Shift by up to 0.15 based on performance difference
        max_shift = 0.15
        shift = (perf_diff * max_shift) * 0.5  # Dampened shift

        current_ta_weight = self.weights["ta_macro_split"].get("ta", 0.6)
        new_ta_weight = current_ta_weight + shift

        # Apply boundaries
        min_ta, max_ta = self.weights.get("ta_macro_boundaries", (0.4, 0.7))
        new_ta_weight = max(min_ta, min(new_ta_weight, max_ta))

        self.weights["ta_macro_split"]["ta"] = new_ta_weight
        self.weights["ta_macro_split"]["macro"] = 1.0 - new_ta_weight

    def _get_recent_performance(self, strategy_type: str, weeks: int = 8) -> Dict[str, Any]:
        """Get recent performance for a strategy type."""
        try:
            conn = sqlite3.connect(str(self.db_path))
            cursor = conn.cursor()
            cursor.execute("""
                SELECT COUNT(*) as total,
                       SUM(CASE WHEN is_correct = 1 THEN 1 ELSE 0 END) as correct
                FROM strategy_accuracy
                WHERE strategy_type = ?
                AND week IN (
                    SELECT DISTINCT week FROM strategy_accuracy
                    ORDER BY week DESC LIMIT ?
                )
            """, (strategy_type, weeks))
            row = cursor.fetchone()
            conn.close()

            if row:
                return {"total": row[0] or 0, "correct": row[1] or 0}
        except sqlite3.Error:
            pass

        return {"total": 0, "correct": 0}

    def save_weights(self, week: str, performance_summary: Dict[str, Any] = None):
        """Save current weights to database."""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()

        # Prepare split dict (for new architecture with Fed)
        split_dict = {
            "ta_macro_split": self.weights["ta_macro_split"],
            "fed": self.weights.get("fed_weight", INITIAL_CONFIG["fed_weight"]),
        }

        cursor.execute("""
            INSERT INTO weight_history
            (week, ta_weights, macro_weights, fed_weight, news_weight, ta_macro_fed_split, performance_summary)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            week,
            json.dumps(self.weights["ta_weights"]),
            json.dumps(self.weights["macro_weights"]),
            self.weights.get("fed_weight", 0.0),
            self.weights.get("news_weight", 0.0),
            json.dumps(split_dict),
            json.dumps(performance_summary) if performance_summary else None,
        ))

        conn.commit()
        conn.close()

        # Also update last_updated
        self.weights["last_updated"] = week

    def get_ta_weight(self, strategy_name: str) -> float:
        """Get current weight for a TA sub-strategy."""
        return self.weights["ta_weights"].get(strategy_name, TA_STRATEGY_WEIGHTS.get(strategy_name, 10))

    def get_macro_weight(self, indicator_name: str) -> float:
        """Get current weight for a macro indicator."""
        return self.weights["macro_weights"].get(indicator_name, 1.0)

    def get_ta_macro_split(self) -> Tuple[float, float]:
        """Get TA vs Macro weight split."""
        split = self.weights["ta_macro_split"]
        return split.get("ta", 0.6), split.get("macro", 0.4)

    def get_news_weight_factor(self) -> float:
        """Get news sentiment weight factor."""
        return self.weights.get("news_weight_factor", 1.0)

    def check_missed_opportunity(self, last_report: Dict[str, Any],
                                current_price: float, last_price: float,
                                symbol: str = "BTC") -> str | None:
        """Check for missed opportunity and record accuracy impact for strategies.

        Threshold: price change >= 10% while signal was HOLD.
        Rewards strategies that gave the correct directional signal,
        penalizes strategies that gave HOLD or opposite direction.

        Returns reflection text if opportunity was missed, None otherwise.
        """
        if not last_report:
            return None

        week = last_report.get("week", "")
        if not week:
            return None

        # Calculate price change
        if last_price <= 0 or current_price <= 0:
            return None

        price_change_pct = (current_price - last_price) / last_price * 100
        actual_dir = "UP" if price_change_pct > 0 else "DOWN"
        abs_change = abs(price_change_pct)

        # Threshold: 10%
        if abs_change < 10:
            return None

        # Check if overall signal was HOLD (missed opportunity)
        sig_key = f"{symbol.lower()}_signal"
        last_signal = last_report.get(sig_key, "HOLD")
        if last_signal not in ("HOLD",):
            return None  # Had a position, not a missed opportunity

        # --- Reward/punish TA sub-strategies ---
        ta_details = last_report.get("btc", {}).get("ta_details", []) if symbol == "BTC" else last_report.get("xauusd", {}).get("ta_details", [])

        for d in ta_details:
            strat_sig = d.get("signal", "HOLD")
            if strat_sig == "HOLD":
                # HOLD when price moved 10%+ → penalty
                self.record_accuracy(
                    week=week,
                    strategy_type="ta",
                    strategy_name=_map_ta_strat_name(d.get("strategy_name", "")),
                    signal_given="HOLD",
                    actual_result=actual_dir,
                    is_correct=False,
                    confidence=d.get("confidence", 20)
                )
            elif (strat_sig == "LONG" and actual_dir == "UP") or (strat_sig == "SHORT" and actual_dir == "DOWN"):
                # Correct directional signal but was overridden → reward
                self.record_accuracy(
                    week=week,
                    strategy_type="ta",
                    strategy_name=_map_ta_strat_name(d.get("strategy_name", "")),
                    signal_given=strat_sig,
                    actual_result=actual_dir,
                    is_correct=True,
                    confidence=d.get("confidence", 50)
                )
            elif (strat_sig == "LONG" and actual_dir == "DOWN") or (strat_sig == "SHORT" and actual_dir == "UP"):
                # Wrong directional signal → penalty
                self.record_accuracy(
                    week=week,
                    strategy_type="ta",
                    strategy_name=_map_ta_strat_name(d.get("strategy_name", "")),
                    signal_given=strat_sig,
                    actual_result=actual_dir,
                    is_correct=False,
                    confidence=d.get("confidence", 50)
                )

        direction = "上涨" if price_change_pct > 0 else "下跌"
        return (f"【空仓错过反思】上周{symbol}空仓期间价格{direction}{abs_change:.1f}%。"
                f"反思：方向正确的子策略应奖励权重，HOLD/反向的子策略应惩罚。")

    def adjust_news_sentiment_impact(self, news_sentiment: str,
                                   was_correct: bool) -> float:
        """Adjust news sentiment impact based on accuracy.

        Returns adjusted impact multiplier.
        Base: BULLISH=+1, BEARISH=-1, NEUTRAL=0
        If correct: increase to ±1.6 (±8 in old scale)
        If incorrect: reduce to ±0.4 (±2 in old scale)
        """
        if news_sentiment == "BULLISH":
            base_impact = 1.0
        elif news_sentiment == "BEARISH":
            base_impact = -1.0
        else:
            return 0.0

        # Apply weight factor
        weight_factor = self.get_news_weight_factor()

        if was_correct:
            # Correct: increase impact
            adjusted = base_impact * weight_factor * 1.6
        else:
            # Incorrect: reduce impact
            adjusted = base_impact * weight_factor * 0.4

        return adjusted

    def get_fed_weight(self) -> float:
        """Get current Fed weight."""
        return self.weights.get("fed_weight", 0.2)

    def get_weights_summary(self) -> Dict[str, Any]:
        """Get a summary of current weights for reporting."""
        return {
            "ta_weights": self.weights["ta_weights"],
            "macro_weights": {k: v for k, v in self.weights["macro_weights"].items()
                            if abs(v - 1.0) > 0.1},  # Only show significant deviations
            "ta_macro_split": self.weights["ta_macro_split"],
            "news_weight_factor": self.weights.get("news_weight_factor", 1.0),
            "fed_weight": self.weights.get("fed_weight", 0.0),
            "last_updated": self.weights.get("last_updated"),
        }


# Global instance for easy access
_weight_adjuster_instance: WeightAdjuster | None = None

def get_weight_adjuster() -> WeightAdjuster:
    """Get singleton instance of WeightAdjuster."""
    global _weight_adjuster_instance
    if _weight_adjuster_instance is None:
        _weight_adjuster_instance = WeightAdjuster()
    return _weight_adjuster_instance


def _map_ta_strat_name(name: str) -> str:
    """Map Chinese TA strategy names to WeightAdjuster keys."""
    name_map = {
        "趋势跟踪": "trend",
        "趋势增强": "trend_enhanced",
        "均值回归": "mean_reversion",
        "动量": "momentum",
        "资金流/量价": "volume_flow",
        "波动率/突破": "volatility_breakout",
        "市场结构": "market_structure",
        "均值反转": "reversal",
    }
    return name_map.get(name, name)