"""LangGraph AgentState definition — v2.0 multi-asset."""

from typing import Any

from pydantic import BaseModel
from typing_extensions import TypedDict


class SignalResult(BaseModel):
    """Structured output from each agent."""
    signal: str  # LONG / SHORT / HOLD
    confidence: int  # 0-100
    reasoning: str
    stop_loss: float | None = None
    take_profit: float | None = None
    entry_price: float | None = None
    position_pct: int = 0


class AssetAnalysis(BaseModel):
    """Per-asset analysis result."""
    asset: str
    ta: SignalResult | None = None
    ta_details: list[dict] | None = None
    fusion: dict[str, Any] | None = None
    macro_impact: int = 0
    news_sentiment: float = 0.0


class AgentState(TypedDict, total=False):
    """LangGraph state — v2.0 multi-asset."""
    # --- Input data ---
    market_data: dict[str, Any]          # {asset: {daily, hourly, ...}, fear_greed}
    macro_data: dict[str, Any]           # FRED data
    account_data: dict[str, Any]
    fear_greed: Any
    news_analysis: dict[str, Any] | None  # FinBERT aggregated sentiment
    news_articles: list[dict] | None      # Raw articles with FinBERT scores

    # --- Per-asset results ---
    asset_results: dict[str, AssetAnalysis]  # {asset: AssetAnalysis}

    # --- Macro ---
    macro_signal: SignalResult | None
    macro_details: list[dict] | None
    macro_bias: str  # RISK_ON / RISK_OFF / NEUTRAL

    # --- Fusion outputs (top candidates) ---
    selected_assets: list[str]  # Top 1-3 assets selected for trading
    asset_fusion: dict[str, dict]  # {asset: fusion_dict}

    # --- Risk output ---
    risk_assessment: dict[str, Any] | None

    # --- P&L tracking ---
    pnl_record: dict[str, Any] | None
    performance_summary: dict[str, Any] | None

    # --- Portfolio output ---
    final_report: dict[str, Any] | None

    # --- Context ---
    last_report: dict | None

    # --- Fed Watch outputs (kept, lower weight) ---
    fed_attitude: SignalResult | None
    fed_details: dict | None

    # --- v1.x compat (for gradual migration) ---
    ta_btc: SignalResult | None
    ta_xauusd: SignalResult | None
    ta_btc_details: list[dict] | None
    ta_xauusd_details: list[dict] | None
    fusion_btc: dict[str, Any] | None
    fusion_xau: dict[str, Any] | None
    fusion_btc_details: dict[str, Any] | None
    fusion_xau_details: dict[str, Any] | None
    grid_btc: dict | None
    grid_xau: dict | None
    news_turn: dict[str, Any] | None