"""Configuration loaded from .env and pydantic-settings — v2.0 multi-asset."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[2]

# v2.0: 11 fixed trading pairs (verified on OKX demo, all USDT:USDT perpetuals)
ASSETS = [
    "TSLAUSDT", "ADBEUSDT", "MSFTUSDT", "HOODUSDT", "SPYUSDT",
    "NVDAUSDT", "BTCUSDT", "XAUUSDT", "OPENAIUSDT", "PLTRUSDT", "GOOGLUSDT",
]

# ccxt symbol format: e.g. "BTC/USDT:USDT"
def asset_to_symbol(asset: str) -> str:
    """Convert short asset name to ccxt OKX swap symbol."""
    base = asset.replace("USDT", "")
    return f"{base}/USDT:USDT"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── OKX ──
    okx_api_key: str = ""
    okx_secret_key: str = ""
    okx_passphrase: str = ""
    # Demo (simulated) vs live. Defaults to demo so a missing flag can never
    # route orders to the real account. Set OKX_DEMO=false in .env for live.
    okx_demo: bool = True

    # ── FRED ──
    fred_api_key: str = ""

    # ── Telegram ──
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""

    # ── LLM (OpenRouter) ──
    openai_api_key: str = ""
    openai_base_url: str = ""
    openai_model: str = "gpt-4o-mini"

    # ── Schedule ──
    schedule_day: str = "fri"       # v2.0: Friday
    schedule_hour: int = 21

    # ── Capital (v2.0: full-capital mode, reads from OKX at runtime) ──
    initial_capital: int = 80000  # fallback only; actual balance read from OKX
    trading_capital: int = 80000  # fallback only; risk_agent reads OKX balance

    # ── Network ──
    # Optional HTTP/HTTPS proxy. Leave empty in .env for a direct connection
    # (most users). Set PROXY_URL=http://127.0.0.1:7897 if your network needs one.
    proxy_url_setting: str = ""

    # ── Monitor ──
    monitor_interval_seconds: int = 30   # 30 seconds — reduce miss window for fast price moves
    news_sentiment_threshold: float = 0.7  # FinBERT trigger threshold

    @property
    def proxy_url(self) -> str:
        return self.proxy_url_setting.strip()

    @property
    def httpx_proxy(self):
        """Proxy argument for httpx calls; None means a direct connection."""
        return self.proxy_url or None

    @property
    def ccxt_proxies(self):
        """ccxt 'proxies' dict; None means a direct connection (do not set the key)."""
        if not self.proxy_url:
            return None
        return {"http": self.proxy_url, "https": self.proxy_url}

    @property
    def db_path(self) -> Path:
        return ROOT_DIR / "data" / "trades.db"

    @property
    def signals_db_path(self) -> Path:
        return ROOT_DIR / "data" / "signals.db"

    @property
    def journal_db_path(self) -> Path:
        return ROOT_DIR / "data" / "decision_journal.db"

    @property
    def log_path(self) -> Path:
        return ROOT_DIR / "logs" / "okx-multiasset-ai-trader.log"

    @property
    def monitor_log_path(self) -> Path:
        return ROOT_DIR / "logs" / "monitor.log"

    @property
    def finbert_cache_dir(self) -> Path:
        return ROOT_DIR / "data" / "finbert_model"


@lru_cache
def get_settings() -> Settings:
    return Settings()