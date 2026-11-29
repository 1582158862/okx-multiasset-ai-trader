"""RSS News Fetcher — v2.0: multi-source financial news aggregation via feedparser."""

import re
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

import feedparser
import httpx

from src.utils.config import get_settings

logger = logging.getLogger("okx-multiasset-ai-trader.news")

# v2.0 RSS sources — general financial news for TradFi + crypto
RSS_FEEDS = [
    ("Bloomberg-Markets", "https://feeds.bloomberg.com/markets/news.rss"),
    ("Reuters-Business", "https://news.google.com/rss/search?q=site:reuters.com+business&hl=en-US&ceid=US:en"),
    ("CNBC-TopNews", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100003114"),
    ("MarketWatch", "https://feeds.marketwatch.com/marketwatch/topstories"),
    ("Yahoo-Finance", "https://finance.yahoo.com/news/rssindex"),
    ("CoinDesk-Markets", "https://www.coindesk.com/arc/outboundfeeds/rss/category/markets/"),
    ("CoinTelegraph", "https://cointelegraph.com/rss"),
]

# Asset-specific keyword mapping for relevance scoring
ASSET_KEYWORDS = {
    "TSLAUSDT": ["tesla", "tsla", "elon musk", "model 3", "model y", "cybertruck", "ev"],
    "ADBEUSDT": ["adobe", "adbe", "photoshop", "creative cloud", "shantanu narayen"],
    "MSFTUSDT": ["microsoft", "msft", "azure", "openai", "windows", "satya nadella", "copilot"],
    "HOODUSDT": ["robinhood", "hood", "trading app", "retail trading", "vlad tenev"],
    "SPYUSDT": ["s&p 500", "spy", "sp500", "stock market", "wall street", "equities"],
    "NVDAUSDT": ["nvidia", "nvda", "gpu", "h100", "b100", "blackwell", "jensen huang", "ai chip"],
    "BTCUSDT": ["bitcoin", "btc", "crypto", "cryptocurrency", "blockchain"],
    "XAUUSDT": ["gold", "xau", "precious metal", "bullion", "gold price"],
    "OPENAIUSDT": ["openai", "chatgpt", "gpt", "sam altman", "artificial intelligence"],
    "PLTRUSDT": ["palantir", "pltr", "data analytics", "peter thiel", "government contract"],
    "GOOGLUSDT": ["google", "googl", "alphabet", "gemini", "sundar pichai", "youtube", "search"],
}


def fetch_rss_articles(days: int = 1) -> list[dict]:
    """Fetch and parse RSS feeds, returning articles from the last N days.

    Returns:
        List of articles with: {title, link, published, source, summary}
    """
    settings = get_settings()
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=days)
    all_articles = []

    for source_name, url in RSS_FEEDS:
        try:
            resp = httpx.get(
                url,
                follow_redirects=True,
                timeout=15,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
                proxy=settings.httpx_proxy,
            )
            if resp.status_code != 200:
                continue

            feed = feedparser.parse(resp.text)
            for entry in feed.entries:
                # Parse published date
                pub_date = None
                if hasattr(entry, "published_parsed") and entry.published_parsed:
                    try:
                        pub_date = datetime(*entry.published_parsed[:6], tzinfo=timezone.utc)
                    except Exception:
                        pass

                if pub_date and pub_date < cutoff:
                    continue

                title = entry.get("title", "").strip()
                link = entry.get("link", "")
                summary = entry.get("summary", "") or entry.get("description", "")
                # Strip HTML tags from summary
                summary = re.sub(r"<[^>]+>", "", summary)[:500]

                if title:
                    all_articles.append({
                        "title": title,
                        "link": link,
                        "published": pub_date.isoformat() if pub_date else "",
                        "source": source_name,
                        "summary": summary,
                    })
        except Exception as e:
            logger.debug(f"RSS {source_name} failed: {e}")

    # Deduplicate by title (case-insensitive)
    seen = set()
    deduped = []
    for a in all_articles:
        key = a["title"].lower()[:100]
        if key not in seen:
            seen.add(key)
            deduped.append(a)

    return deduped


def score_article_relevance(article: dict) -> float:
    """Score how relevant an article is to our trading assets (0-1).

    Higher score = more likely to impact our portfolio.
    """
    text = (article["title"] + " " + article.get("summary", "")).lower()
    max_score = 0.0
    for asset, keywords in ASSET_KEYWORDS.items():
        asset_score = 0.0
        for kw in keywords:
            if kw in text:
                # Multi-word keywords get higher weight
                weight = 2.0 if " " in kw else 1.0
                asset_score += weight
        max_score = max(max_score, asset_score)
    return min(max_score / 5.0, 1.0)  # normalize to 0-1


def get_articles_for_asset(articles: list[dict], asset: str) -> list[dict]:
    """Filter articles relevant to a specific asset."""
    keywords = ASSET_KEYWORDS.get(asset, [])
    if not keywords:
        return []
    relevant = []
    for a in articles:
        text = (a["title"] + " " + a.get("summary", "")).lower()
        if any(kw in text for kw in keywords):
            relevant.append(a)
    return relevant