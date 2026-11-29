"""News Agent — v2.0: FinBERT local sentiment + threshold-based LLM deep analysis.

Layer 1 (always): FinBERT local scoring — zero token cost
Layer 2 (threshold): LLM deep analysis — only when |polarity| > 0.7
"""

import logging

from src.state import AgentState
from src.data.news_fetcher import fetch_rss_articles, score_article_relevance
from src.data.finbert_analyzer import analyze_articles_batch, aggregate_sentiment

logger = logging.getLogger("okx-multiasset-ai-trader.news-agent")


def news_agent(state: AgentState) -> dict:
    """v2.0 LangGraph node: Two-layer news analysis."""
    # Fetch RSS articles (last 1 day for monitoring, last 7 for weekly)
    articles = fetch_rss_articles(days=7)

    if not articles:
        return {
            "news_analysis": {
                "article_count": 0,
                "sentiment": "NEUTRAL",
                "avg_polarity": 0.0,
                "extreme": False,
            },
            "news_articles": [],
        }

    # Score relevance to our assets
    for a in articles:
        a["relevance"] = score_article_relevance(a)

    # Layer 1: FinBERT sentiment on all articles
    articles = analyze_articles_batch(articles)

    # Aggregate
    agg = aggregate_sentiment(articles)

    # Filter to relevant articles only for per-asset sentiment
    relevant_articles = [a for a in articles if a.get("relevance", 0) > 0.2]
    relevant_agg = aggregate_sentiment(relevant_articles) if relevant_articles else agg

    # Layer 2: LLM deep analysis (only if extreme sentiment)
    llm_analysis = None
    if agg.get("extreme"):
        llm_analysis = _llm_deep_analysis(articles, agg)
        if llm_analysis:
            logger.info(f"News LLM triggered: {llm_analysis.get('action', 'none')}")

    # Per-asset sentiment: filter the already-scored articles by each asset's
    # keywords and aggregate separately so the report shows distinct readings
    # instead of repeating the global aggregate on every row.
    from src.data.news_fetcher import get_articles_for_asset
    from src.utils.config import ASSETS

    asset_sentiments = {}
    for asset in ASSETS:
        asset_articles = get_articles_for_asset(articles, asset)
        if not asset_articles:
            asset_sentiments[asset] = {
                "sentiment": "NEUTRAL",
                "avg_polarity": 0.0,
                "article_count": 0,
                "top_headlines": [],
            }
            continue
        per_agg = aggregate_sentiment(asset_articles)
        asset_sentiments[asset] = {
            "sentiment": per_agg.get("sentiment", "NEUTRAL"),
            "avg_polarity": per_agg.get("avg_polarity", 0.0),
            "article_count": len(asset_articles),
            "top_headlines": [a["title"] for a in asset_articles[:5]],
        }

    return {
        "news_analysis": {
            "article_count": len(articles),
            "important_article_count": len(relevant_articles),
            "sentiment": agg.get("sentiment", "NEUTRAL"),
            "avg_polarity": agg.get("avg_polarity", 0.0),
            "extreme": agg.get("extreme", False),
            "positive_count": agg.get("positive_count", 0),
            "negative_count": agg.get("negative_count", 0),
            "neutral_count": agg.get("neutral_count", 0),
            "asset_sentiments": asset_sentiments,
            "relevant_sentiment": relevant_agg.get("sentiment", "NEUTRAL"),
            "relevant_polarity": relevant_agg.get("avg_polarity", 0),
            "llm_analysis": llm_analysis,
            "top_headlines": [
                a["title"] for a in sorted(articles, key=lambda x: -x.get("relevance", 0))[:10]
            ],
            "sentiment_detail": {
                "bull_ratio": agg.get("positive_count", 0) / max(agg.get("total", 1), 1),
                "bear_ratio": agg.get("negative_count", 0) / max(agg.get("total", 1), 1),
            },
            # v1.x compat fields
            "bull_score": round(agg.get("avg_polarity", 0), 2),
            "bear_score": round(-agg.get("avg_polarity", 0), 2) if agg.get("avg_polarity", 0) < 0 else 0,
            "key_events": [],
            "recent_12h": [],
            "article_titles": [
                {"title": a["title"], "source": a.get("source", ""), "pub": a.get("published", "")}
                for a in sorted(articles, key=lambda x: -x.get("relevance", 0))[:25]
            ],
            "coverage_days": 7,
            "text_article_count": len(articles),
            "word_freq": [],
            "keyword_freq": {},
            "bull_count": agg.get("positive_count", 0),
            "bear_count": agg.get("negative_count", 0),
            "macro_count": 0,
        },
        "news_articles": articles,
    }


def _llm_deep_analysis(articles: list[dict], sentiment: dict) -> dict | None:
    """Layer 2: LLM analysis only when sentiment is extreme."""
    from src.utils.config import get_settings
    settings = get_settings()
    if not settings.openai_api_key or not settings.openai_base_url:
        return None

    try:
        from openai import OpenAI
        import json

        client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url)

        # Get top 5 most relevant articles
        top = sorted(articles, key=lambda x: -x.get("relevance", 0))[:5]
        headlines = "\n".join(
            f"[{i+1}] {a['title']} (sentiment: {a.get('finbert', {}).get('label', '?')})"
            for i, a in enumerate(top)
        )

        prompt = f"""Analyze these financial news headlines and determine if urgent trading action is needed.

Current aggregate sentiment: {sentiment.get('sentiment', 'NEUTRAL')} (polarity: {sentiment.get('avg_polarity', 0)})

Headlines:
{headlines}

Output JSON only:
{{"action": "BUY"|"SELL"|"REDUCE"|"HOLD", "confidence": 0-100, "reasoning": "one sentence", "affected_assets": ["BTCUSDT", ...]}}"""

        resp = client.chat.completions.create(
            model=settings.openai_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=300,
        )
        raw = resp.choices[0].message.content

        # Extract JSON
        import re
        match = re.search(r'\{[\s\S]*\}', raw)
        if match:
            return json.loads(match.group(0))
        return None

    except Exception as e:
        logger.debug(f"News LLM analysis failed: {e}")
        return None