"""FinBERT Sentiment Analyzer — v2.0: local financial sentiment analysis, zero token cost.

Uses ProsusAI/finBERT (⭐2194) for financial text sentiment classification.
Model is ~500MB, downloaded once and cached to data/finbert_model/.

Architecture:
  Layer 1 (always): FinBERT local scoring — fast, free, runs every 5 min
  Layer 2 (threshold): LLM deep analysis — only when |positive - negative| > 0.7
"""

import logging
from pathlib import Path
from typing import Optional

from src.utils.config import get_settings

logger = logging.getLogger("okx-multiasset-ai-trader.finbert")

# Lazy-loaded model cache
_pipeline = None
_model_loaded = False


def _load_pipeline():
    """Load FinBERT pipeline lazily (first call only)."""
    global _pipeline, _model_loaded
    if _model_loaded:
        return _pipeline

    from transformers import pipeline

    settings = get_settings()
    cache_dir = settings.finbert_cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Use proxy for model download if configured
    import os
    if settings.proxy_url:
        os.environ.setdefault("HTTP_PROXY", settings.proxy_url)
        os.environ.setdefault("HTTPS_PROXY", settings.proxy_url)

    try:
        _pipeline = pipeline(
            "text-classification",
            model="ProsusAI/finbert",
            cache_dir=str(cache_dir),
            device=-1,  # CPU
        )
        _model_loaded = True
        logger.info("FinBERT model loaded successfully")
        return _pipeline
    except Exception as e:
        logger.error(f"Failed to load FinBERT model: {e}")
        _model_loaded = True  # don't retry
        return None


def analyze_sentiment(text: str) -> Optional[dict]:
    """Run FinBERT sentiment analysis on a single text.

    Args:
        text: News headline or short text

    Returns:
        {"label": "positive"|"negative"|"neutral", "score": 0.0-1.0, "polarity": -1.0 to 1.0}
        or None if model unavailable.
    """
    pipe = _load_pipeline()
    if pipe is None:
        return None

    try:
        # FinBERT works best with shorter texts (headlines)
        text = text[:512]
        result = pipe(text)[0]
        label = result["label"]
        score = result["score"]

        # Calculate polarity: positive=1, neutral=0, negative=-1
        if label == "positive":
            polarity = score
        elif label == "negative":
            polarity = -score
        else:
            polarity = 0.0

        return {
            "label": label,
            "score": round(score, 4),
            "polarity": round(polarity, 4),
        }
    except Exception as e:
        logger.debug(f"FinBERT inference error: {e}")
        return None


def analyze_articles_batch(articles: list[dict]) -> list[dict]:
    """Run FinBERT on a batch of articles, annotating each with sentiment.

    Returns articles with added "finbert" field.
    """
    for article in articles:
        text = article.get("title", "")
        sentiment = analyze_sentiment(text)
        article["finbert"] = sentiment

    return articles


def aggregate_sentiment(articles: list[dict]) -> dict:
    """Aggregate FinBERT sentiment across all articles.

    Returns:
        {
            "avg_polarity": -1.0 to 1.0,
            "positive_count": int,
            "negative_count": int,
            "neutral_count": int,
            "total": int,
            "sentiment": "BULLISH"|"BEARISH"|"NEUTRAL",
            "extreme": bool,  # True if |avg_polarity| > threshold
        }
    """
    settings = get_settings()
    polarities = []
    counts = {"positive": 0, "negative": 0, "neutral": 0}

    for a in articles:
        fb = a.get("finbert")
        if fb and fb.get("polarity") is not None:
            polarities.append(fb["polarity"])
            counts[fb.get("label", "neutral")] += 1

    total = len(polarities)
    if total == 0:
        return {
            "avg_polarity": 0.0,
            "positive_count": 0,
            "negative_count": 0,
            "neutral_count": 0,
            "total": 0,
            "sentiment": "NEUTRAL",
            "extreme": False,
        }

    avg_pol = sum(polarities) / total
    threshold = settings.news_sentiment_threshold

    if avg_pol > 0.15:
        sentiment = "BULLISH"
    elif avg_pol < -0.15:
        sentiment = "BEARISH"
    else:
        sentiment = "NEUTRAL"

    return {
        "avg_polarity": round(avg_pol, 4),
        "positive_count": counts["positive"],
        "negative_count": counts["negative"],
        "neutral_count": counts["neutral"],
        "total": total,
        "sentiment": sentiment,
        "extreme": abs(avg_pol) > threshold,
    }


def is_available() -> bool:
    """Check if FinBERT model is loaded and available."""
    pipe = _load_pipeline()
    return pipe is not None