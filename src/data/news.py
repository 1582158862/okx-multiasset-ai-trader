"""News fetching — RSS with importance scoring, improved keyword analysis + optional LLM sentiment."""

import re
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime

import httpx

from src.utils.config import get_settings, Settings

# RSS feeds with rich description content
RSS_FEEDS = [
    ("CoinDesk-Markets", "https://www.coindesk.com/arc/outboundfeeds/rss/category/markets/", 1.5),
    ("CoinDesk-All", "https://www.coindesk.com/arc/outboundfeeds/rss/", 1.3),
    ("CoinTelegraph", "https://cointelegraph.com/rss", 1.2),
    ("Decrypt", "https://decrypt.co/feed", 1.0),
    ("TheBlock", "https://www.theblock.co/rss.xml", 1.1),
]

MACRO_RSS = [
    ("Reuters-Business", "https://www.reuters.com/rssFeed/businessNews", 1.3),
    ("FinancialTimes", "https://www.ft.com/markets?format=rss", 1.2),
    ("Fed-All", "https://www.federalreserve.gov/feeds/press_all.xml", 1.5),
]

# Noise words to REMOVE from frequency analysis — these carry no directional information
NOISE_WORDS = frozenset(
    "bitcoin btc ethereum eth crypto market trading price coin token new week day report latest "
    "today first last also said would could just that this they them which their were have been "
    "what when will been now after over under between through during before since about more "
    "some very from without into upon only make like each then these them its been going come "
    "against much other where back there here come take get made find know think said says "
    "using according block chain blockchain solana ada xrp defi nft launch project company "
    "business people person man woman year years time thing place things us said says says "
    "told reported announced recently update data number large small high low big good bad".split()
)

# Stop words for general text processing
STOP_WORDS = frozenset(
    "the a an and or is in to of for with on at by from are was be his has but not have had "
    "its been our your which who whom how when if as so than too very just about above after "
    "again all because being before between both can each few further while same should ".split()
)

# Event keywords — these define IMPORTANT news worth tracking
EVENT_KEYWORDS = [
    ("SEC", 1.5),
    ("ETF", 2.0),
    ("etf", 1.8),
    ("FOMC", 2.0),
    ("Powell", 1.5),
    ("hack", 2.5),
    ("stolen", 2.0),
    ("breach", 2.0),
    ("bankrupt", 2.5),
    ("liquidation", 1.5),
    ("sanction", 1.5),
    ("regulation", 1.2),
    ("regulatory", 1.2),
    ("ban", 1.5),
    ("probe", 1.5),
    ("investigation", 1.5),
    ("lawsuit", 1.5),
    ("crash", 1.5),
    ("collapse", 2.0),
    ("fraud", 1.5),
    ("manipulation", 1.5),
    ("war", 1.5),
    ("conflict", 1.2),
    ("tariff", 1.0),
    ("inflation", 1.2),
    ("rate hike", 1.5),
    ("rate cut", 1.5),
    ("treasury", 1.0),
    ("BlackRock", 1.2),
    ("Fidelity", 1.0),
    ("halving", 1.5),
    ("upgrade", 0.8),
    ("fork", 1.0),
    ("whale", 1.0),
    ("adoption", 1.0),
    ("approval", 1.2),
    ("inflow", 0.8),
    ("outflow", 0.8),
    ("record", 0.8),
    ("milestone", 0.8),
    ("partnership", 0.8),
    ("delisting", 1.5),
    ("compliance", 1.0),
    ("debt ceiling", 1.5),
    ("GDP", 0.8),
    ("recession", 1.5),
    ("employment", 1.0),
]

BULLISH_KW = [
    "etf", "adoption", "rally", "surge", "bull", "breakout", "institutional",
    "approval", "halving", "milestone", "record", "inflow", "whale buy",
    "accumulation", "upgrade", "partner", "launch", "bullish", "rebound",
    "all-time high", "mass adoption", "greenlight", "bull run",
]
BEARISH_KW = [
    "ban", "crackdown", "hack", "stolen", "crash", "collapse", "ponzi",
    "fraud", "bankruptcy", "sec", "lawsuit", "bear", "dump", "restrict",
    "prohibit", "probe", "investigate", "liquidation", "exploit", "manipulation",
    "delist", "warning", "bubble", "scam", "rug pull",
]
MACRO_KW = [
    "inflation", "cpi", "fed", "rate cut", "rate hike", "dollar", "dxy",
    "recession", "quantitative", "stimulus", "treasury", "yield",
    "employment", "nfp", "gdp", "pmi",
]


def _importance_score(title: str, description: str, source_weight: float) -> float:
    """
    Score article importance 0-10.
    High score = real market-moving event. Low score = noise/opinion.
    """
    text = (title + " " + description).lower()
    score = 0.0

    # Event keyword matches (weighted)
    for keyword, weight in EVENT_KEYWORDS:
        if keyword.lower() in text:
            score += weight * 2

    # Title length: very short (<30 chars) or very long (>200) are less informative
    if 40 <= len(title) <= 180:
        score += 0.5

    # Source credibility boost (already in source_weight, but title prominence matters)
    if source_weight > 1.3:
        score += 1.0

    # Multiple event mentions in same article = higher importance
    event_count = sum(1 for kw, _ in EVENT_KEYWORDS if kw.lower() in text)
    if event_count >= 2:
        score += 2.0

    # Base score from source credibility
    score += source_weight * 0.5

    # Cap at 10
    return min(score, 10.0)


def _keyword_sentiment(title: str, description: str) -> dict:
    """Improved keyword-based sentiment with weighted event scoring."""
    text = (title + " " + description).lower()
    bullish_score = 0
    bearish_score = 0

    for kw in BULLISH_KW:
        if kw.lower() in text:
            # Longer phrases carry more weight than single words
            weight = 2.0 if " " in kw else 1.0
            bullish_score += weight

    for kw in BEARISH_KW:
        if kw.lower() in text:
            weight = 2.0 if " " in kw else 1.0
            bearish_score += weight

    total = bullish_score + bearish_score
    if total == 0:
        return {"direction": "neutral", "confidence": 0, "reason": f"无关键词匹配 ({title[:60]})"}

    bull_pct = bullish_score / total
    bear_pct = bearish_score / total

    if bull_pct > 0.65:
        direction = "bullish"
    elif bear_pct > 0.65:
        direction = "bearish"
    else:
        direction = "neutral"

    confidence = int(min((max(bull_pct, bear_pct)) * 100, 90))
    reason = f"bull_score={bullish_score:.1f}, bear_score={bearish_score:.1f}"

    return {"direction": direction, "confidence": confidence, "reason": reason}


def _llm_sentiment(articles: list[dict]) -> list[dict]:
    """
    Use LLM to analyze sentiment of important articles.
    Falls back to keyword analysis if LLM unavailable.
    """
    settings = get_settings()
    if not settings.openai_api_key or not settings.openai_base_url:
        # Fallback: keyword-based per-article sentiment
        for a in articles:
            a["sentiment"] = _keyword_sentiment(a["title"], a.get("description", ""))
        return articles

    try:
        from openai import OpenAI
        client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url)

        # Batch analyze in groups of 10 for efficiency
        for i in range(0, len(articles), 10):
            batch = articles[i:i+10]
            text_batch = "\n".join(
                f"[{j+1}] {a['title']} — {a.get('description', '')[:200]}" for j, a in enumerate(batch)
            )
            prompt = f"""分析以下加密市场新闻的市场情绪。只关注对 BTC 价格和整体市场的 directional impact。
每条新闻返回 JSON: {{"direction": "bullish"/"bearish"/"neutral", "confidence": 0-100, "reason": "一句话"}}

{text_batch}

用JSON数组回答每条，格式: [{{"index": 1, "direction": "...", "confidence": N, "reason": "..."}}, ...]"""

            resp = client.chat.completions.create(
                model=settings.openai_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=800,
            )
            import json
            try:
                results = json.loads(resp.choices[0].message.content)
                for r in results:
                    idx = r.get("index", 0) - 1 + i
                    if 0 <= idx < len(articles):
                        articles[idx]["sentiment"] = {
                            "direction": r.get("direction", "neutral"),
                            "confidence": r.get("confidence", 0),
                            "reason": r.get("reason", ""),
                        }
            except (json.JSONDecodeError, KeyError):
                # LLM returned bad format — fallback to keyword
                for j in range(i, min(i+10, len(articles))):
                    articles[j]["sentiment"] = _keyword_sentiment(
                        articles[j]["title"], articles[j].get("description", "")
                    )
    except Exception as e:
        print(f"  LLM sentiment unavailable: {e}")
        for a in articles:
            a["sentiment"] = _keyword_sentiment(a["title"], a.get("description", ""))

    return articles


def _parse_rss(text: str, source_name: str, settings: Settings) -> list[dict]:
    """RSS parser extracting title, description, link, date."""
    items = []
    entries = re.findall(r'<item>(.*?)</item>', text, re.DOTALL)
    for entry in entries[:30]:
        title_m = re.search(r'<title[^>]*>(.*?)</title>', entry, re.DOTALL)
        link_m = re.search(r'<link[^>]*>(.*?)</link>', entry, re.DOTALL)
        date_m = re.search(r'<pubDate[^>]*>(.*?)</pubDate>', entry, re.DOTALL)
        desc_m = re.search(r'<description[^>]*>(.*?)</description>', entry, re.DOTALL)
        title = re.sub(r'<[^>]+>', '', title_m.group(1).strip()) if title_m else ""
        title = title.replace("<![CDATA[", "").replace("]]>", "").strip()
        desc = re.sub(r'<[^>]+>', '', desc_m.group(1).strip()) if desc_m else ""
        desc = desc.replace("<![CDATA[", "").replace("]]>", "").strip()
        if title:
            items.append({
                "title": title,
                "link": link_m.group(1).strip() if link_m else "",
                "published": date_m.group(1).strip() if date_m else "",
                "source": source_name,
                "description": desc[:1000],
            })
    return items


def _parse_rss_simple(text: str, source_name: str) -> list[dict]:
    """Lightweight RSS parsing for macro feeds."""
    items = []
    entries = re.findall(r'<item>(.*?)</item>', text, re.DOTALL)
    for entry in entries[:20]:
        title_m = re.search(r'<title[^>]*>(.*?)</title>', entry, re.DOTALL)
        link_m = re.search(r'<link[^>]*>(.*?)</link>', entry, re.DOTALL)
        date_m = re.search(r'<pubDate[^>]*>(.*?)</pubDate>', entry, re.DOTALL)
        title = re.sub(r'<[^>]+>', '', title_m.group(1).strip()) if title_m else ""
        title = title.replace("<![CDATA[", "").replace("]]>", "").strip()
        if title:
            items.append({
                "title": title,
                "link": link_m.group(1).strip() if link_m else "",
                "published": date_m.group(1).strip() if date_m else "",
            })
    return items


def fetch_and_analyze_news(days: int = 7) -> dict:
    """
    Full 7-day news analysis with importance scoring and improved sentiment.

    Pipeline:
    1. RSS scrape from crypto + macro sources
    2. Importance scoring: filter out non-events
    3. LLM sentiment (or improved keyword fallback)
    4. Weighted aggregation (importance × confidence weighted)
    5. Key event extraction
    6. Word frequency with full noise word removal
    """
    settings = get_settings()
    now = datetime.now()
    cutoff_12h = now - timedelta(hours=12)

    all_articles = []
    macro_articles = []

    # Phase 1: Crypto RSS feeds
    for source_name, url, source_weight in RSS_FEEDS:
        try:
            resp = httpx.get(url, follow_redirects=True, timeout=10,
                             headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
                             proxy=settings.httpx_proxy)
            if resp.status_code == 200:
                items = _parse_rss(resp.text, source_name, settings)
                for item in items:
                    item["source_weight"] = source_weight
                    item["importance"] = _importance_score(
                        item["title"], item.get("description", ""), source_weight
                    )
                    all_articles.append(item)
        except Exception as e:
            print(f"  RSS failed: {source_name} — {e}")

    # Phase 2: Macro RSS feeds
    for source_name, url, source_weight in MACRO_RSS:
        try:
            resp = httpx.get(url, follow_redirects=True, timeout=10,
                             headers={"User-Agent": "Mozilla/5.0"},
                             proxy=settings.httpx_proxy)
            if resp.status_code == 200:
                items = _parse_rss_simple(resp.text, source_name)
                for item in items:
                    item["source_weight"] = source_weight
                    item["importance"] = _importance_score(
                        item["title"], "", source_weight
                    )
                    item["is_macro"] = True
                    macro_articles.append(item)
        except Exception as e:
            print(f"  Macro RSS failed: {source_name} — {e}")

    # Phase 3: Sentiment analysis (LLM or keyword)
    # Only analyze articles with importance >= 2.0 (meaningful events)
    important_articles = [a for a in all_articles if a.get("importance", 0) >= 1.0]
    _llm_sentiment(important_articles)

    # Phase 4: Weighted sentiment aggregation
    total_weight = 0
    weighted_bullish = 0
    weighted_bearish = 0

    for a in important_articles:
        sent = a.get("sentiment", {})
        direction = sent.get("direction", "neutral")
        importance = a.get("importance", 0)
        conf = sent.get("confidence", 0) / 100
        weight = importance * conf  # importance × confidence weight

        if direction == "bullish":
            weighted_bullish += weight
        elif direction == "bearish":
            weighted_bearish += weight
        total_weight += weight

    if total_weight > 0:
        bull_ratio = weighted_bullish / total_weight
        bear_ratio = weighted_bearish / total_weight
    else:
        bull_ratio = 0.5
        bear_ratio = 0.5

    # Sentiment classification with threshold
    if bull_ratio > 0.58:
        sentiment = "BULLISH"
    elif bear_ratio > 0.58:
        sentiment = "BEARISH"
    else:
        sentiment = "NEUTRAL"

    # Phase 5: Word frequency with comprehensive noise removal
    # Combine title + description of ALL articles for broad market scanning
    all_text_parts = []
    for a in all_articles:
        all_text_parts.append(a["title"].lower() + " " + a.get("description", "").lower())
    all_text = " ".join(all_text_parts)

    # Clean text and remove noise words
    words = re.findall(r'\b[a-z]{4,}\b', all_text)
    word_freq_counter = {}
    for w in words:
        if w not in NOISE_WORDS and w not in STOP_WORDS:
            word_freq_counter[w] = word_freq_counter.get(w, 0) + 1

    word_freq = sorted(word_freq_counter.items(), key=lambda x: -x[1])[:20]

    # Phase 6: Key events — only from important articles
    key_events = []
    for kw, kw_weight in EVENT_KEYWORDS:
        mentions = sum(1 for a in all_articles if kw.lower() in (a["title"] + " " + a.get("description", "")).lower())
        if mentions > 0:
            key_events.append({"event": kw, "mentions": mentions, "weight": kw_weight})
    key_events.sort(key=lambda x: -(x["mentions"] * x["weight"]))

    # Bull/Bear/Macro keyword counts (raw, for reference)
    bull_count = sum(1 for kw in BULLISH_KW for _ in [all_text.count(kw)])
    bear_count = sum(1 for kw in BEARISH_KW for _ in [all_text.count(kw)])
    macro_count_count = sum(1 for kw in MACRO_KW for _ in [all_text.count(kw)])

    # Recent 12h
    recent_12h = []
    for a in all_articles + macro_articles:
        pub = a.get("published", "")
        if pub:
            try:
                dt = parsedate_to_datetime(pub)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=now.tzinfo)
                if dt >= cutoff_12h:
                    recent_12h.append({
                        "title": a["title"],
                        "source": a.get("source", ""),
                        "time": dt.strftime("%Y-%m-%d %H:%M"),
                        "is_macro": a.get("is_macro", False),
                        "importance": a.get("importance", 0),
                    })
            except Exception:
                pass

    return {
        "article_count": len(all_articles) + len(macro_articles),
        "text_article_count": len(all_articles) + len(macro_articles),
        "coverage_days": days,
        "important_article_count": len(important_articles),
        "word_freq": [{"word": w, "count": c} for w, c in word_freq],
        "keyword_freq": {},  # removed simple keyword freq, replaced by importance-based analysis
        "bull_count": bull_count,
        "bear_count": bear_count,
        "macro_count": macro_count_count,
        "bull_score": round(weighted_bullish / (total_weight + 1), 2),
        "bear_score": round(weighted_bearish / (total_weight + 1), 2),
        "sentiment": sentiment,
        "sentiment_detail": {
            "bull_ratio": round(bull_ratio, 2),
            "bear_ratio": round(bear_ratio, 2),
            "total_weight": round(total_weight, 1),
        },
        "key_events": key_events,
        "recent_12h": sorted(recent_12h, key=lambda x: x.get("time", ""), reverse=True)[:15],
        "top_headlines": [a["title"] for a in sorted(important_articles,
                                                      key=lambda x: -x.get("importance", 0))[:10]],
        "article_titles": [
            {
                "title": a["title"],
                "source": a.get("source", ""),
                "pub": a.get("published", ""),
                "importance": round(a.get("importance", 0), 1),
            }
            for a in sorted(all_articles, key=lambda x: -x.get("importance", 0))[:25]
        ],
    }
