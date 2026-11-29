"""FOMC statements scraping and tone analysis -- direct scrape from Fed website."""

import re
from datetime import datetime, timedelta

import httpx

from src.utils.config import get_settings

FOMC_CALENDAR_URL = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
FED_BASE = "https://www.federalreserve.gov"


def _proxy():
    """Return httpx proxy argument (None = direct connection)."""
    return get_settings().httpx_proxy

# Hawkish / Dovish keyword tracking
HAWKISH_KEYWORDS = [
    "inflation remains elevated", "further tightening", "additional increases",
    "restrictive stance", "persistent inflation", "above target", "price pressures",
    "vigilant", "not yet confident", "balance sheet reduction", "quantitative tightening",
    "higher for longer", "overheating", "aggressive action", "tightening",
]

DOVISH_KEYWORDS = [
    "rate cut", "easing", "patient", "data dependent", "moderate",
    "inflation moving toward target", "balanced risks", "cautious approach",
    "monitoring developments", "softening labor market", "downside risks",
    "growth slowing", "recession risk", "balance sheet expansion",
    "quantitative easing", "accommodative", "symmetric target",
    "well positioned", "appropriate adjustment",
]

KEY_TRACKING_WORDS = [
    "inflation", "employment", "recession", "cutting", "raising", "monitoring",
    "patience", "data dependent", "uncertainty", "risks", "target", "growth",
    "labor market", "housing", "financial conditions", "credit", "banking",
    "stagflation", "soft landing", "hard landing", "dual mandate",
]


def _fetch_statement_text(url: str) -> str:
    """Fetch and extract the FOMC statement body text from a single release page."""
    try:
        resp = httpx.get(url, follow_redirects=True, timeout=15,
                         headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
                         proxy=_proxy())
        if resp.status_code != 200:
            return ""
        # The Fed puts the release text in <div class="col-xs-12 col-sm-8 col-md-8">
        match = re.search(
            r'<div class="col-xs-12 col-sm-8 col-md-8"[^>]*>(.*?)</div>',
            resp.text, re.DOTALL
        )
        if match:
            text = re.sub(r'<[^>]+>', ' ', match.group(1))
            text = re.sub(r'\s+', ' ', text).strip()
            return text
        return ""
    except Exception:
        return ""


def _get_fomc_meeting_urls(cutoff_months: int = 6) -> list[tuple[str, str]]:
    """Get FOMC meeting statement URLs from the calendar page."""
    try:
        resp = httpx.get(FOMC_CALENDAR_URL, follow_redirects=True, timeout=15,
                         headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
                         proxy=_proxy())
        if resp.status_code != 200:
            return []
        links = re.findall(r'href="([^"]*monetary[^"]*a\.htm)"', resp.text)
        cutoff = datetime.now() - timedelta(days=cutoff_months * 30)
        seen = {}
        result = []
        for dl in links:
            date_match = re.search(r'monetary(\d{8})', dl)
            if date_match:
                d = date_match.group(1)
                if d not in seen:
                    dt = datetime(int(d[:4]), int(d[4:6]), int(d[6:8]))
                    if dt >= cutoff:
                        seen[d] = True
                        date_str = d[:4] + "-" + d[4:6] + "-" + d[6:8]
                        result.append((date_str, FED_BASE + dl))
        return result
    except Exception:
        return []


def _analyze_statement_tone(text: str) -> dict:
    """Analyze FOMC statement tone via keyword matching."""
    tl = text.lower()
    hawkish_count = sum(1 for kw in HAWKISH_KEYWORDS if kw.lower() in tl)
    dovish_count = sum(1 for kw in DOVISH_KEYWORDS if kw.lower() in tl)

    word_freq = {}
    for kw in KEY_TRACKING_WORDS:
        count = tl.count(kw.lower())
        if count > 0:
            word_freq[kw] = count

    net_tone = dovish_count - hawkish_count
    if net_tone > 2:
        tone = "DOVISH"
    elif net_tone > 0:
        tone = "SLIGHTLY_D"
    elif net_tone < -2:
        tone = "HAWKISH"
    elif net_tone < 0:
        tone = "SLIGHTLY_H"
    else:
        tone = "NEUTRAL"

    # Extract key policy facts
    rate_match = re.search(r'(\d+[\-\u2011]\d+/\d+ to \d+[\-\u2011]\d+/\d+ percent)', text)
    rate_str = rate_match.group(1) if rate_match else "N/A"

    has_lower = "lower" in tl and ("target range" in tl or "percentage point" in tl)
    has_maintain = "maintain" in tl and "target range" in tl
    has_raise = "raise" in tl and "target range" in tl

    if has_lower and has_maintain:
        action = "维持利率"  # maintain mentioned but lower also appeared
    elif has_lower:
        action = "降息"
    elif has_raise:
        action = "加息"
    elif has_maintain:
        action = "维持利率"
    else:
        action = "未知"

    dissent_match = re.search(r'Voting against.*?(?=For media|\Z)', text, re.DOTALL)
    dissent_text = ""
    if dissent_match:
        dissent_text = re.sub(r'<[^>]+>', ' ', dissent_match.group(0))[:200]

    return {
        "hawkish_count": hawkish_count,
        "dovish_count": dovish_count,
        "net_tone": tone,
        "word_frequency": word_freq,
        "rate_level": rate_str,
        "action": action,
        "has_dissent": bool(dissent_text.strip()),
        "dissent_detail": dissent_text.strip()[:150],
    }


def fetch_fomc_statements(cutoff_months: int = 6) -> list[dict]:
    """Fetch recent FOMC statements with full text and tone analysis."""
    urls = _get_fomc_meeting_urls(cutoff_months)
    if not urls:
        return []

    results = []
    for date_str, url in urls[:8]:
        text = _fetch_statement_text(url)
        if not text:
            continue
        tone = _analyze_statement_tone(text)
        results.append({
            "date": date_str,
            "url": url,
            "title": "FOMC statement " + date_str,
            "text": text,
            "text_preview": text[:500],
            "tone": tone,
        })

    return sorted(results, key=lambda x: x["date"], reverse=True)[:4]


def _compare_tone(statements: list[dict]) -> dict:
    """Compare tone across multiple FOMC statements to detect shifts."""
    if len(statements) < 2:
        return {"shift": "insufficient_data", "details": "仅有一条声明，无法比较"}

    latest = statements[0]
    oldest = statements[-1]
    latest_tone = latest.get("tone", {}).get("net_tone", "NEUTRAL")
    oldest_tone = oldest.get("tone", {}).get("net_tone", "NEUTRAL")

    tone_order = ["HAWKISH", "SLIGHTLY_H", "NEUTRAL", "SLIGHTLY_D", "DOVISH"]
    shift_direction = ""
    if latest_tone in tone_order and oldest_tone in tone_order:
        diff = tone_order.index(latest_tone) - tone_order.index(oldest_tone)
        if diff > 0:
            shift_direction = "偏鸽转变(+" + str(diff) + ")"
        elif diff < 0:
            shift_direction = "偏鹰转变(" + str(diff) + ")"
        else:
            shift_direction = "无明显转变"

    word_changes = {}
    latest_words = latest.get("tone", {}).get("word_frequency", {})
    oldest_words = oldest.get("tone", {}).get("word_frequency", {})
    for kw in KEY_TRACKING_WORDS:
        new_count = latest_words.get(kw, 0)
        old_count = oldest_words.get(kw, 0)
        if new_count != old_count:
            word_changes[kw] = {"old": old_count, "new": new_count}

    return {
        "shift": shift_direction,
        "latest_tone": latest_tone,
        "oldest_tone": oldest_tone,
        "word_changes": word_changes,
        "latest_hawkish": latest.get("tone", {}).get("hawkish_count", 0),
        "latest_dovish": latest.get("tone", {}).get("dovish_count", 0),
    }


def _fetch_dot_plot_data() -> dict:
    """Fetch dot plot (SEP median projection) and balance sheet data from FRED."""
    try:
        from fredapi import Fred
        from src.utils.config import get_settings
        fred = Fred(api_key=get_settings().fred_api_key)

        data = {}

        # 1. Balance sheet: WALCL (Assets: Total Assets: Total Assets (Less Eliminations from Consolidation)
        bs = fred.get_series("WALCL")
        if len(bs) > 1:
            latest = bs.iloc[-1]
            prev = bs.iloc[-2]
            pct_change = ((latest - prev) / prev) * 100
            trend = "缩表(QT)" if pct_change < -0.5 else "扩表(QT)" if pct_change > 0.5 else "平衡"
            # 4-week trend
            if len(bs) >= 5:
                bs_4w = bs.iloc[-5]
                pct_4w = ((latest - bs_4w) / bs_4w) * 100
                trend = "缩表(QT持续)" if pct_4w < -0.5 else ("扩表(QE)" if pct_4w > 0.5 else trend)
            data["balance_sheet"] = {
                "latest": round(latest / 1e9, 1),  # in billions
                "change_pct": round(pct_change, 3),
                "trend": trend,
                "available": True,
            }
        else:
            data["balance_sheet"] = {"available": False}

        # 2. DFF (federal funds rate) for context
        dff = fred.get_series("DFF")
        dff_latest = dff.iloc[-1] if len(dff) > 0 else None
        dff_prev = dff.iloc[-30] if len(dff) > 30 else None
        if dff_latest and dff_prev:
            dff_change = dff_latest - dff_prev
            data["fed_funds_rate"] = {
                "latest": round(dff_latest, 4),
                "change_30d": round(dff_change, 4),
            }

        return data
    except Exception as e:
        return {"balance_sheet": {"available": False, "error": str(e)}}


def _fetch_sep_projections() -> list[dict]:
    """
    Fetch SEP (Summary of Economic Projections) median fed funds rate
    from FRED (series DFEDTARU).
    Returns list of {date, median_rate, previous_rate, change_bps} for
    latest two SEP releases.
    """
    try:
        from fredapi import Fred
        from src.utils.config import get_settings
        fred = Fred(api_key=get_settings().fred_api_key)

        # DFEDTARU: Upper Target Fed Funds Rate (SEP median)
        # Alternative: FEDFUNDS for actual effective rate
        # We use DFEDTARU (target upper bound from SEP releases)
        sep = fred.get_series("DFEDTARU")
        if len(sep) < 2:
            # Fallback to effective rate
            sep = fred.get_series("DFF")
        if len(sep) < 2:
            return []

        sep = sep.dropna()
        if len(sep) < 2:
            return []

        # SEP data is released quarterly (Mar/Jun/Sep/Dec meetings)
        # Get each release's last value
        sep_dates = []
        for date, value in zip(sep.index, sep.values):
            sep_dates.append((date.strftime("%Y-%m-%d"), round(float(value), 4)))

        # Deduplicate: if same value on consecutive dates, keep last
        deduped = []
        for d, v in sep_dates:
            if not deduped or deduped[-1][1] != v:
                deduped.append((d, v))

        latest_two = deduped[-2:]
        if len(latest_two) < 2:
            return []

        prev_d, prev_v = latest_two[0]
        curr_d, curr_v = latest_two[1]
        change_bps = round((float(curr_v) - float(prev_v)) * 100, 1)

        results = [
            {
                "date": curr_d,
                "median_rate": curr_v,
                "previous_rate": prev_v,
                "change_bps": change_bps,
                "available": True,
            }
        ]
        return results
    except Exception as e:
        return [{"available": False, "error": str(e)}]


def _compare_sep_projections(sep_data: list[dict]) -> str:
    """Compare latest two SEP releases to identify rate changes."""
    if not sep_data or not sep_data[0].get("available", False):
        proj = sep_data[0] if sep_data else {}
        return f"点阵图(SEP)数据获取失败: {proj.get('error', '未知')}"

    if len(sep_data) < 2:
        sep = sep_data[0]
        parts = [f"最新SEP(点阵图)利率预测(中位数): {sep.get('median_rate', 'N/A')}%"]
        if sep.get("previous_rate"):
            parts.append(f"前次SEP: {sep['previous_rate']}%")
        parts.append(f"最近一次变化: {sep.get('change_bps', 0):+.1f}bp")
        return "。".join(parts)

    sep = sep_data[0]
    curr = sep["median_rate"]
    prev = sep["previous_rate"]
    date = sep["date"]
    chg = sep["change_bps"]
    direction = "降息" if chg < 0 else ("加息" if chg > 0 else "维持不变")

    return (
        f"最新SEP(点阵图)利率预测(中位数): {curr}%, 日期: {date}, "
        f"较前次SEP({prev}%)变化{chg:+.1f}bp → {direction}"
    )


def fetch_fed_policy_data() -> dict:
    """
    Main entry: fetch FOMC statements from Fed website and analyze tone.
    Also fetches dot plot (SEP), balance sheet from FRED, and fed funds rate.
    Returns structured dict for Fed Watch Agent.
    """
    statements = fetch_fomc_statements()
    tone_comparison = _compare_tone(statements)

    if not statements:
        return {
            "available": False,
            "error": "未能获取FOMC声明，页面抓取可能失败",
        }

    summaries = []
    for s in statements:
        tone = s.get("tone", {})
        summaries.append({
            "date": s["date"],
            "tone": tone.get("net_tone", "NEUTRAL"),
            "hawkish_count": tone.get("hawkish_count", 0),
            "dovish_count": tone.get("dovish_count", 0),
            "rate_level": tone.get("rate_level", "N/A"),
            "action": tone.get("action", "Unknown"),
            "has_dissent": tone.get("has_dissent", False),
            "key_words": tone.get("word_frequency", {}),
            "text_preview": s.get("text_preview", "")[:300],
        })

    # Build human-readable shift summary
    shift_summary = ""
    if tone_comparison.get("shift") != "insufficient_data":
        shift_summary = tone_comparison.get("shift", "")

    # --- Dot plot (SEP) projections ---
    sep_projections = _fetch_sep_projections()
    dot_plot_summary = _compare_sep_projections(sep_projections)

    # --- Balance sheet & fed funds rate from FRED ---
    fred_data = _fetch_dot_plot_data()

    balance_sheet_summary = ""
    bs = fred_data.get("balance_sheet", {})
    if bs.get("available"):
        balance_sheet_summary = (
            f"美联储总资产{bs['latest']}万亿美元, 周变化{bs['change_pct']:+.1f}%, 趋势: {bs['trend']}"
        )

    ffr = fred_data.get("fed_funds_rate", {})
    if ffr.get("latest"):
        rate_info = f"联邦基金实际利率{ffr['latest']:.4f}%"
        if ffr.get("change_30d"):
            rate_info += f", 30天变化{ffr['change_30d']:+.2f}bp"
    else:
        rate_info = "联邦基金实际利率数据不可用"

    return {
        "available": True,
        "statement_count": len(statements),
        "statements": summaries,
        "tone_comparison": tone_comparison,
        "latest_tone": statements[0].get("tone", {}).get("net_tone", "NEUTRAL"),
        "latest_hawkish_count": statements[0].get("tone", {}).get("hawkish_count", 0),
        "latest_dovish_count": statements[0].get("tone", {}).get("dovish_count", 0),
        "tone_shift": shift_summary,
        "latest_rate": statements[0].get("tone", {}).get("rate_level", "N/A"),
        "latest_action": statements[0].get("tone", {}).get("action", "Unknown"),
        # Balance sheet
        "balance_sheet_trend": bs.get("trend", "N/A"),
        "balance_sheet_summary": balance_sheet_summary,
        "fed_funds_summary": rate_info,
        # Dot plot
        "dot_plot_summary": dot_plot_summary,
    }
