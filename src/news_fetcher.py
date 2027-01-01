"""Daily news fetcher with local per-date JSON caching.

Live mode pulls dated news from The Guardian Open Platform API (free test key or
GUARDIAN_API_KEY) and/or Google News RSS scoped to the exact `news_date`, keeping
every article's `published_date` strictly equal to `news_date`.

Dry-run mode supplies deterministic offline news corpora for 8 dates so the full
pipeline can be tested without network access or API keys.
"""
from __future__ import annotations

import json
import os
import re
from html import unescape
from pathlib import Path
from typing import Dict, List
from urllib.parse import quote_plus

from .config import NEWS_CACHE_DIR, VALID_TOPICS

# Topic -> Guardian section mapping (clean, reliable full-text summaries)
GUARDIAN_SECTIONS = {
    "sports": "sport|football",
    "entertainment": "film|music|culture",
    "current_affairs": "world|business|technology|politics",
    "other": "science|environment|lifeandstyle",
}


def fetch_news_for_date(news_date: str, dry_run: bool = False, use_cache: bool = True) -> List[dict]:
    """Return a list of news articles for exactly `news_date` (YYYY-MM-DD).

    Each article dict has:
      title, url, published_date, topic, summary (full text snippet)
    """
    cache_path = NEWS_CACHE_DIR / f"{news_date}.json"
    if use_cache and cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    if dry_run:
        articles = _build_offline_sample_news(news_date)
    else:
        articles = _fetch_guardian_news(news_date)
        if len(articles) < 12:
            articles.extend(_fetch_google_news_rss(news_date))
        articles = _dedupe_articles(articles, news_date)

    NEWS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if articles:
        cache_path.write_text(json.dumps(articles, indent=2, ensure_ascii=False), encoding="utf-8")
    return articles


def _strip_html(text: str) -> str:
    return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", text or ""))).strip()


def _fetch_guardian_news(news_date: str) -> List[dict]:
    import requests

    api_key = os.environ.get("GUARDIAN_API_KEY", "test")
    endpoint = "https://content.guardianapis.com/search"
    results: List[dict] = []

    for topic, sections in GUARDIAN_SECTIONS.items():
        params = {
            "from-date": news_date,
            "to-date": news_date,
            "section": sections,
            "page-size": 8,
            "show-fields": "headline,trailText,bodyText",
            "api-key": api_key,
        }
        try:
            resp = requests.get(endpoint, params=params, timeout=15)
            resp.raise_for_status()
            payload = resp.json()
            for item in payload.get("response", {}).get("results", []):
                fields = item.get("fields", {})
                title = _strip_html(fields.get("headline") or item.get("webTitle", ""))
                body = _strip_html(fields.get("bodyText") or fields.get("trailText", ""))
                url = item.get("webUrl", "")
                if title and url.startswith("http"):
                    results.append({
                        "title": title,
                        "url": url,
                        "published_date": news_date,
                        "topic": topic,
                        "summary": body[:1200] if body else title,
                    })
        except Exception:
            continue
    return results


def _fetch_google_news_rss(news_date: str) -> List[dict]:
    import feedparser

    queries = {
        "sports": f"cricket OR football after:{news_date} before:{_next_day(news_date)}",
        "entertainment": f"film OR album OR actor after:{news_date} before:{_next_day(news_date)}",
        "current_affairs": f"economy OR policy OR tech OR AI after:{news_date} before:{_next_day(news_date)}",
        "other": f"science OR weather OR climate after:{news_date} before:{_next_day(news_date)}",
    }
    results: List[dict] = []
    for topic, q in queries.items():
        url = f"https://news.google.com/rss/search?q={quote_plus(q)}&hl=en-IN&gl=IN&ceid=IN:en"
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:6]:
                title = _strip_html(getattr(entry, "title", ""))
                link = getattr(entry, "link", "")
                summary = _strip_html(getattr(entry, "summary", ""))
                if title and link.startswith("http"):
                    results.append({
                        "title": title,
                        "url": link,
                        "published_date": news_date,
                        "topic": topic,
                        "summary": summary[:800] if summary else title,
                    })
        except Exception:
            continue
    return results


def _next_day(iso_date: str) -> str:
    from datetime import date, timedelta
    return (date.fromisoformat(iso_date) + timedelta(days=1)).isoformat()


def _dedupe_articles(articles: List[dict], news_date: str) -> List[dict]:
    seen = set()
    clean = []
    for a in articles:
        title = a.get("title", "").strip()
        key = title.lower()
        if not title or key in seen or a.get("topic") not in VALID_TOPICS:
            continue
        if not a.get("url", "").startswith("http"):
            continue
        seen.add(key)
        clean.append({
            "title": title,
            "url": a["url"],
            "published_date": news_date,
            "topic": a["topic"],
            "summary": a.get("summary", title),
        })
    return clean


def _build_offline_sample_news(news_date: str) -> List[dict]:
    """Deterministic offline news fixtures for pipeline smoke testing."""
    bank = [
        ("sports", "WICKET", "Last-ball wicket seals dramatic one-run win",
         "Bowler takes final wicket on the last delivery to seal a thrilling one-run victory in the stadium.",
         "It fell on the last ball to seal a one-run win"),
        ("sports", "MEDAL", "Teenage sprinter wins first medal at championship",
         "A 19-year-old runner clocked a personal best in the 200m final to earn her first senior medal.",
         "A teenage sprinter won her first one in the 200m final"),
        ("sports", "PENALTY", "Late penalty lifts visitors to league draw",
         "After a handball in stoppage time, the captain converted a cool penalty to snatch a point.",
         "Stoppage-time spot kick that saved a league draw"),
        ("sports", "DERBY", "City derby postponed due to heavy rain",
         "Officials called off the eagerly awaited city derby after standing water flooded the pitch.",
         "Rival clash postponed after heavy rain flooded the pitch"),
        ("entertainment", "TRAILER", "Space drama trailer breaks one-day viewing record",
         "The two-minute preview for the upcoming sci-fi sequel drew 90 million views in 24 hours.",
         "Two-minute preview that broke a one-day viewing record"),
        ("entertainment", "ALBUM", "Band drops surprise 11-song album at midnight",
         "The indie trio released an unannounced studio album featuring eleven acoustic tracks at midnight.",
         "Surprise midnight release with 11 new tracks"),
        ("entertainment", "ACTOR", "Veteran actor announces directing debut",
         "Following two decades on screen, the lead actor will step behind the camera next spring.",
         "Performer stepping behind the camera for a debut"),
        ("entertainment", "SINGER", "Pop singer adds five extra arena tour dates",
         "Demand surged within minutes of presale, prompting the singer to add five more stadium stops.",
         "Performer who added five extra tour dates after sell-out"),
        ("current_affairs", "BUDGET", "City budget boosts funding for public schools",
         "Lawmakers approved an annual budget expanding grants for primary schools and teacher training.",
         "Annual spending plan that raised funding for schools"),
        ("current_affairs", "MERGER", "Rival airlines agree billion-dollar merger deal",
         "Two competing domestic carriers signed a merger agreement pending regulatory clearance.",
         "Deal turning two competing airlines into one"),
        ("current_affairs", "TARIFF", "New tariff proposed on imported solar panels",
         "Trade ministers unveiled a draft tariff aimed at protecting local renewable manufacturers.",
         "Import duty proposed for foreign solar panels"),
        ("current_affairs", "CHIP", "Startup unveils low-power AI chip for phones",
         "Engineers demonstrated a new mobile chip designed to run small language models offline.",
         "Tiny processor built to run AI models on phones"),
        ("other", "COMET", "Bright comet visible before dawn this week",
         "Astronomers say stargazers can spot the icy comet low on the eastern horizon before sunrise.",
         "Icy sky visitor visible before dawn this week"),
        ("other", "GLACIER", "Satellite tracks rapid retreat of Arctic glacier",
         "New radar measurements show the northern glacier thinned faster than expected over summer.",
         "Massive river of ice shrinking faster in satellite scans"),
        ("other", "BRIDGE", "New river bridge opens to morning commuters",
         "Traffic flowed smoothly as the steel suspension bridge replaced a century-old ferry crossing.",
         "New steel crossing that replaced an old ferry"),
        ("other", "FOSSIL", "Researchers unearth rare fossil in desert valley",
         "Paleontologists discovered a well-preserved marine fossil inside ancient sandstone layers.",
         "Ancient preserved find unearthed in a desert valley"),
    ]
    articles = []
    for topic, word, title, summary, clue in bank:
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
        articles.append({
            "title": title,
            "url": f"https://example.com/news/{news_date}/{slug}",
            "published_date": news_date,
            "topic": topic,
            "summary": summary,
            "_mock_answer": word,
            "_mock_clue": clue,
        })
    return articles
