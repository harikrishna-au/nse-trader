"""Default news feeds. Checked reachable and fresh on 2026-10-26; feeds rot, so the
agent tolerates any of them failing. Moneycontrol's RSS was stale (2016/2024 items)
and is deliberately excluded."""
from __future__ import annotations

from .sources import RssSource

DEFAULT_FEEDS = {
    "ET Markets": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
    "ET Stocks": "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms",
    "Mint Markets": "https://www.livemint.com/rss/markets",
    "Business Standard Markets": "https://www.business-standard.com/rss/markets-106.rss",
    "BusinessLine Markets": "https://www.thehindubusinessline.com/markets/feeder/default.rss",
}


def default_sources() -> list[RssSource]:
    return [RssSource(name, url) for name, url in DEFAULT_FEEDS.items()]
