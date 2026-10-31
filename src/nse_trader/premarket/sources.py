"""News ingestion. Each source is isolated: one dead feed must not stop the morning run."""
from __future__ import annotations

import logging
import urllib.request
from xml.etree.ElementTree import Element  # typing only; parsing uses defusedxml
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Callable, Protocol

from defusedxml import ElementTree as ET  # feeds are untrusted XML

from .models import NewsItem

log = logging.getLogger("nse_trader.premarket")


class NewsSource(Protocol):
    name: str

    def items(self) -> list[NewsItem]: ...


def default_fetch(url: str, timeout: float = 10.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 nse-trader"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _parse_date(raw: str | None) -> datetime | None:
    """Return naive IST. RSS dates are RFC 822; Atom dates are ISO 8601."""
    if not raw:
        return None
    try:
        dt = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None) + (
            datetime(2000, 1, 1, 5, 30) - datetime(2000, 1, 1))  # UTC -> IST
    return dt


def _text(el: Element | None) -> str:
    return (el.text or "").strip() if el is not None else ""


def parse_feed(xml_text: str, source: str) -> list[NewsItem]:
    """Parse RSS 2.0 (<item>) or Atom (<entry>)."""
    root = ET.fromstring(xml_text)
    out: list[NewsItem] = []
    for item in root.iter("item"):
        out.append(NewsItem(_text(item.find("title")), source,
                            _parse_date(_text(item.find("pubDate"))),
                            _text(item.find("description"))))
    atom = "{http://www.w3.org/2005/Atom}"
    for entry in root.iter(f"{atom}entry"):
        out.append(NewsItem(_text(entry.find(f"{atom}title")), source,
                            _parse_date(_text(entry.find(f"{atom}updated"))),
                            _text(entry.find(f"{atom}summary"))))
    return [i for i in out if i.title]


class RssSource:
    def __init__(self, name: str, url: str, fetch: Callable[[str], str] = default_fetch):
        self.name, self.url, self._fetch = name, url, fetch

    def items(self) -> list[NewsItem]:
        try:
            return parse_feed(self._fetch(self.url), self.name)
        except Exception as e:  # network, bad XML, anything: isolate the failure
            log.warning("news source %s failed: %s", self.name, e)
            return []


def collect(sources: list[NewsSource], since: datetime | None = None) -> list[NewsItem]:
    """All items from all sources, de-duplicated by title, newest first.
    Items without a date are kept (many feeds omit it)."""
    seen: set[str] = set()
    out: list[NewsItem] = []
    for src in sources:
        for it in src.items():
            key = it.title.strip().lower()
            if key in seen or (since and it.published and it.published < since):
                continue
            seen.add(key)
            out.append(it)
    return sorted(out, key=lambda i: i.published or datetime.min, reverse=True)
