"""Turn headlines into per-stock sentiment tags.

The LLM never decides trades. It only produces tags that feed a ranking score,
and its output is validated and clamped before use.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Protocol

from .models import NewsItem, NewsTag

log = logging.getLogger("nse_trader.premarket")

POSITIVE = (r"surge", r"jump", r"rally", r"(wins|bags|secures|lands)\b.{0,20}\border",
            r"order win", r"record profit", r"profit (rises|jumps|soars|up)", r"\bbeats\b",
            r"upgrade", r"buyback", r"\bbonus\b", r"dividend", r"approval", r"outperform")
NEGATIVE = (r"plunge", r"\bfalls?\b", r"slump", r"downgrade", r"\bprobe\b", r"fraud", r"penalty",
            r"loss widens", r"net loss", r"\bmisses\b", r"\braid", r"default", r"resigns",
            r"recall", r"\bban(s|ned)?\b", r"sebi order", r"profit (falls|drops|slumps|down)")


class Tagger(Protocol):
    def tag(self, items: list[NewsItem], universe: dict[str, str]) -> list[NewsTag]: ...


def _mentions(title: str, symbol: str, name: str) -> bool:
    t = title.lower()
    if name and re.search(rf"\b{re.escape(name.lower())}\b", t):
        return True
    return bool(re.search(rf"\b{re.escape(symbol.lower())}\b", t))


class KeywordTagger:
    """Deterministic offline fallback. Crude on purpose: low confidence, so it
    can never dominate a ranking."""

    def tag(self, items: list[NewsItem], universe: dict[str, str]) -> list[NewsTag]:
        out: list[NewsTag] = []
        for it in items:
            text = f"{it.title} {it.summary}".lower()
            pos = sum(bool(re.search(k, text)) for k in POSITIVE)
            neg = sum(bool(re.search(k, text)) for k in NEGATIVE)
            for sym, name in universe.items():
                if _mentions(it.title, sym, name):
                    sent = 0.0 if pos + neg == 0 else (pos - neg) / (pos + neg)
                    out.append(NewsTag(sym, sent, 0.4 if pos + neg else 0.2,
                                       "keyword", it.title))
        return out


PROMPT = """You are tagging Indian stock market headlines for a pre-market screen.
For each headline that materially concerns one or more of these NSE symbols, output
one object per (headline, symbol). Ignore headlines about other companies or about
general topics with no clear single-stock impact.

Symbols: {symbols}

Headlines (numbered):
{headlines}

Reply with ONLY a JSON array. Each element:
{{"headline": <number>, "symbol": "<SYMBOL>", "sentiment": <-1.0 to 1.0, the likely
price impact today>, "confidence": <0.0 to 1.0>, "catalyst": "<2-4 words>"}}
Be conservative: use low confidence when the impact is unclear. Output [] if none."""


class ClaudeTagger:
    """Uses the Anthropic API. Needs `pip install anthropic` and ANTHROPIC_API_KEY."""

    def __init__(self, client=None, model: str = "claude-haiku-5-5", max_items: int = 80,
                 persona: str | None = None):
        if client is None:
            import anthropic  # lazy: only required when this tagger is used
            client = anthropic.Anthropic()
        self.client, self.model, self.max_items = client, model, max_items
        self.persona = persona  # sent as the system prompt; see config/persona.md

    def tag(self, items: list[NewsItem], universe: dict[str, str]) -> list[NewsTag]:
        items = items[: self.max_items]
        if not items:
            return []
        prompt = PROMPT.format(
            symbols=", ".join(f"{s} ({n})" for s, n in universe.items()),
            headlines="\n".join(f"{i}. {it.title}" for i, it in enumerate(items)))
        kwargs = {"system": self.persona} if self.persona else {}
        resp = self.client.messages.create(
            model=self.model, max_tokens=4000,
            messages=[{"role": "user", "content": prompt}], **kwargs)
        return self._parse(resp.content[0].text, items, universe)

    @staticmethod
    def _parse(text: str, items: list[NewsItem], universe: dict[str, str]) -> list[NewsTag]:
        m = re.search(r"\[.*\]", text, re.S)
        if not m:
            log.warning("tagger returned no JSON array")
            return []
        try:
            rows = json.loads(m.group(0))
        except json.JSONDecodeError:
            log.warning("tagger returned invalid JSON")
            return []
        out: list[NewsTag] = []
        for r in rows if isinstance(rows, list) else []:
            try:
                sym = str(r["symbol"]).upper()
                idx = int(r["headline"])
                if sym not in universe or not 0 <= idx < len(items):
                    continue  # hallucinated symbol or headline number
                sent = max(-1.0, min(1.0, float(r["sentiment"])))
                conf = max(0.0, min(1.0, float(r["confidence"])))
                out.append(NewsTag(sym, sent, conf, str(r.get("catalyst", ""))[:40],
                                   items[idx].title))
            except (KeyError, TypeError, ValueError):
                continue
        return out
