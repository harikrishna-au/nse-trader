from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass(frozen=True)
class NewsItem:
    title: str
    source: str
    published: datetime | None = None
    summary: str = ""


@dataclass(frozen=True)
class NewsTag:
    """What one headline says about one stock. sentiment in [-1, 1], confidence in [0, 1]."""

    symbol: str
    sentiment: float
    confidence: float
    catalyst: str = ""
    headline: str = ""


@dataclass
class Candidate:
    symbol: str
    atr_pct: float  # 14-day average true range as a fraction of last close
    news_score: float = 0.0  # 0..1 strength of news (confidence-weighted |sentiment|)
    sentiment: float = 0.0  # signed average, -1..1
    gap_pct: float | None = None  # pre-open indicative vs previous close
    preopen_price: float | None = None
    score: float = 0.0
    bias: str = "neutral"  # "long" | "short" | "neutral": a hint, never an order
    chain_bias: str | None = None  # option-chain lean; UNVALIDATED context, see optionchain/analytics.py
    reasons: list[str] = field(default_factory=list)


@dataclass
class Watchlist:
    created_at: datetime
    stage: str  # "stage1" | "stage2"
    candidates: list[Candidate]
    news_count: int = 0

    @property
    def symbols(self) -> list[str]:
        return [c.symbol for c in self.candidates]
