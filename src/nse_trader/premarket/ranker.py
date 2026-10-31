"""Pure ranking functions. No I/O, no LLM: same inputs always give the same watchlist."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from ..models import Candle
from .models import Candidate, NewsTag


@dataclass(frozen=True)
class Weights:
    # stage 1 (before pre-open): volatility + news
    s1_atr: float = 0.6
    s1_news: float = 0.4
    # stage 2 (with pre-open gap)
    s2_atr: float = 0.35
    s2_news: float = 0.25
    s2_gap: float = 0.40
    gap_saturation: float = 0.03  # a 3% gap earns the full gap score
    bias_gap_min: float = 0.005  # gaps under 0.5% give no directional hint
    min_price: float = 100.0  # skip low-priced stocks


def atr_pct(daily: list[Candle], period: int = 14) -> float | None:
    """Average true range over `period` days as a fraction of the last close."""
    if len(daily) < period + 1:
        return None
    trs = []
    for prev, cur in zip(daily[-period - 1:-1], daily[-period:]):
        trs.append(max(cur.high - cur.low, abs(cur.high - prev.close), abs(cur.low - prev.close)))
    return (sum(trs) / period) / daily[-1].close


def percentile_ranks(values: dict[str, float]) -> dict[str, float]:
    """Map each value to its 0..1 rank among all values."""
    if len(values) < 2:
        return {k: 1.0 for k in values}
    order = sorted(values, key=values.get)
    return {k: i / (len(order) - 1) for i, k in enumerate(order)}


def news_by_symbol(tags: list[NewsTag]) -> dict[str, tuple[float, float]]:
    """symbol -> (news_score 0..1, signed sentiment -1..1)."""
    conf: dict[str, float] = defaultdict(float)
    signed: dict[str, float] = defaultdict(float)
    for t in tags:
        conf[t.symbol] += t.confidence
        signed[t.symbol] += t.confidence * t.sentiment
    out = {}
    for sym, c in conf.items():
        sentiment = signed[sym] / c if c else 0.0
        # Strength saturates: two confident headlines are not twice as informative.
        out[sym] = (min(1.0, abs(signed[sym])), sentiment)
    return out


def _bias(sentiment: float, gap: float | None, w: Weights) -> str:
    gap_dir = 0 if gap is None or abs(gap) < w.bias_gap_min else (1 if gap > 0 else -1)
    news_dir = 0 if abs(sentiment) < 0.2 else (1 if sentiment > 0 else -1)
    if gap_dir and news_dir and gap_dir != news_dir:
        return "neutral"  # news and price disagree
    d = gap_dir or news_dir
    return {1: "long", -1: "short", 0: "neutral"}[d]


def rank_stage1(atrs: dict[str, float], tags: list[NewsTag], top_n: int,
                w: Weights = Weights()) -> list[Candidate]:
    atr_rank = percentile_ranks(atrs)
    news = news_by_symbol(tags)
    cands = []
    for sym, a in atrs.items():
        ns, sent = news.get(sym, (0.0, 0.0))
        c = Candidate(sym, a, ns, sent, bias=_bias(sent, None, w))
        c.score = w.s1_atr * atr_rank[sym] + w.s1_news * ns
        c.reasons = [f"ATR {a:.1%} (rank {atr_rank[sym]:.2f})"]
        if ns:
            c.reasons.append(f"news {ns:.2f}, sentiment {sent:+.2f}")
        cands.append(c)
    return sorted(cands, key=lambda c: (-c.score, c.symbol))[:top_n]


def rank_stage2(stage1: list[Candidate], quotes: dict[str, tuple[float, float]], top_n: int,
                w: Weights = Weights()) -> list[Candidate]:
    """`quotes`: symbol -> (pre-open indicative price, previous close).
    Stocks with no usable pre-open quote are dropped, not guessed."""
    atr_rank = percentile_ranks({c.symbol: c.atr_pct for c in stage1})
    out = []
    for c in stage1:
        q = quotes.get(c.symbol)
        if not q or q[1] <= 0 or q[0] < w.min_price:
            continue
        price, prev = q
        gap = price / prev - 1
        n = Candidate(c.symbol, c.atr_pct, c.news_score, c.sentiment, gap, price)
        gap_score = min(1.0, abs(gap) / w.gap_saturation)
        n.score = (w.s2_atr * atr_rank[c.symbol] + w.s2_news * c.news_score
                   + w.s2_gap * gap_score)
        n.bias = _bias(c.sentiment, gap, w)
        n.reasons = c.reasons + [f"pre-open gap {gap:+.2%}"]
        out.append(n)
    return sorted(out, key=lambda c: (-c.score, c.symbol))[:top_n]
