"""Backtest runner: the same Engine as paper/live, fed from stored candles."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from typing import Callable, Iterable

from ..config import Config
from ..engine import Engine
from ..models import Candle, Trade
from ..premarket.ranker import Weights, atr_pct, rank_stage1, rank_stage2
from ..strategies.base import Strategy
from .metrics import Summary, summarize


def daily_bars(candles: Iterable[Candle]) -> dict[str, list[Candle]]:
    """Aggregate intraday candles to one daily candle per symbol (ts = midnight)."""
    by: dict[tuple[str, date], list[Candle]] = defaultdict(list)
    for c in candles:
        by[(c.symbol, c.ts.date())].append(c)
    out: dict[str, list[Candle]] = defaultdict(list)
    for (sym, d), cs in sorted(by.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        cs.sort(key=lambda c: c.ts)
        out[sym].append(Candle(sym, cs[0].ts.replace(hour=0, minute=0), cs[0].open,
                               max(c.high for c in cs), min(c.low for c in cs),
                               cs[-1].close, sum(c.volume for c in cs)))
    return out


class AtrGapSelector:
    """Backtest stand-in for the live pre-market agent, using the SAME ranking code:
    ATR from prior days, and the day's first-bar open vs previous close as the gap
    (the closest available proxy for the pre-open price). News cannot be backtested:
    there is no point-in-time headline archive here, and an LLM reading old news is
    exactly the look-ahead trap the research warns about."""

    def __init__(self, daily: dict[str, list[Candle]], top_n: int = 8, stage1_n: int = 25,
                 atr_period: int = 14, weights: Weights = Weights()):
        self.daily, self.top_n, self.stage1_n = daily, top_n, stage1_n
        self.atr_period, self.w = atr_period, weights

    def pick(self, day: date) -> list[str] | None:
        """Selected symbols for `day`, or None if there isn't enough prior history."""
        atrs: dict[str, float] = {}
        quotes: dict[str, tuple[float, float]] = {}
        for sym, bars in self.daily.items():
            prior = [b for b in bars if b.ts.date() < day]
            today = next((b for b in bars if b.ts.date() == day), None)
            a = atr_pct(prior, self.atr_period)
            if a is None or today is None:
                continue
            atrs[sym] = a
            quotes[sym] = (today.open, prior[-1].close)
        if not atrs:
            return None
        s1 = rank_stage1(atrs, [], self.stage1_n, self.w)
        return [c.symbol for c in rank_stage2(s1, quotes, self.top_n, self.w)]


@dataclass
class BacktestResult:
    trades: list[Trade]
    days: list[date]
    skipped_days: list[date] = field(default_factory=list)
    summary: Summary | None = None
    forced_closes: int = 0  # square-offs blocked by missing candles


def run_backtest(candles: list[Candle], cfg: Config, strategies: list[Strategy],
                 selector: AtrGapSelector | None = None,
                 only_days: set[date] | None = None) -> BacktestResult:
    """`only_days` restricts which days are traded while the selector still sees all
    history (needed for walk-forward windows)."""
    by_day: dict[date, list[Candle]] = defaultdict(list)
    for c in candles:
        by_day[c.ts.date()].append(c)

    engine = Engine(cfg, strategies)
    traded: list[date] = []
    skipped: list[date] = []
    for day in sorted(by_day):
        stream = sorted(by_day[day], key=lambda c: (c.ts, c.symbol))
        # Strategies always SEE every candle (indicators stay warm across days);
        # `tradable` only restricts which symbols may take positions.
        if only_days is not None and day not in only_days:
            engine.tradable = set()
        elif selector is not None:
            picks = selector.pick(day)
            if picks is None:
                skipped.append(day)
                engine.tradable = set()
            else:
                engine.tradable = set(picks)
        else:
            engine.tradable = None
        engine.run(stream)
        if engine.tradable is None or engine.tradable:
            traded.append(day)
    engine.settle()
    res = BacktestResult(engine.broker.trades, traded, skipped, forced_closes=engine.forced_closes)
    res.summary = summarize(res.trades, traded, cfg.risk.starting_capital)
    return res
