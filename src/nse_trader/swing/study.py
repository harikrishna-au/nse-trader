"""Matched-control study of swing strategies on daily bars.

PRE-REGISTERED (written before any result was looked at):
  * Strategies: S1 SMA200 trend, S2 RSI(2) pullback, S3 Donchian 55/20, S4 monthly
    cross-sectional momentum (top 10 of the universe by 126-day return, hold 21 days).
    Textbook parameters, never tuned.
  * Benchmark for every trade: the average gross return of ALL OTHER stocks in the universe
    over exactly the same entry/exit dates. This removes market direction: in a bull market
    every long-only rule looks good. Survivorship bias (today's index members are past winners)
    lifts strategy and benchmark alike, so it largely cancels in the EXCESS.
  * Split: first 70% of the calendar = development, last 30% = HOLDOUT. Only the holdout can pass.
  * PASS = holdout net excess > 0 AND net return > 0 AND t >= 2.5 (0.05/4 tests) with the
    t-stat CLUSTERED BY MONTH (trades entered in the same month are not independent) AND at
    least 12 holdout months.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import date

from ..models import Candle
from .signals import TIME_SERIES, momentum_picks

T_MIN = 2.5
MIN_HOLDOUT_MONTHS = 12
SPLIT = 0.70


@dataclass(frozen=True)
class DeliveryCosts:
    """Delivery (CNC) round trip as a fraction of turnover. From memory of the Zerodha rate card:
    verify before relying on it. Brokerage on delivery is zero there."""
    stt_each_side: float = 0.001
    stamp_buy: float = 0.00015
    exchange_txn_each_side: float = 0.0000297
    sebi_each_side: float = 0.000001
    gst: float = 0.18
    slippage_each_side: float = 0.0005

    def round_trip(self) -> float:
        fees = 2 * self.exchange_txn_each_side + 2 * self.sebi_each_side
        return 2 * self.stt_each_side + self.stamp_buy + fees + self.gst * fees + 2 * self.slippage_each_side


@dataclass(frozen=True)
class SwingTrade:
    strategy: str
    symbol: str
    entry: date
    exit: date
    gross: float  # open-to-open return
    bench: float  # mean gross of all other stocks over the same dates
    cost: float

    @property
    def net(self) -> float:
        return self.gross - self.cost

    @property
    def excess_net(self) -> float:
        return self.gross - self.bench - self.cost

    @property
    def days(self) -> int:
        return (self.exit - self.entry).days


@dataclass
class Row:
    label: str
    n: int = 0
    months: int = 0
    hold_days: float = 0.0
    gross: float = 0.0
    bench: float = 0.0
    net: float = 0.0
    excess_net: float = 0.0
    win: float = 0.0
    t: float = 0.0

    @property
    def passes(self) -> bool:
        return self.net > 0 and self.excess_net > 0 and self.t >= T_MIN and self.months >= MIN_HOLDOUT_MONTHS


def month_t(trades: list[SwingTrade], attr: str = "excess_net") -> tuple[float, int]:
    by: dict[tuple, list[float]] = defaultdict(list)
    for t in trades:
        by[(t.entry.year, t.entry.month)].append(getattr(t, attr))
    means = [sum(v) / len(v) for v in by.values()]
    n = len(means)
    if n < 3:
        return 0.0, n
    mu = sum(means) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in means) / (n - 1))
    return (mu / (sd / math.sqrt(n)) if sd > 0 else 0.0), n


def summarize(label: str, trades: list[SwingTrade]) -> Row:
    r = Row(label)
    if not trades:
        return r
    k = len(trades)
    r.n, r.hold_days = k, sum(t.days for t in trades) / k
    r.gross, r.bench = sum(t.gross for t in trades) / k, sum(t.bench for t in trades) / k
    r.net, r.excess_net = sum(t.net for t in trades) / k, sum(t.excess_net for t in trades) / k
    r.win = sum(t.net > 0 for t in trades) / k
    r.t, r.months = month_t(trades)
    return r


class Universe:
    def __init__(self, bars: dict[str, list[Candle]]):
        self.bars = {s: b for s, b in bars.items() if len(b) > 260}
        self.open = {s: {c.ts.date(): c.open for c in b} for s, b in self.bars.items()}
        self.idx = {s: {c.ts.date(): i for i, c in enumerate(b)} for s, b in self.bars.items()}

    def bench(self, d0: date, d1: date, exclude: str) -> float | None:
        rets = [o[d1] / o[d0] - 1 for s, o in self.open.items()
                if s != exclude and d0 in o and d1 in o]
        return sum(rets) / len(rets) if len(rets) >= 5 else None


def build_trades(uni: Universe, cost: float) -> dict[str, list[SwingTrade]]:
    out: dict[str, list[SwingTrade]] = {}
    for name, fn in TIME_SERIES.items():
        ts: list[SwingTrade] = []
        for s, bars in uni.bars.items():
            for e, x in fn(bars):
                d0, d1 = bars[e].ts.date(), bars[x].ts.date()
                b = uni.bench(d0, d1, s)
                if b is None:
                    continue
                ts.append(SwingTrade(name, s, d0, d1, bars[x].open / bars[e].open - 1, b, cost))
        out[name] = ts

    # S4: month-end ranking. Decide on the last trading day of each month, enter next open, hold 21 bars.
    name, ts = "S4 monthly momentum: top 10 by 126d return", []
    closes = {s: [c.close for c in b] for s, b in uni.bars.items()}
    all_dates = sorted({c.ts.date() for b in uni.bars.values() for c in b})
    month_ends = [d for d, nxt in zip(all_dates, all_dates[1:]) if (d.year, d.month) != (nxt.year, nxt.month)]
    for d in month_ends:
        pos = {s: uni.idx[s][d] for s in uni.bars if d in uni.idx[s]}
        for s in momentum_picks(closes, pos, 126, 10):
            i = pos[s]
            if i + 1 + 21 >= len(uni.bars[s]):
                continue
            e, x = i + 1, i + 1 + 21
            d0, d1 = uni.bars[s][e].ts.date(), uni.bars[s][x].ts.date()
            b = uni.bench(d0, d1, s)
            if b is not None:
                ts.append(SwingTrade(name, s, d0, d1, uni.bars[s][x].open / uni.bars[s][e].open - 1, b, cost))
    out[name] = ts
    return out


def split_date(trades: dict[str, list[SwingTrade]]) -> date:
    ds = sorted(t.entry for v in trades.values() for t in v)
    return ds[0] + (ds[-1] - ds[0]) * SPLIT


def run_study(bars: dict[str, list[Candle]], costs: DeliveryCosts = DeliveryCosts()):
    uni = Universe(bars)
    trades = build_trades(uni, costs.round_trip())
    cut = split_date(trades)
    rows = {}
    for name, ts in trades.items():
        rows[name] = (summarize(name, [t for t in ts if t.entry < cut]),
                      summarize(name, [t for t in ts if t.entry >= cut]))
    return rows, cut, costs.round_trip(), len(uni.bars)
