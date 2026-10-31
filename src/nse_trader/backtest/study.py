"""Event study: does a signal predict anything at all, before any stop/target tuning?

For every firing of a pre-registered signal we enter at the NEXT bar's open, exit after
h bars (or at end of day), and subtract the full round-trip cost. The hypotheses below
were written down before the results were seen. Statistics are deliberately conservative:

* one event per symbol per day per hypothesis (no overlapping repeats)
* the t-statistic is CLUSTERED BY DAY: neighbouring stocks move together, so 100 events
  on one day are not 100 independent observations
* a signal only "passes" if net mean > 0, |t| >= T_MIN (Bonferroni-style, for 16 tests),
  and net mean is positive in EVERY calendar month with enough events
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, time
from typing import Callable

from ..config import CostModel
from ..costs import leg_costs
from ..models import Candle, Side
from ..strategies.features import FeatureTracker, Features, bar_index
from ..strategies.indicators import EMA, RSI

WINDOW_START, WINDOW_END, EOD_EXIT = time(9, 30), time(13, 30), time(15, 15)
HORIZONS = (1, 2, 4, 8)  # bars held; "EOD" is added separately
PRIMARY = (8, "EOD")  # the horizons that count toward pass/fail and the multiplicity
T_MIN = 3.0  # |t| needed to pass (0.05 / 16 tests ~ z 2.96)
MIN_MONTH_EVENTS = 5


@dataclass
class Bar:
    c: Candle
    f: Features
    rsi: float | None
    cross: int  # EMA 9/21 crossover this bar: +1, -1, 0
    gap: float | None  # day open vs previous close
    day_open: float
    orb: int  # +1/-1 on the FIRST bar that closes outside the opening range (bars 0-2), else 0


def round_trip_cost_frac(m: CostModel, notional: float = 30_000.0, price: float = 1000.0) -> float:
    """All-in round trip as a fraction of notional: statutory + brokerage + slippage both ways."""
    qty = int(notional / price)
    turnover = qty * price
    fees = leg_costs(m, Side.BUY, qty, price) + leg_costs(m, Side.SELL, qty, price)
    return fees / turnover + 2 * m.slippage_pct


def build_bars(candles: list[Candle], fast: int = 9, slow: int = 21,
               rsi_period: int = 14) -> dict[str, list[list[Bar]]]:
    """symbol -> list of days -> list of Bars, with indicators carried across days."""
    by_sym: dict[str, list[Candle]] = defaultdict(list)
    for c in candles:
        by_sym[c.symbol].append(c)
    out: dict[str, list[list[Bar]]] = {}
    for sym, cs in by_sym.items():
        cs.sort(key=lambda c: c.ts)
        tracker = FeatureTracker()
        ef, es, rsi = EMA(fast), EMA(slow), RSI(rsi_period)
        prev_diff, prev_close = None, None
        days: list[list[Bar]] = []
        cur: list[Bar] = []
        day: date | None = None
        day_open = gap = None
        orb_hi = orb_lo = None
        orb_done = False
        for c in cs:
            if c.ts.date() != day:
                if cur:
                    days.append(cur)
                cur, day, day_open = [], c.ts.date(), c.open
                gap = (c.open / prev_close - 1) if prev_close else None
                orb_hi, orb_lo, orb_done = c.high, c.low, False
            f = tracker.update(c)
            fv, sv, r = ef.update(c.close), es.update(c.close), rsi.update(c.close)
            cross = 0
            if fv is not None and sv is not None:
                diff = fv - sv
                if prev_diff is not None:
                    cross = 1 if prev_diff <= 0 < diff else (-1 if prev_diff >= 0 > diff else 0)
                prev_diff = diff
            idx = f.bar
            orb = 0
            if idx <= 2:
                orb_hi, orb_lo = max(orb_hi, c.high), min(orb_lo, c.low)
            elif not orb_done:
                if c.close > orb_hi:
                    orb, orb_done = 1, True
                elif c.close < orb_lo:
                    orb, orb_done = -1, True
            cur.append(Bar(c, f, r, cross, gap, day_open, orb))
            prev_close = c.close
        if cur:
            days.append(cur)
        out[sym] = days
    return out


# --- pre-registered hypotheses (side: +1 long, -1 short, 0 no signal) ---------------
def _vwap_aligned(b: Bar, side: int) -> bool:
    return (b.f.dev > 0) if side > 0 else (b.f.dev < 0)


def _rvol(b: Bar, x: float) -> bool:
    return b.f.rvol is not None and b.f.rvol >= x


def h_baseline(b): return 1
def h1(b): return b.cross
def h2(b): return b.cross if b.cross and _rvol(b, 1.5) else 0
def h3(b): return b.cross if b.cross and _rvol(b, 1.5) and _vwap_aligned(b, b.cross) else 0
def h4(b): return b.orb
def h5(b): return b.orb if b.orb and _rvol(b, 1.5) and _vwap_aligned(b, b.orb) else 0


def h6(b):  # momentum away from VWAP on heavy volume
    if not _rvol(b, 2.0) or b.rsi is None:
        return 0
    if b.f.dev >= 0.005 and b.rsi >= 60:
        return 1
    if b.f.dev <= -0.005 and b.rsi <= 40:
        return -1
    return 0


def h7(b):  # reversion from a stretched VWAP deviation
    if b.rsi is None:
        return 0
    if b.f.dev <= -0.008 and b.rsi <= 35:
        return 1
    if b.f.dev >= 0.008 and b.rsi >= 65:
        return -1
    return 0


def h8(b):  # gap-and-go: gap >= 1% and price holding on the gap's side of the open
    if b.gap is None or abs(b.gap) < 0.01:
        return 0
    side = 1 if b.gap > 0 else -1
    return side if (b.c.close - b.day_open) * side > 0 else 0


HYPOTHESES: list[tuple[str, str, Callable[[Bar], int]]] = [
    ("H0", "BASELINE every bar, long (reference, not counted)", h_baseline),
    ("H1", "EMA9/21 cross", h1),
    ("H2", "EMA cross + RVOL>=1.5", h2),
    ("H3", "EMA cross + RVOL>=1.5 + VWAP side", h3),
    ("H4", "ORB first breakout", h4),
    ("H5", "ORB + RVOL>=1.5 + VWAP side", h5),
    ("H6", "VWAP momentum: dev>=0.5%, RVOL>=2, RSI>=60 (mirror short)", h6),
    ("H7", "VWAP reversion: dev<=-0.8%, RSI<=35 (mirror short)", h7),
    ("H8", "Gap-and-go: |gap|>=1%, holding gap side of open", h8),
]


@dataclass
class Event:
    day: date
    side: int
    net: dict  # horizon -> net signed return


@dataclass
class Result:
    hid: str
    desc: str
    horizon: object
    n: int = 0
    days: int = 0
    gross: float = 0.0
    net: float = 0.0
    win: float = 0.0
    t: float = 0.0
    t_gross: float = 0.0  # t-stat of the move before costs: does the signal predict anything?
    months: dict = field(default_factory=dict)  # (y, m) -> (n, mean net)

    @property
    def months_all_positive(self) -> bool:
        ms = [v for v in self.months.values() if v[0] >= MIN_MONTH_EVENTS]
        return bool(ms) and all(m[1] > 0 for m in ms)

    @property
    def passes(self) -> bool:
        return self.net > 0 and self.t >= T_MIN and self.months_all_positive


def clustered_t(values_by_day: dict[date, list[float]]) -> float:
    """t-stat of the mean of per-day means (days are the independent units)."""
    means = [sum(v) / len(v) for v in values_by_day.values() if v]
    n = len(means)
    if n < 3:
        return 0.0
    mu = sum(means) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in means) / (n - 1))
    return mu / (sd / math.sqrt(n)) if sd > 0 else 0.0


def forward_returns(day_bars: list[Bar], i: int, side: int, cost: float) -> dict:
    """Net signed returns for a signal on bar i. Entry: next bar's open."""
    e = i + 1
    if e >= len(day_bars):
        return {}
    entry = day_bars[e].c.open
    out = {}
    for h in HORIZONS:
        x = e + h - 1
        if x < len(day_bars):
            out[h] = side * (day_bars[x].c.close / entry - 1) - cost
    last = max((k for k in range(e, len(day_bars)) if day_bars[k].c.ts.time() <= EOD_EXIT), default=None)
    if last is not None:
        out["EOD"] = side * (day_bars[last].c.close / entry - 1) - cost
    return out


def run_study(bars: dict[str, list[list[Bar]]], cost: float,
              hypotheses=HYPOTHESES, first_only: bool = True) -> list[Result]:
    acc: dict[tuple, dict] = {}
    for hid, desc, fn in hypotheses:
        first_only_h = first_only and hid != "H0"
        events: list[tuple[str, Event]] = []
        for sym, days in bars.items():
            for day_bars in days:
                fired = False
                for i, b in enumerate(day_bars):
                    t = b.c.ts.time()
                    if not WINDOW_START <= t <= WINDOW_END or (first_only_h and fired):
                        continue
                    side = fn(b)
                    if not side:
                        continue
                    fr = forward_returns(day_bars, i, side, cost)
                    if fr:
                        events.append((sym, Event(b.c.ts.date(), side, fr)))
                        fired = True
        acc[hid] = {"desc": desc, "events": [e for _, e in events]}

    results = []
    for hid, desc, _ in hypotheses:
        evs = acc[hid]["events"]
        for h in (*HORIZONS, "EOD"):
            rows = [(e.day, e.net[h]) for e in evs if h in e.net]
            r = Result(hid, desc, h)
            if rows:
                by_day: dict[date, list[float]] = defaultdict(list)
                by_month: dict[tuple, list[float]] = defaultdict(list)
                for d, x in rows:
                    by_day[d].append(x)
                    by_month[(d.year, d.month)].append(x)
                nets = [x for _, x in rows]
                r.n, r.days = len(nets), len(by_day)
                r.net = sum(nets) / len(nets)
                r.gross = r.net + cost
                r.win = sum(x > 0 for x in nets) / len(nets)
                r.t = clustered_t(by_day)
                r.t_gross = clustered_t({d: [x + cost for x in v] for d, v in by_day.items()})
                r.months = {k: (len(v), sum(v) / len(v)) for k, v in by_month.items()}
            results.append(r)
    return results
