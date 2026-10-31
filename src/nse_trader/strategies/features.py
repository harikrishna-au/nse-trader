"""Volume and VWAP features, computed once and shared by the event study and the
strategy filters so they can never disagree.

VWAP resets each day. RVOL compares a bar's volume with the AVERAGE VOLUME OF THE SAME
BAR OF THE DAY over previous days (volume is strongly time-of-day dependent, so a
plain rolling mean is misleading). Surge compares with the last N bars.

Data caveat: Yahoo reports 0 volume for the 09:15 bar, so bar 0 never gets an RVOL.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import date, time

from ..models import Candle

SESSION_OPEN = time(9, 15)


def bar_index(c: Candle, minutes: int = 5) -> int:
    return ((c.ts.hour * 60 + c.ts.minute) - (SESSION_OPEN.hour * 60 + SESSION_OPEN.minute)) // minutes


@dataclass(frozen=True)
class Features:
    vwap: float
    dev: float  # (close - vwap) / vwap
    rvol: float | None  # volume / mean volume of the same bar over prior days
    surge: float | None  # volume / mean volume of the previous N bars
    bar: int


class _Sym:
    def __init__(self, rvol_days: int, surge_bars: int):
        self.day: date | None = None
        self.pv = self.v = 0.0
        self.today_vol: dict[int, float] = {}
        self.hist: dict[int, deque] = defaultdict(lambda: deque(maxlen=rvol_days))
        self.recent: deque = deque(maxlen=surge_bars)


class FeatureTracker:
    def __init__(self, rvol_days: int = 10, rvol_min_days: int = 5, surge_bars: int = 20,
                 minutes: int = 5):
        self.rvol_days, self.rvol_min_days = rvol_days, rvol_min_days
        self.surge_bars, self.minutes = surge_bars, minutes
        self._s: dict[str, _Sym] = {}
        self._last: dict[str, Features] = {}

    def update(self, c: Candle) -> Features:
        s = self._s.get(c.symbol)
        if s is None:
            s = self._s[c.symbol] = _Sym(self.rvol_days, self.surge_bars)
        d = c.ts.date()
        if s.day != d:  # new day: bank yesterday's per-bar volumes, reset VWAP
            for idx, vol in s.today_vol.items():
                s.hist[idx].append(vol)
            s.today_vol, s.pv, s.v, s.day = {}, 0.0, 0.0, d
        idx = bar_index(c, self.minutes)

        typical = (c.high + c.low + c.close) / 3.0
        s.pv += typical * c.volume
        s.v += c.volume
        vwap = s.pv / s.v if s.v > 0 else c.close

        rvol = None
        past = s.hist.get(idx)
        if idx >= 1 and past is not None and len(past) >= self.rvol_min_days:
            mean = sum(past) / len(past)
            rvol = c.volume / mean if mean > 0 else None

        surge = None
        if idx >= 1 and len(s.recent) == self.surge_bars:
            mean = sum(s.recent) / self.surge_bars
            surge = c.volume / mean if mean > 0 else None

        s.today_vol[idx] = c.volume
        s.recent.append(c.volume)
        f = Features(vwap, (c.close - vwap) / vwap if vwap else 0.0, rvol, surge, idx)
        self._last[c.symbol] = f
        return f

    def last(self, symbol: str) -> Features | None:
        return self._last.get(symbol)
