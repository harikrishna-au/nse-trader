"""Stale-data watchdog: never trade blind.

If prices stop arriving while the market is open, a strategy would keep acting on a frozen picture.
States: ok -> stale (after `stale_after_s` of silence: no NEW entries, alert) -> flatten (after
`flatten_after_s`: close everything and stay out for the day). If data returns while merely stale, trading
resumes; once flattened it does not. With a tick feed, a silent socket is caught much sooner than a
silent candle stream, since Kite sends a heartbeat roughly every second.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time

OK, STALE, FLATTEN = "ok", "stale", "flatten"


@dataclass(frozen=True)
class Status:
    state: str
    silent_s: float
    changed: bool  # True only on the check where the state moved: alert on this, not on every tick
    reason: str = ""


class FeedWatchdog:
    def __init__(self, *, stale_after_s: float = 480.0, flatten_after_s: float = 900.0,
                 tick_stale_s: float = 20.0, ticker=None,
                 session: tuple[time, time] = (time(9, 20), time(15, 5))):
        if flatten_after_s < stale_after_s:
            raise ValueError("flatten_after_s must be at least stale_after_s")
        self.stale_after_s, self.flatten_after_s, self.tick_stale_s = stale_after_s, flatten_after_s, tick_stale_s
        self.ticker, self.session = ticker, session
        self.state = OK
        self._last_data: datetime | None = None  # None = not armed: nothing has arrived yet today

    def candle(self, now: datetime) -> Status:
        """Call whenever a candle (data) arrives. Recovers from `stale`, never from `flatten`."""
        self._last_data = now
        if self.state == STALE:
            self.state = OK
            return Status(OK, 0.0, True, "data resumed")
        return Status(self.state, 0.0, False)

    def check(self, now: datetime) -> Status:
        if self._last_data is None or self.state == FLATTEN:
            return Status(self.state, 0.0, False)  # not armed yet, or already out for the day
        if not self.session[0] <= now.time() <= self.session[1]:
            return Status(self.state, 0.0, False)  # outside the trading window silence is normal
        silent = (now - self._last_data).total_seconds()
        tick_age = self.ticker.feed_age() if self.ticker is not None and self.ticker.connected.is_set() else 0.0
        if silent >= self.flatten_after_s:
            self.state = FLATTEN
            return Status(FLATTEN, silent, True, f"no data for {silent / 60:.0f} min")
        if (silent >= self.stale_after_s or tick_age >= self.tick_stale_s) and self.state == OK:
            self.state = STALE
            why = (f"no candles for {silent / 60:.0f} min" if silent >= self.stale_after_s
                   else f"tick feed silent for {tick_age:.0f}s")
            return Status(STALE, silent, True, why)
        return Status(self.state, silent, False)
