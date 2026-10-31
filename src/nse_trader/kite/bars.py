"""Ticks -> candles, and a candle feed that emits each bar the moment it closes.

Compared with polling the history API (poll at the boundary, wait a settle delay, one HTTP call
per symbol), a completed bar here is emitted within one wake-up (~0.2 s) of the boundary."""
from __future__ import annotations

import threading
import time as _time
from datetime import datetime, timedelta
from typing import Callable, Iterator

from ..models import Candle
from .feed import INTERVAL_MIN, KiteCandleFeed
from .ticker import Tick


def bar_start(ts: datetime, minutes: int) -> datetime:
    """Start of the bar containing ts, aligned to the 09:15 open."""
    open_ = ts.replace(hour=9, minute=15, second=0, microsecond=0)
    steps = int((ts - open_).total_seconds() // (minutes * 60))
    return open_ + timedelta(minutes=minutes * max(steps, 0))


class BarBuilder:
    """Thread-safe. Volume per bar = growth of the day's cumulative volume across the bar."""

    def __init__(self, token_to_symbol: dict[int, str], minutes: int = 5):
        self.sym, self.minutes = token_to_symbol, minutes
        self._lock = threading.Lock()
        self._cur: dict[int, dict] = {}
        self._cum: dict[int, int] = {}  # last cumulative volume seen, carried across bars
        self._done: list[Candle] = []

    def on_ticks(self, ticks: list[Tick], now: datetime) -> None:
        with self._lock:
            for t in ticks:
                if t.token not in self.sym or t.ltp <= 0:
                    continue
                start = bar_start(now, self.minutes)
                bar = self._cur.get(t.token)
                if bar is not None and bar["start"] < start:
                    self._close(t.token)
                    bar = None
                if bar is None:
                    bar = self._cur[t.token] = {"start": start, "o": t.ltp, "h": t.ltp, "l": t.ltp,
                                                "c": t.ltp, "v0": self._cum.get(t.token, t.volume)}
                bar["h"], bar["l"], bar["c"] = max(bar["h"], t.ltp), min(bar["l"], t.ltp), t.ltp
                self._cum[t.token] = max(self._cum.get(t.token, 0), t.volume)

    def _close(self, token: int) -> None:
        b = self._cur.pop(token)
        vol = max(0, self._cum.get(token, b["v0"]) - b["v0"])
        self._done.append(Candle(self.sym[token], b["start"], b["o"], b["h"], b["l"], b["c"], float(vol)))

    def drain(self, now: datetime) -> list[Candle]:
        """Bars that have ended by `now`, even if no later tick arrived to close them."""
        with self._lock:
            for token, b in list(self._cur.items()):
                if now >= b["start"] + timedelta(minutes=self.minutes):
                    self._close(token)
            out, self._done = self._done, []
        return sorted(out, key=lambda c: (c.ts, c.symbol))


class TickCandleFeed:
    """Drop-in for KiteCandleFeed: poll() replays today's finished candles from the history API
    (warm-up); stream() then yields live bars built from the WebSocket ticks."""

    def __init__(self, tools, symbols: list[str], ticker, *, interval: str = "5minute",
                 now: Callable[[], datetime] = datetime.now, sleep: Callable[[float], None] = _time.sleep,
                 wake_s: float = 0.2, mode: str = "quote"):
        self.hist = KiteCandleFeed(tools, symbols, interval=interval, now=now, sleep=sleep)
        self.symbols, self.ticker, self.mode, self.wake_s = symbols, ticker, mode, wake_s
        self.minutes, self._now, self._sleep = INTERVAL_MIN[interval], now, sleep
        self._last: dict[str, datetime] = {}
        self.builder: BarBuilder | None = None

    def poll(self) -> list[Candle]:
        out = self.hist.poll()
        for c in out:
            self._last[c.symbol] = max(c.ts, self._last.get(c.symbol, datetime.min))
        return out

    def _start(self) -> None:
        tokens = {self.hist._token(s): s for s in self.symbols}
        self.builder = BarBuilder(tokens, self.minutes)
        self.ticker.on_ticks = lambda ts: self.builder.on_ticks(ts, self._now())
        self.ticker.subscribe(list(tokens), self.mode)

    def stream(self, until: datetime, on_tick: Callable[[datetime], None] | None = None,
               tick_s: float | None = None) -> Iterator[Candle]:
        if self.builder is None:
            self._start()
        while True:
            now = self._now()
            if on_tick is not None:
                on_tick(now)
            for c in self.builder.drain(now):
                if c.ts > self._last.get(c.symbol, datetime.min):  # never re-emit warm-up bars
                    self._last[c.symbol] = c.ts
                    yield c
            if now >= until:
                return
            self._sleep(self.wake_s)
