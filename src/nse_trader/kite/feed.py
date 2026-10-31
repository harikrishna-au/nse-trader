"""Candle feed on top of Kite MCP's get_historical_data.

Only COMPLETED candles are emitted, in time order across symbols, each exactly
once. The engine therefore sees the same stream live as in a backtest.
"""
from __future__ import annotations

import time as _time
import logging
from datetime import datetime, timedelta
from typing import Callable, Iterator

from .broker import as_list
from .mcp_client import ToolClient, ToolError
from ..models import Candle

INTERVAL_MIN = {"minute": 1, "3minute": 3, "5minute": 5, "10minute": 10,
                "15minute": 15, "30minute": 30, "60minute": 60}
FMT = "%Y-%m-%d %H:%M:%S"
log = logging.getLogger("nse_trader.feed")


def parse_ts(raw: str) -> datetime:
    """Kite timestamps look like '2026-10-26T09:15:00+0530'. Return naive IST."""
    raw = str(raw).replace("T", " ")
    for cut in (19,):
        try:
            return datetime.strptime(raw[:cut], FMT)
        except ValueError:
            pass
    raise ValueError(f"unrecognised timestamp: {raw!r}")


def parse_candles(symbol: str, rows: list[dict]) -> list[Candle]:
    return [Candle(symbol, parse_ts(r["date"]), float(r["open"]), float(r["high"]),
                   float(r["low"]), float(r["close"]), float(r.get("volume", 0)))
            for r in rows]


class KiteCandleFeed:
    def __init__(self, tools: ToolClient, symbols: list[str], interval: str = "5minute",
                 exchange: str = "NSE", now: Callable[[], datetime] = datetime.now,
                 sleep: Callable[[float], None] = _time.sleep, settle_seconds: float = 3.0):
        if interval not in INTERVAL_MIN:
            raise ValueError(f"interval must be one of {sorted(INTERVAL_MIN)}")
        self.tools, self.symbols, self.interval, self.exchange = tools, symbols, interval, exchange
        self.step = timedelta(minutes=INTERVAL_MIN[interval])
        self._now, self._sleep, self._settle = now, sleep, settle_seconds
        self._tokens: dict[str, int] = {}
        self._last_emitted: dict[str, datetime] = {}

    def _token(self, sym: str) -> int:
        if sym in self._tokens:
            return self._tokens[sym]
        res = self.tools.call("search_instruments", {"query": f"{self.exchange}:{sym}",
                                                     "filter_on": "id", "limit": 5})
        rows = as_list(res, "instruments")
        hit = next((r for r in rows if r.get("tradingsymbol") == sym
                    and r.get("exchange", self.exchange) == self.exchange), None)
        if hit is None or "instrument_token" not in hit:
            raise ToolError(f"could not resolve instrument token for {self.exchange}:{sym}")
        self._tokens[sym] = int(hit["instrument_token"])
        return self._tokens[sym]

    def resolve_tokens(self) -> None:
        for sym in self.symbols:
            self._token(sym)

    def history(self, symbol: str, start: datetime, end: datetime,
                interval: str | None = None) -> list[Candle]:
        """`interval` overrides the feed's own (e.g. "day" for ATR); Kite accepts it as-is."""
        rows = as_list(self.tools.call("get_historical_data", {
            "instrument_token": self._token(symbol), "from_date": start.strftime(FMT),
            "to_date": end.strftime(FMT), "interval": interval or self.interval}), "candles")
        return parse_candles(symbol, rows)

    def poll(self) -> list[Candle]:
        """Fetch newly completed candles for all symbols, sorted by time."""
        now = self._now()
        start = now.replace(hour=9, minute=15, second=0, microsecond=0)
        out: list[Candle] = []
        for sym in self.symbols:
            try:
                candles = self.history(sym, start, now)
            except ToolError as e:  # one bad symbol must not stop the others; it is retried next poll
                log.warning("poll skipped %s: %s", sym, e)
                continue
            for c in candles:
                if c.ts + self.step > now:  # still forming
                    continue
                if c.ts > self._last_emitted.get(sym, datetime.min):
                    out.append(c)
                    self._last_emitted[sym] = c.ts
        return sorted(out, key=lambda c: (c.ts, c.symbol))

    def stream(self, until: datetime, on_tick: Callable[[datetime], None] | None = None,
               tick_s: float = 5.0) -> Iterator[Candle]:
        """Yield candles as they complete until `until`. Wakes every `tick_s` seconds, but only
        polls Kite on the candle boundary. `on_tick(now)` runs on EVERY wake-up even if no candle
        arrived: Kite's last 5-minute bar is stamped 15:10 (since 2026-08-03 continuous trading ends at 15:15), so nothing
        arrives after that and time-based actions such as the square-off, or keeping the
        connection warm, cannot wait for a candle."""
        next_poll = self._now()  # poll straight away
        while True:
            now = self._now()
            if on_tick is not None:
                on_tick(now)
            if now >= until:
                yield from self.poll()
                return
            if now >= next_poll:
                yield from self.poll()
                minutes = INTERVAL_MIN[self.interval]
                nxt = now.replace(second=0, microsecond=0)
                nxt += timedelta(minutes=minutes - (nxt.minute % minutes))
                next_poll = nxt + timedelta(seconds=self._settle)
            self._sleep(max(0.05, min(tick_s, (next_poll - self._now()).total_seconds())))
