"""Opening range breakout: first N candles define the range; trade the first close outside it."""
from __future__ import annotations

from datetime import time

from ..models import Candle, Side, Signal
from .base import Strategy


class ORB(Strategy):
    name = "orb"

    def __init__(self, range_candles: int = 3, rr: float = 2.0,
                 last_entry: time = time(13, 0)):
        self.range_candles = range_candles
        self.rr = rr
        self.last_entry = last_entry
        self._traded: set[str] = set()

    def reset_day(self) -> None:
        self._traded.clear()

    def reject(self, signal) -> None:
        self._traded.discard(signal.symbol)

    def on_candle(self, candle: Candle, history: list[Candle]) -> Signal | None:
        if len(history) <= self.range_candles or candle.symbol in self._traded:
            return None
        if candle.ts.time() > self.last_entry:
            return None
        opening = history[: self.range_candles]
        hi = max(c.high for c in opening)
        lo = min(c.low for c in opening)

        if candle.close > hi:
            stop = lo
            target = candle.close + self.rr * (candle.close - stop)
            side = Side.BUY
        elif candle.close < lo:
            stop = hi
            target = candle.close - self.rr * (stop - candle.close)
            side = Side.SELL
        else:
            return None

        self._traded.add(candle.symbol)
        return Signal(candle.symbol, side, stop, target, self.name,
                      f"close {candle.close:.2f} broke range [{lo:.2f}, {hi:.2f}]")
