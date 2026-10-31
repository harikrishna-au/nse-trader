"""Control strategies. If a real strategy can't beat these after costs, it has no edge."""
from __future__ import annotations

import random
import zlib
from datetime import time

from ..models import Candle, Side, Signal
from .base import Strategy
from .indicators import ATR


class RandomEntry(Strategy):
    """Random time, random direction, with the same risk geometry as the strategy under
    test: stop distance = the opening-range height (ORB control) or atr_mult x ATR
    (EMA/RSI control); target = rr x that. Deterministic per (seed, symbol, day)."""

    name = "random"

    def __init__(self, range_candles: int = 3, rr: float = 2.0, seed: int = 0,
                 first: time = time(9, 30), last: time = time(13, 0),
                 atr_mult: float | None = None, atr_period: int = 14):
        self.range_candles, self.rr, self.seed = range_candles, rr, seed
        self.atr_mult, self.atr_period = atr_mult, atr_period
        self._atr: dict[str, ATR] = {}
        self.first, self.last = first, last
        self._plan: dict[str, tuple[time, Side]] = {}
        self._done: set[str] = set()

    def reject(self, signal) -> None:
        self._done.discard(signal.symbol)  # vetoed: try again on the next bar that passes

    def update(self, candle: Candle, history: list[Candle]) -> None:
        if self.atr_mult is not None:
            self._atr.setdefault(candle.symbol, ATR(self.atr_period)).update(candle)

    def reset_day(self) -> None:
        self._plan.clear()
        self._done.clear()

    def _make_plan(self, candle: Candle) -> tuple[time, Side]:
        key = zlib.crc32(f"{self.seed}|{candle.symbol}|{candle.ts.date()}".encode())
        rng = random.Random(key)
        minutes = (self.last.hour * 60 + self.last.minute) - (self.first.hour * 60 + self.first.minute)
        m = self.first.hour * 60 + self.first.minute + 5 * rng.randrange(max(1, minutes // 5))
        return time(m // 60, m % 60), rng.choice([Side.BUY, Side.SELL])

    def on_candle(self, candle: Candle, history: list[Candle]) -> Signal | None:
        sym = candle.symbol
        if len(history) <= self.range_candles or sym in self._done:
            return None
        plan = self._plan.setdefault(sym, self._make_plan(candle))
        if candle.ts.time() < plan[0]:
            return None
        self._done.add(sym)
        if self.atr_mult is not None:
            atr = self._atr[sym].value
            height = self.atr_mult * atr if atr else 0.0
        else:
            opening = history[: self.range_candles]
            height = max(c.high for c in opening) - min(c.low for c in opening)
        if height <= 0:
            return None
        side, px = plan[1], candle.close
        stop = px - height if side is Side.BUY else px + height
        target = px + self.rr * height if side is Side.BUY else px - self.rr * height
        return Signal(sym, side, stop, target, self.name, "random control")
