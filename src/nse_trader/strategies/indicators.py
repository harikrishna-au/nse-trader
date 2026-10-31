"""Incremental indicators: O(1) per candle, so they can run live and across days.
All use the standard definitions (EMA with SMA seed; RSI and ATR with Wilder smoothing)."""
from __future__ import annotations

from ..models import Candle


class EMA:
    def __init__(self, period: int):
        if period < 1:
            raise ValueError("period must be >= 1")
        self.period, self.k = period, 2.0 / (period + 1)
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, x: float) -> float | None:
        if self.value is None:
            self._seed.append(x)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = x * self.k + self.value * (1 - self.k)
        return self.value


class RSI:
    """Wilder's RSI. Ready after `period` price changes (period + 1 closes)."""

    def __init__(self, period: int = 14):
        self.period = period
        self.value: float | None = None
        self._prev: float | None = None
        self._g: list[float] = []
        self._l: list[float] = []
        self._avg_g: float | None = None
        self._avg_l: float | None = None

    def update(self, close: float) -> float | None:
        if self._prev is None:
            self._prev = close
            return None
        change, self._prev = close - self._prev, close
        gain, loss = max(change, 0.0), max(-change, 0.0)
        p = self.period
        if self._avg_g is None:
            self._g.append(gain)
            self._l.append(loss)
            if len(self._g) < p:
                return None
            self._avg_g, self._avg_l = sum(self._g) / p, sum(self._l) / p
        else:
            self._avg_g = (self._avg_g * (p - 1) + gain) / p
            self._avg_l = (self._avg_l * (p - 1) + loss) / p
        if self._avg_l == 0:
            self.value = 50.0 if self._avg_g == 0 else 100.0
        else:
            self.value = 100.0 - 100.0 / (1.0 + self._avg_g / self._avg_l)
        return self.value


class ATR:
    """Wilder's average true range, in price units."""

    def __init__(self, period: int = 14):
        self.period = period
        self.value: float | None = None
        self._prev_close: float | None = None
        self._seed: list[float] = []

    def update(self, c: Candle) -> float | None:
        tr = c.high - c.low if self._prev_close is None else max(
            c.high - c.low, abs(c.high - self._prev_close), abs(c.low - self._prev_close))
        self._prev_close = c.close
        if self.value is None:
            self._seed.append(tr)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = (self.value * (self.period - 1) + tr) / self.period
        return self.value
