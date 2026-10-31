"""EMA crossover confirmed by RSI.

Long : fast EMA crosses above slow EMA, close is above the slow EMA, and RSI is in
       a bullish-but-not-overbought band (default 50..70).
Short: mirror image (RSI 30..50).
Stop : atr_mult x ATR from entry. Target: rr x the stop distance.

Indicator state is carried across days per symbol (no cold start each morning), so
`update` must see every candle; the engine guarantees that.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, time

from ..models import Candle, Side, Signal
from .base import Strategy
from .indicators import ATR, EMA, RSI


@dataclass
class _State:
    fast: EMA
    slow: EMA
    rsi: RSI
    atr: ATR
    prev_diff: float | None = None
    cross: int = 0  # +1 crossed up on the last candle, -1 down, 0 none
    last_ts: datetime | None = None
    diff: float | None = None


class EmaRsi(Strategy):
    name = "ema_rsi"

    def __init__(self, fast: int = 9, slow: int = 21, rsi_period: int = 14,
                 rsi_long: tuple[float, float] = (50.0, 70.0),
                 rsi_short: tuple[float, float] = (30.0, 50.0),
                 atr_period: int = 14, atr_mult: float = 2.0, rr: float = 2.0,
                 first_entry: time = time(9, 45), last_entry: time = time(13, 30),
                 max_trades: int = 2):
        if fast >= slow:
            raise ValueError("fast EMA period must be shorter than slow")
        self.fast_p, self.slow_p, self.rsi_p = fast, slow, rsi_period
        self.rsi_long, self.rsi_short = rsi_long, rsi_short
        self.atr_p, self.atr_mult, self.rr = atr_period, atr_mult, rr
        self.first_entry, self.last_entry, self.max_trades = first_entry, last_entry, max_trades
        self._st: dict[str, _State] = {}
        self._count: dict[str, int] = {}

    def reset_day(self) -> None:
        self._count.clear()  # indicator state deliberately survives the day boundary

    def reject(self, signal: Signal) -> None:
        self._count[signal.symbol] = max(0, self._count.get(signal.symbol, 1) - 1)

    def update(self, candle: Candle, history: list[Candle]) -> None:
        st = self._st.get(candle.symbol)
        if st is None:
            st = self._st[candle.symbol] = _State(EMA(self.fast_p), EMA(self.slow_p),
                                                   RSI(self.rsi_p), ATR(self.atr_p))
        if st.last_ts == candle.ts:  # idempotent: on_candle may be called without update
            return
        st.last_ts = candle.ts
        f, s = st.fast.update(candle.close), st.slow.update(candle.close)
        st.rsi.update(candle.close)
        st.atr.update(candle)
        st.cross = 0
        if f is not None and s is not None:
            diff = f - s
            if st.prev_diff is not None:
                if st.prev_diff <= 0 < diff:
                    st.cross = 1
                elif st.prev_diff >= 0 > diff:
                    st.cross = -1
            st.prev_diff, st.diff = diff, diff

    def on_candle(self, candle: Candle, history: list[Candle]) -> Signal | None:
        self.update(candle, history)
        st = self._st[candle.symbol]
        t = candle.ts.time()
        if (st.cross == 0 or not self.first_entry <= t <= self.last_entry
                or self._count.get(candle.symbol, 0) >= self.max_trades):
            return None
        rsi, atr, slow = st.rsi.value, st.atr.value, st.slow.value
        if rsi is None or atr is None or slow is None or atr <= 0:
            return None

        if st.cross == 1 and candle.close > slow and self.rsi_long[0] <= rsi <= self.rsi_long[1]:
            side = Side.BUY
        elif st.cross == -1 and candle.close < slow and self.rsi_short[0] <= rsi <= self.rsi_short[1]:
            side = Side.SELL
        else:
            return None

        dist = self.atr_mult * atr
        px = candle.close
        stop = px - dist if side is Side.BUY else px + dist
        target = px + self.rr * dist if side is Side.BUY else px - self.rr * dist
        self._count[candle.symbol] = self._count.get(candle.symbol, 0) + 1
        return Signal(candle.symbol, side, stop, target, self.name,
                      f"EMA{self.fast_p}/{self.slow_p} cross {st.cross:+d}, RSI {rsi:.0f}, ATR {atr:.2f}")
