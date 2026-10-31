"""Volume / VWAP gate that wraps any strategy.

The inner strategy proposes a signal; the gate vetoes it unless volume (and optionally
VWAP side) confirm. A vetoed signal is handed back via `reject()` so the inner strategy
does not spend its once-per-day trade slot on a trade that never happened.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..models import Candle, Side, Signal
from .base import Strategy
from .features import FeatureTracker


@dataclass(frozen=True)
class FilterSpec:
    rvol_min: float | None = 1.5  # volume vs same bar of prior days; None = off
    surge_min: float | None = None  # volume vs previous N bars; None = off
    vwap_side: bool = True  # longs above VWAP, shorts below
    rvol_days: int = 10
    rvol_min_days: int = 5
    surge_bars: int = 20
    chain_veto: bool = False  # veto entries that fight a strong option-chain lean (UNVALIDATED)


class FilteredStrategy(Strategy):
    def __init__(self, inner: Strategy, spec: FilterSpec = FilterSpec()):
        self.inner, self.spec = inner, spec
        self.name = inner.name  # trades stay attributed to the underlying strategy
        self.tracker = FeatureTracker(spec.rvol_days, spec.rvol_min_days, spec.surge_bars)
        self._seen: dict[str, object] = {}
        self.vetoed = 0
        self.chain_bias: dict[str, str] = {}  # symbol -> bullish/bearish/neutral, set by the runner

    def _features(self, candle: Candle):
        if self._seen.get(candle.symbol) != candle.ts:  # update() and on_candle() may both run
            self._seen[candle.symbol] = candle.ts
            self.tracker.update(candle)
        return self.tracker.last(candle.symbol)

    def update(self, candle: Candle, history: list[Candle]) -> None:
        self._features(candle)
        self.inner.update(candle, history)

    def reset_day(self) -> None:
        self.inner.reset_day()

    def reject(self, signal: Signal) -> None:
        self.inner.reject(signal)

    def on_candle(self, candle: Candle, history: list[Candle]) -> Signal | None:
        f = self._features(candle)
        sig = self.inner.on_candle(candle, history)
        if sig is None:
            return None
        s = self.spec
        ok = True
        if s.rvol_min is not None:
            ok &= f.rvol is not None and f.rvol >= s.rvol_min
        if s.surge_min is not None:
            ok &= f.surge is not None and f.surge >= s.surge_min
        if s.vwap_side:
            ok &= f.dev > 0 if sig.side is Side.BUY else f.dev < 0
        if s.chain_veto:
            bias = self.chain_bias.get(candle.symbol)
            if (bias == "bullish" and sig.side is Side.SELL) or (bias == "bearish" and sig.side is Side.BUY):
                ok = False
        if not ok:
            self.vetoed += 1
            self.inner.reject(sig)
            return None
        return sig
