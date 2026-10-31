from __future__ import annotations

from abc import ABC, abstractmethod

from ..models import Candle, Signal


class Strategy(ABC):
    name: str = "base"

    @abstractmethod
    def on_candle(self, candle: Candle, history: list[Candle]) -> Signal | None:
        """Called on each completed candle. `history` holds today's candles for
        this symbol up to and including `candle`. Return a Signal to request an
        entry; sizing and approval belong to the risk manager."""

    def update(self, candle: Candle, history: list[Candle]) -> None:
        """Called for EVERY candle of every symbol, even when trading is halted, past
        square-off, or the symbol isn't tradable today. Keep indicator state here."""

    def reject(self, signal: Signal) -> None:
        """The signal was vetoed before becoming a trade; give back any per-day budget
        it consumed."""

    def reset_day(self) -> None:
        """Clear per-day state."""
