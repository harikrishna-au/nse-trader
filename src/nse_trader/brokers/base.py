"""The surface the engine needs from any broker (paper or live)."""
from __future__ import annotations

from typing import Protocol

from ..models import Candle, Instrument, Order, Position, Side, Trade


class Broker(Protocol):
    positions: dict[str, Position]
    trades: list[Trade]
    #: Set when the broker detects a state it cannot trust (e.g. position
    #: mismatch with the exchange). The engine stops new entries when True.
    halted: bool

    def on_candle(self, candle: Candle) -> None: ...

    def place_entry(self, instrument: Instrument, side: Side, qty: int,
                    stop: float, target: float, strategy: str) -> Order | None: ...

    def close_all(self) -> None: ...

    def pending_symbols(self) -> set[str]:
        """Symbols with an entry order placed but not yet filled."""

    def day_pnl(self) -> float: ...

    def equity(self) -> float: ...

    def reset_day(self) -> None: ...
