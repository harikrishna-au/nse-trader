"""Core domain types. Naive datetimes are IST throughout."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"

    @property
    def sign(self) -> int:
        return 1 if self is Side.BUY else -1

    @property
    def opposite(self) -> "Side":
        return Side.SELL if self is Side.BUY else Side.BUY


@dataclass(frozen=True)
class Instrument:
    """Instrument-agnostic so options/futures fit later without engine changes.

    For equities only `symbol` matters. Options will set kind="OPT" plus
    expiry/strike/right and a lot_size > 1.
    """

    symbol: str
    exchange: str = "NSE"
    kind: str = "EQ"
    lot_size: int = 1
    expiry: str | None = None
    strike: float | None = None
    right: str | None = None  # "CE" / "PE"


@dataclass(frozen=True)
class Candle:
    symbol: str
    ts: datetime  # candle start time
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


@dataclass(frozen=True)
class Signal:
    symbol: str
    side: Side
    stop: float
    target: float
    strategy: str
    reason: str = ""


@dataclass
class Order:
    id: int
    instrument: Instrument
    side: Side
    qty: int
    stop: float | None = None
    target: float | None = None
    strategy: str = ""
    is_exit: bool = False


@dataclass
class Position:
    instrument: Instrument
    side: Side
    qty: int
    entry_price: float
    stop: float
    target: float
    strategy: str
    opened_at: datetime
    entry_cost: float = 0.0

    def unrealized(self, price: float) -> float:
        return (price - self.entry_price) * self.qty * self.side.sign


@dataclass(frozen=True)
class Trade:
    """A closed round trip."""

    symbol: str
    side: Side
    qty: int
    entry_price: float
    exit_price: float
    opened_at: datetime
    closed_at: datetime
    gross_pnl: float
    costs: float
    exit_reason: str
    strategy: str

    @property
    def net_pnl(self) -> float:
        return self.gross_pnl - self.costs
