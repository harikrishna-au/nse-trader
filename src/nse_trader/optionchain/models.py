from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime


@dataclass(frozen=True)
class OptionRow:
    strike: float
    right: str  # "CE" | "PE"
    oi: float
    volume: float
    ltp: float
    tradingsymbol: str = ""


@dataclass
class Chain:
    underlying: str
    spot: float
    expiry: date
    taken_at: datetime
    rows: list[OptionRow] = field(default_factory=list)

    def side(self, right: str) -> list[OptionRow]:
        return [r for r in self.rows if r.right == right]

    @property
    def total_oi(self) -> float:
        return sum(r.oi for r in self.rows)
