"""Is today a trading day? Weekends from the date, holidays from config/nse_holidays.yaml."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml

DEFAULT = Path(__file__).resolve().parents[2] / "config" / "nse_holidays.yaml"


@dataclass(frozen=True)
class Calendar:
    valid_from: date
    valid_to: date
    holidays: dict[date, str]

    def status(self, d: date) -> tuple[str, str]:
        """('open'|'weekend'|'holiday'|'unknown', reason). 'unknown' = weekday outside the
        range this file covers: treat as open, but warn."""
        if d.weekday() >= 5:
            return "weekend", d.strftime("%A")
        if d in self.holidays:
            return "holiday", self.holidays[d]
        if not self.valid_from <= d <= self.valid_to:
            return "unknown", f"holiday list only covers {self.valid_from}..{self.valid_to}"
        return "open", ""


def _as_date(v) -> date:
    return v if isinstance(v, date) else date.fromisoformat(str(v))


def load_calendar(path: Path | str = DEFAULT) -> Calendar:
    raw = yaml.safe_load(Path(path).read_text())
    return Calendar(_as_date(raw["valid_from"]), _as_date(raw["valid_to"]),
                    {_as_date(k): str(v) for k, v in (raw.get("holidays") or {}).items()})
