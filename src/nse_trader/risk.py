"""Risk manager. Deterministic, independent of any strategy or LLM output."""
from __future__ import annotations

import math
from datetime import datetime

from .config import RiskConfig
from .models import Position, Side, Signal


class RiskManager:
    def __init__(self, cfg: RiskConfig):
        self.cfg = cfg
        self.halted = False

    def reset_day(self) -> None:
        self.halted = False

    def check_daily_loss(self, day_pnl: float) -> bool:
        """Update and return the halt flag. Once halted, stays halted for the day."""
        limit = -self.cfg.max_daily_loss_pct * self.cfg.starting_capital
        if day_pnl <= limit:
            self.halted = True
        return self.halted

    def size(
        self,
        signal: Signal,
        ref_price: float,
        now: datetime,
        open_positions: dict[str, Position],
        equity: float,
    ) -> tuple[int, str]:
        """Return (qty, reason). qty == 0 means the signal is rejected."""
        c = self.cfg
        if self.halted:
            return 0, "daily loss limit hit"
        if now.time() >= c.entry_cutoff:
            return 0, "past entry cutoff"
        if signal.symbol in open_positions:
            return 0, "already in position"
        if len(open_positions) >= c.max_open_positions:
            return 0, "max open positions"

        stop_dist = abs(ref_price - signal.stop)
        if stop_dist / ref_price < c.min_stop_pct:
            return 0, "stop too tight"
        if signal.side is Side.BUY and not (signal.stop < ref_price < signal.target):
            return 0, "invalid long levels"
        if signal.side is Side.SELL and not (signal.target < ref_price < signal.stop):
            return 0, "invalid short levels"

        risk_cash = c.risk_per_trade_pct * equity
        qty = math.floor(risk_cash / stop_dist)

        per_pos_cap = c.max_position_notional_pct * c.starting_capital
        qty = min(qty, math.floor(per_pos_cap / ref_price))

        gross = sum(p.qty * p.entry_price for p in open_positions.values())
        room = c.max_total_notional_pct * c.starting_capital - gross
        qty = min(qty, math.floor(room / ref_price))

        if qty < 1:
            return 0, "size rounds to zero"
        return qty, "ok"
