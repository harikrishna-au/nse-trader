"""Simulated broker.

Fill model (deliberately conservative):
- Entry orders placed on a candle close fill at the NEXT candle's open, with
  adverse slippage.
- Stops/targets are checked against each candle's high/low. If one candle
  touches both, the stop is assumed to hit first.
- A gap through the stop fills at the open (worse than the stop), not at the stop.
"""
from __future__ import annotations

from datetime import datetime

from ..config import Config
from ..costs import leg_costs, slipped_price
from ..models import Candle, Instrument, Order, Position, Side, Trade


class PaperBroker:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.positions: dict[str, Position] = {}
        self.pending: list[Order] = []
        self.trades: list[Trade] = []
        self.last_price: dict[str, float] = {}
        self._last_ts: dict[str, datetime] = {}
        self._next_id = 1
        self._realized_net = 0.0  # net of costs, closed trades only
        self._open_costs = 0.0  # entry costs of still-open positions
        self.halted = False

    def pending_symbols(self) -> set[str]:
        return {o.instrument.symbol for o in self.pending if not o.is_exit}

    def reset_day(self) -> None:
        self.pending.clear()
        self._realized_net = 0.0

    # --- account state -------------------------------------------------
    def day_pnl(self) -> float:
        """Realized net P&L + unrealized - entry costs already paid on open positions."""
        unreal = sum(
            p.unrealized(self.last_price.get(s, p.entry_price))
            for s, p in self.positions.items()
        )
        return self._realized_net + unreal - self._open_costs

    def equity(self) -> float:
        return self.cfg.risk.starting_capital + self.day_pnl()

    # --- order entry ---------------------------------------------------
    def place_entry(self, instrument: Instrument, side: Side, qty: int,
                    stop: float, target: float, strategy: str) -> Order:
        order = Order(self._next_id, instrument, side, qty, stop, target, strategy)
        self._next_id += 1
        self.pending.append(order)
        return order

    def close_all(self) -> None:
        """Queue market exits for every open position (filled at next candle open)."""
        for sym, pos in self.positions.items():
            order = Order(self._next_id, pos.instrument, pos.side.opposite,
                          pos.qty, strategy=pos.strategy, is_exit=True)
            self._next_id += 1
            self.pending.append(order)

    def force_close_all(self) -> int:
        """Close anything still open at its last known price (used when a data gap
        left no candle to fill the square-off). Returns how many were closed."""
        n = 0
        for sym in list(self.positions):
            self._close(sym, self.last_price[sym], self._last_ts[sym], "eod_forced", slip=True)
            n += 1
        self.pending.clear()
        return n

    # --- simulation ----------------------------------------------------
    def on_candle(self, candle: Candle) -> None:
        sym = candle.symbol
        self.last_price[sym] = candle.close
        self._last_ts[sym] = candle.ts

        # 1) fill pending orders at this candle's open
        remaining: list[Order] = []
        for order in self.pending:
            if order.instrument.symbol != sym:
                remaining.append(order)
                continue
            if order.is_exit:
                if sym in self.positions:
                    self._close(sym, candle.open, candle.ts, "square_off", slip=True)
            elif sym not in self.positions:
                self._open(order, candle)
        self.pending = remaining

        # 2) stop / target checks within the candle
        pos = self.positions.get(sym)
        if pos is None:
            return
        # Entry candle: the fill happened at the open, so high/low still apply.
        if pos.side is Side.BUY:
            stop_hit, target_hit = candle.low <= pos.stop, candle.high >= pos.target
            stop_px = min(pos.stop, candle.open)  # gap-through fills at open
            target_px = max(pos.target, candle.open)
        else:
            stop_hit, target_hit = candle.high >= pos.stop, candle.low <= pos.target
            stop_px = max(pos.stop, candle.open)
            target_px = min(pos.target, candle.open)

        if stop_hit:
            self._close(sym, stop_px, candle.ts, "stop", slip=True)
        elif target_hit:
            # Limit-style target: no slippage.
            self._close(sym, target_px, candle.ts, "target", slip=False)

    # --- internals -----------------------------------------------------
    def _open(self, order: Order, candle: Candle) -> None:
        px = slipped_price(self.cfg.costs, order.side, candle.open)
        cost = leg_costs(self.cfg.costs, order.side, order.qty, px)
        self.positions[order.instrument.symbol] = Position(
            order.instrument, order.side, order.qty, px, order.stop, order.target,
            order.strategy, candle.ts, entry_cost=cost,
        )
        self._open_costs += cost

    def _close(self, sym: str, raw_price: float, ts: datetime, reason: str, slip: bool) -> None:
        pos = self.positions.pop(sym)
        exit_side = pos.side.opposite
        px = slipped_price(self.cfg.costs, exit_side, raw_price) if slip else raw_price
        exit_cost = leg_costs(self.cfg.costs, exit_side, pos.qty, px)
        gross = (px - pos.entry_price) * pos.qty * pos.side.sign
        costs = pos.entry_cost + exit_cost
        self._open_costs -= pos.entry_cost
        self._realized_net += gross - costs
        self.trades.append(Trade(
            sym, pos.side, pos.qty, pos.entry_price, px, pos.opened_at, ts,
            gross, costs, reason, pos.strategy,
        ))
