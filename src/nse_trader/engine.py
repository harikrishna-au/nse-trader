"""Candle-driven engine. The same loop serves backtests and paper trading;
a live feed only needs to yield candles in time order."""
from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime
from typing import Iterable

from .config import Config
from .models import Candle, Instrument, Trade
from .brokers.base import Broker
from .brokers.paper import PaperBroker
from .risk import RiskManager
from .strategies.base import Strategy


class Engine:
    def __init__(self, cfg: Config, strategies: list[Strategy], broker: Broker | None = None):
        self.cfg = cfg
        self.strategies = strategies
        self.broker: Broker = broker or PaperBroker(cfg)
        self.risk = RiskManager(cfg.risk)
        self.rejections: list[tuple[str, str]] = []
        self._history: dict[str, list[Candle]] = defaultdict(list)
        self._day: date | None = None
        self._squared = False
        self.tradable: set[str] | None = None  # None = every symbol; else observe-only for the rest
        self.entries_blocked = False  # set by the stale-data watchdog: manage what is open, open nothing new
        self.halt_reason = ""
        self.forced_closes = 0  # positions closed by force because a data gap blocked square-off

    def run(self, candles: Iterable[Candle]) -> list[Trade]:
        for candle in candles:
            self._step(candle)
        return self.broker.trades

    def warmup(self, candles: Iterable[Candle]) -> None:
        """Replay already-completed candles so strategies have today's history
        (and consume any signals that are now stale) without placing orders."""
        for candle in candles:
            self._step(candle, trade=False)

    def _step(self, candle: Candle, trade: bool = True) -> None:
        if candle.ts.date() != self._day:
            self._new_day(candle.ts.date())

        observe_only = self.tradable is not None and candle.symbol not in self.tradable
        if trade and not observe_only:
            self.broker.on_candle(candle)
        self._history[candle.symbol].append(candle)
        now = candle.ts
        for strat in self.strategies:  # indicators see every candle, tradable or not
            strat.update(candle, self._history[candle.symbol])
        if not trade:
            for strat in self.strategies:  # consume stale signals without acting on them
                strat.on_candle(candle, self._history[candle.symbol])
            return
        if observe_only:
            return

        if self.broker.halted:
            self.risk.halted = True
        if self.risk.check_daily_loss(self.broker.day_pnl()) and not self._squared:
            self.broker.close_all()
            self._squared = True
        if now.time() >= self.cfg.risk.square_off:
            if not self._squared:
                self.broker.close_all()
                self._squared = True
            return
        if self.risk.halted or self.entries_blocked:
            return

        for strat in self.strategies:
            signal = strat.on_candle(candle, self._history[candle.symbol])
            if signal is None:
                continue
            qty, why = self.risk.size(
                signal, candle.close, now, self.broker.positions, self.broker.equity()
            )
            # Pending entries count toward open positions so we can't overshoot.
            pending = self.broker.pending_symbols()
            if qty and signal.symbol in pending:
                qty, why = 0, "entry already pending"
            if qty and len(self.broker.positions) + len(pending) >= self.cfg.risk.max_open_positions:
                qty, why = 0, "max open positions (incl. pending)"
            if qty == 0:
                self.rejections.append((signal.symbol, why))
                continue
            self.broker.place_entry(Instrument(signal.symbol), signal.side, qty,
                                    signal.stop, signal.target, signal.strategy)

    def halt(self, reason: str) -> None:
        """Flatten everything and take no further entries today (e.g. the data feed died)."""
        self.halt_reason = reason
        self.risk.halted = True
        if not self._squared:
            self.broker.close_all()
            self._squared = True

    def tick(self, now: datetime) -> None:
        """Wall-clock square-off, independent of candles (see KiteCandleFeed.stream)."""
        if (self._day is not None and now.date() == self._day and not self._squared
                and now.time() >= self.cfg.risk.square_off):
            self.broker.close_all()
            self._squared = True

    def settle(self) -> None:
        """Call after the last candle of a backtest so a final-day position isn't left open."""
        self._close_leftovers()

    def _close_leftovers(self) -> None:
        if not self.broker.positions:
            return
        force = getattr(self.broker, "force_close_all", None)
        if force is None:  # a real broker: this means square-off failed, which must be loud
            raise AssertionError("positions carried overnight")
        self.forced_closes += force()

    def _new_day(self, day: date) -> None:
        self._close_leftovers()
        self._day = day
        self._squared = False
        self._history.clear()
        self.broker.reset_day()
        self.risk.reset_day()
        for s in self.strategies:
            s.reset_day()
