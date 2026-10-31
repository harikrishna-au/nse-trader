"""Broker that trades through Zerodha's Kite MCP server.

Order flow per trade (all regular-variety MIS orders):
  1. MARKET entry, tagged `nt<id>`.
  2. When the entry is COMPLETE: an SL-M stop and a LIMIT target on the opposite
     side. Kite has no OCO for regular orders, so this class emulates it: when
     one leg completes the other is cancelled.
  3. At square-off: cancel both legs and send a MARKET exit.

Safety rails:
  * `live=True` also requires env NSE_TRADER_LIVE=1, otherwise construction fails.
  * In dry mode no order tool is ever called; intended orders are only logged.
  * Every candle the local view is reconciled against `get_positions`. Any
    mismatch, or a dead stop/target leg, triggers `_emergency`: cancel our open
    orders, flatten broker-side MIS positions, and set `halted`.
"""
from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from ..config import Config
from ..costs import leg_costs
from ..journal import trade_from_dict, trade_to_dict
from .mcp_client import ToolClient, ToolError
from .state import load_state, save_state
from ..models import Candle, Instrument, Order, Position, Side, Trade

log = logging.getLogger("nse_trader.kite")

READ_TOOLS = {"get_orders", "get_positions", "get_ltp", "get_historical_data",
              "search_instruments"}
ORDER_TOOLS = {"place_order", "cancel_order"}
DEAD = {"REJECTED", "CANCELLED"}
TICK = 0.05


class LiveNotEnabled(RuntimeError):
    pass


def tick(price: float) -> float:
    """Round to the NSE equity tick size (Rs 0.05)."""
    return round(round(price / TICK) * TICK, 2)


def as_list(resp: Any, key: str) -> list[dict]:
    """Tool results are a bare list, or a {key: [...]} wrapper when paginated."""
    if isinstance(resp, list):
        return resp
    if isinstance(resp, dict):
        for k in (key, "data", "items"):
            if isinstance(resp.get(k), list):
                return resp[k]
    return []


def order_id_of(resp: Any) -> str:
    if isinstance(resp, dict) and "order_id" in resp:
        return str(resp["order_id"])
    if isinstance(resp, (str, int)) and str(resp).strip():
        return str(resp).strip()
    raise ToolError(f"unexpected place_order response: {resp!r}")


@dataclass
class _Entry:
    order: Order
    order_id: str


@dataclass
class _Legs:
    stop_id: str
    target_id: str


class KiteMcpBroker:
    def __init__(self, tools: ToolClient, cfg: Config, *, live: bool = False,
                 exchange: str = "NSE", product: str = "MIS", environ=os.environ,
                 require_env: str = "NSE_TRADER_LIVE", halt_on_mismatch: bool = True,
                 fast_protect: bool = True, fill_poll_s: float = 0.1, fill_timeout_s: float = 3.0,
                 sleep=time.sleep, clock=time.perf_counter, order_updates=None,
                 state_path: Path | str | None = None, max_sync_failures: int = 5):
        if live and environ.get(require_env) != "1":
            raise LiveNotEnabled(f"live=True requires environment variable {require_env}=1")
        need = READ_TOOLS | (ORDER_TOOLS if live else set())
        missing = need - tools.list_tools()
        if missing:
            raise RuntimeError(f"Kite MCP server is missing tools: {sorted(missing)}. "
                               "The hosted server may exclude order tools; self-host instead.")
        self.tools, self.cfg, self.live = tools, cfg, live
        self.exchange, self.product = exchange, product
        self.halt_on_mismatch = halt_on_mismatch
        # fast_protect: after an entry is sent, watch for the fill and place the stop and target
        # immediately, instead of waiting for the next candle sync (up to a whole bar unprotected).
        self.fast_protect, self.fill_poll_s, self.fill_timeout_s = fast_protect, fill_poll_s, fill_timeout_s
        self._sleep, self._clock = sleep, clock
        # Optional push channel (ticker.OrderUpdateCache): fills are noticed the instant Kite pushes
        # them; REST polling stays as the fallback if the socket is down.
        self.order_updates = order_updates
        self.latency: list[dict] = []  # per-trade timings in ms; see _await_fill
        self._lat: dict[str, dict] = {}
        self.positions: dict[str, Position] = {}
        self.trades: list[Trade] = []
        self.halted = False
        self.events: list[str] = []
        self.dry_log: list[dict] = []
        self._entries: dict[str, _Entry] = {}  # by order_id
        self._legs: dict[str, _Legs] = {}  # by symbol
        self._squareoffs: dict[str, str] = {}  # symbol -> order_id
        self._traded: set[str] = set()
        self._next_id = 1
        self._now = datetime.min
        self._day: date | None = None
        self.state_path = Path(state_path) if state_path else None
        self.max_sync_failures, self._sync_failures = max_sync_failures, 0
        self._last_sync: datetime | None = None

    # ------------------------------------------------------------------
    # Broker interface
    # ------------------------------------------------------------------
    def on_candle(self, candle: Candle) -> None:
        self._now = candle.ts
        self._day = candle.ts.date()
        if not self.live or candle.ts == self._last_sync or self.halted:
            return
        self._last_sync = candle.ts
        if self._safe_sync():
            self.reconcile()

    def place_entry(self, instrument: Instrument, side: Side, qty: int,
                    stop: float, target: float, strategy: str) -> Order | None:
        order = Order(self._next_id, instrument, side, qty, stop, target, strategy)
        self._next_id += 1
        params = self._params(instrument.symbol, side, qty, "MARKET", tag=f"nt{order.id}")
        if not self.live:
            self._dry("entry", params, stop=stop, target=target, strategy=strategy)
            return order
        t0 = self._clock()
        try:
            oid = order_id_of(self.tools.call("place_order", params))
        except ToolError as e:
            self._event(f"entry rejected for {instrument.symbol}: {e}")
            return None
        self._entries[oid] = _Entry(order, oid)
        self._traded.add(instrument.symbol)
        self._lat[oid] = {"symbol": instrument.symbol, "t0": t0, "ack_ms": (self._clock() - t0) * 1000}
        self._save()  # BEFORE watching for the fill: a crash from here on is recoverable
        if self.fast_protect:
            self._await_fill(oid)
        return order

    def _ms(self, oid: str) -> float:
        return (self._clock() - self._lat[oid]["t0"]) * 1000

    def _await_fill(self, oid: str) -> None:
        """Poll briefly for the entry's fill and protect it the moment it lands. If it has not
        filled when the timeout expires: protect any PARTIAL fill (cancelling the rest), else
        leave it to the next sync."""
        ent = self._entries[oid]
        deadline = self._clock() + self.fill_timeout_s
        last: dict | None = None
        while True:
            pushed = self.order_updates.get(oid) if self.order_updates is not None else None
            if pushed and pushed.get("status") in ("COMPLETE", *DEAD):
                last = pushed  # no REST round trip needed
            else:
                try:
                    orders = as_list(self.tools.call("get_orders"), "orders")
                    last = next((o for o in orders if str(o.get("order_id")) == oid), last)
                except ToolError as e:
                    log.info("fast-protect poll failed: %s", e)
            status = (last or {}).get("status")
            if status == "COMPLETE":
                break
            if status in DEAD:
                del self._entries[oid]
                self._event(f"entry {oid} {status}: {(last or {}).get('status_message')}")
                return
            if self._clock() >= deadline:
                if last and int(last.get("filled_quantity", 0) or 0) > 0:
                    self._cancel(oid)  # stop the remainder; protect only what actually filled
                    self._event(f"entry {oid} partially filled ({last['filled_quantity']}); remainder cancelled")
                    break
                self._event(f"entry {oid} unfilled after {self.fill_timeout_s:g}s; will protect on next sync")
                return
            self._sleep(self.fill_poll_s)
        del self._entries[oid]
        self._lat[oid]["fill_seen_ms"] = self._ms(oid)
        self._on_entry_filled(ent, last)

    def pending_symbols(self) -> set[str]:
        return {e.order.instrument.symbol for e in self._entries.values()}

    def close_all(self) -> None:
        if not self.live:
            self._dry("close_all", {"positions": sorted(self.positions)})
            return
        self._safe_sync()
        for oid, ent in list(self._entries.items()):
            self._cancel(oid)
            del self._entries[oid]
        for sym, pos in list(self.positions.items()):
            self._cancel_legs(sym)
            params = self._params(sym, pos.side.opposite, pos.qty, "MARKET", tag="ntsq")
            try:
                self._squareoffs[sym] = order_id_of(self.tools.call("place_order", params))
            except ToolError as e:
                self._emergency(f"square-off order failed for {sym}: {e}")
                return
        self._save()

    def day_pnl(self) -> float:
        if not self.live:
            return 0.0
        try:
            day = self._day_positions()
        except ToolError:
            return 0.0
        pnl = sum(float(p.get("pnl", 0.0)) for p in day if p.get("tradingsymbol") in self._traded)
        # Kite's pnl excludes charges; subtract our estimate so risk limits are conservative.
        costs = sum(t.costs for t in self.trades if t.opened_at.date() == self._now.date())
        costs += sum(p.entry_cost for p in self.positions.values())
        return pnl - costs

    def equity(self) -> float:
        return self.cfg.risk.starting_capital + self.day_pnl()

    def reset_day(self) -> None:
        self._entries.clear()
        self._traded.clear()
        self._squareoffs.clear()
        self._save()

    # ------------------------------------------------------------------
    # State sync
    # ------------------------------------------------------------------
    def _sync(self) -> None:
        orders = {str(o.get("order_id")): o
                  for o in as_list(self.tools.call("get_orders"), "orders")}

        for oid, ent in list(self._entries.items()):
            o = orders.get(oid)
            if o is None:
                continue
            status = o.get("status")
            if status == "COMPLETE":
                del self._entries[oid]
                self._on_entry_filled(ent, o, known=orders)
            elif status in DEAD:
                del self._entries[oid]
                self._event(f"entry {oid} {status}: {o.get('status_message')}")
                self._save()

        for sym, legs in list(self._legs.items()):
            stop_o, tgt_o = orders.get(legs.stop_id, {}), orders.get(legs.target_id, {})
            if stop_o.get("status") == "COMPLETE":
                self._cancel(legs.target_id)
                self._close_position(sym, float(stop_o["average_price"]), "stop")
            elif tgt_o.get("status") == "COMPLETE":
                self._cancel(legs.stop_id)
                self._close_position(sym, float(tgt_o["average_price"]), "target")
            elif stop_o.get("status") in DEAD or tgt_o.get("status") in DEAD:
                self._emergency(f"exit leg for {sym} is dead "
                                f"(stop={stop_o.get('status')}, target={tgt_o.get('status')})")
                return

        for sym, oid in list(self._squareoffs.items()):
            o = orders.get(oid, {})
            if o.get("status") == "COMPLETE":
                self._close_position(sym, float(o["average_price"]), "square_off")
                del self._squareoffs[sym]
            elif o.get("status") in DEAD:
                self._emergency(f"square-off order for {sym} {o.get('status')}")
                return

    def _on_entry_filled(self, ent: _Entry, o: dict, known: dict | None = None) -> None:
        """Record the fill and protect it. `known` = today's orders by id: when we re-run this after a
        restart, a stop or target that was already placed (found by its tag) is REUSED, never placed again:
        two stops on one position could open a reverse position when the first one triggers."""
        order = ent.order
        sym = order.instrument.symbol
        price, qty = float(o["average_price"]), int(o["filled_quantity"])
        cost = leg_costs(self.cfg.costs, order.side, qty, price)
        self.positions[sym] = Position(order.instrument, order.side, qty, price, order.stop,
                                       order.target, order.strategy, self._now, entry_cost=cost)
        exit_side = order.side.opposite
        lat = self._lat.get(ent.order_id)

        def existing(tag: str) -> str | None:
            for x in (known or {}).values():
                if x.get("tag") == tag and x.get("status") not in DEAD:
                    return str(x["order_id"])
            return None

        try:
            stop_id = existing(f"nt{order.id}s") or order_id_of(self.tools.call("place_order", self._params(
                sym, exit_side, qty, "SL-M", trigger=tick(order.stop), tag=f"nt{order.id}s")))
            if lat:
                lat["stop_placed_ms"] = self._ms(ent.order_id)  # time from entry send to stop live
            tgt_id = existing(f"nt{order.id}t") or order_id_of(self.tools.call("place_order", self._params(
                sym, exit_side, qty, "LIMIT", price=tick(order.target), tag=f"nt{order.id}t")))
            if lat:
                lat["target_placed_ms"] = self._ms(ent.order_id)
        except ToolError as e:
            self._emergency(f"could not protect {sym} after fill: {e}")
            return
        finally:
            if lat:
                self.latency.append({k: (round(v, 1) if isinstance(v, float) else v)
                                     for k, v in lat.items() if k != "t0"})
        self._legs[sym] = _Legs(stop_id, tgt_id)
        self._save()

    def _close_position(self, sym: str, exit_price: float, reason: str) -> None:
        pos = self.positions.pop(sym)
        self._legs.pop(sym, None)
        exit_cost = leg_costs(self.cfg.costs, pos.side.opposite, pos.qty, exit_price)
        gross = (exit_price - pos.entry_price) * pos.qty * pos.side.sign
        self.trades.append(Trade(sym, pos.side, pos.qty, pos.entry_price, exit_price,
                                 pos.opened_at, self._now, gross, pos.entry_cost + exit_cost,
                                 reason, pos.strategy))
        self._save()

    # ------------------------------------------------------------------
    # Reconciliation and emergency stop
    # ------------------------------------------------------------------
    def broker_net_qty(self) -> dict[str, int]:
        """Signed MIS quantity per symbol that this system has traded today."""
        out: dict[str, int] = {}
        for p in self._day_positions():
            sym = p.get("tradingsymbol")
            if sym in self._traded and p.get("product", self.product) == self.product:
                out[sym] = out.get(sym, 0) + int(p.get("quantity", 0))
        return out

    def reconcile(self) -> list[str]:
        """Compare local and exchange positions. Returns mismatch descriptions
        (empty = in sync). A mismatch flattens everything and halts."""
        try:
            remote = self.broker_net_qty()
        except ToolError as e:
            self._event(f"reconcile skipped, get_positions failed: {e}")
            return []
        skip = self.pending_symbols() | set(self._squareoffs)
        mismatches = []
        for sym in self._traded - skip:
            local = self.positions[sym].qty * self.positions[sym].side.sign if sym in self.positions else 0
            if remote.get(sym, 0) != local:
                mismatches.append(f"{sym}: local {local} vs broker {remote.get(sym, 0)}")
        if mismatches:
            msg = "position mismatch: " + "; ".join(mismatches)
            if self.halt_on_mismatch:
                self._emergency(msg)
            else:
                self._event(msg)
        return mismatches

    def _emergency(self, reason: str) -> None:
        self._event(f"EMERGENCY: {reason}")
        self.halted = True
        try:
            for o in as_list(self.tools.call("get_orders"), "orders"):
                if str(o.get("tag", "")).startswith("nt") and o.get("status") in (
                        "OPEN", "TRIGGER PENDING", "AMO REQ RECEIVED"):
                    self._cancel(str(o["order_id"]))
            for p in self._day_positions():
                qty = int(p.get("quantity", 0))
                if p.get("tradingsymbol") in self._traded and qty != 0:
                    side = Side.SELL if qty > 0 else Side.BUY
                    self.tools.call("place_order", self._params(
                        p["tradingsymbol"], side, abs(qty), "MARKET", tag="ntem"))
        except ToolError as e:
            self._event(f"EMERGENCY flatten failed, CLOSE POSITIONS MANUALLY: {e}")
        self._entries.clear()
        self._legs.clear()
        self._squareoffs.clear()
        self.positions.clear()  # broker side was flattened; local view must not carry on
        self._save()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _day_positions(self) -> list[dict]:
        resp = self.tools.call("get_positions")
        return as_list(resp.get("day") if isinstance(resp, dict) and "day" in resp else resp, "day")

    def _params(self, symbol: str, side: Side, qty: int, order_type: str, *,
                price: float | None = None, trigger: float | None = None,
                tag: str = "") -> dict[str, Any]:
        p: dict[str, Any] = {
            "variety": "regular", "exchange": self.exchange, "tradingsymbol": symbol,
            "transaction_type": side.value, "quantity": qty, "product": self.product,
            "order_type": order_type, "validity": "DAY", "tag": tag[:20],
        }
        if price is not None:
            p["price"] = price
        if trigger is not None:
            p["trigger_price"] = trigger
        return p

    def _cancel(self, order_id: str) -> None:
        try:
            self.tools.call("cancel_order", {"variety": "regular", "order_id": order_id})
        except ToolError as e:  # already filled or cancelled is fine
            log.info("cancel %s: %s", order_id, e)

    def _cancel_legs(self, sym: str) -> None:
        legs = self._legs.pop(sym, None)
        if legs:
            self._cancel(legs.stop_id)
            self._cancel(legs.target_id)

    def _dry(self, kind: str, params: dict, **extra) -> None:
        rec = {"kind": kind, "at": self._now, **params, **extra}
        self.dry_log.append(rec)
        log.info("DRY %s", rec)

    # ------------------------------------------------------------------
    # Crash safety: persist, recover, tolerate a failing API
    # ------------------------------------------------------------------
    def _safe_sync(self) -> bool:
        """_sync that survives an API outage. Repeated failure stops NEW entries (positions keep their
        exchange-side stops); it never crashes the run."""
        try:
            self._sync()
            self._sync_failures = 0
            return True
        except ToolError as e:
            self._sync_failures += 1
            self._event(f"sync failed ({self._sync_failures}/{self.max_sync_failures}): {e}")
            if self._sync_failures >= self.max_sync_failures and not self.halted:
                self.halted = True
                self._event("EMERGENCY: cannot reach the broker; no new entries. Open positions rely on "
                            "their exchange-side stops. CHECK THE KITE APP NOW.")
                self._save()
            return False

    def snapshot(self) -> dict:
        return {
            "version": 1, "date": str(self._day or date.today()), "halted": self.halted,
            "next_id": self._next_id, "traded": sorted(self._traded),
            "positions": {s: {"side": p.side.value, "qty": p.qty, "entry_price": p.entry_price,
                              "stop": p.stop, "target": p.target, "strategy": p.strategy,
                              "opened_at": p.opened_at.isoformat(), "entry_cost": p.entry_cost}
                          for s, p in self.positions.items()},
            "legs": {s: {"stop_id": l.stop_id, "target_id": l.target_id} for s, l in self._legs.items()},
            "entries": {oid: {"id": e.order.id, "symbol": e.order.instrument.symbol, "side": e.order.side.value,
                              "qty": e.order.qty, "stop": e.order.stop, "target": e.order.target,
                              "strategy": e.order.strategy} for oid, e in self._entries.items()},
            "squareoffs": dict(self._squareoffs),
            "trades": [trade_to_dict(t) for t in self.trades],
        }

    def _save(self) -> None:
        if self.live and self.state_path is not None:
            try:
                save_state(self.state_path, self.snapshot())
            except OSError as e:  # a full disk must not stop us from protecting positions
                log.error("could not save state: %s", e)

    def _restore(self, st: dict) -> None:
        for s, p in st.get("positions", {}).items():
            self.positions[s] = Position(Instrument(s, self.exchange), Side(p["side"]), p["qty"], p["entry_price"],
                                         p["stop"], p["target"], p["strategy"],
                                         datetime.fromisoformat(p["opened_at"]), p.get("entry_cost", 0.0))
        self._legs = {s: _Legs(l["stop_id"], l["target_id"]) for s, l in st.get("legs", {}).items()}
        for oid, e in st.get("entries", {}).items():
            order = Order(e["id"], Instrument(e["symbol"], self.exchange), Side(e["side"]), e["qty"],
                          e["stop"], e["target"], e["strategy"])
            self._entries[oid] = _Entry(order, oid)
        self._squareoffs = dict(st.get("squareoffs", {}))
        self._traded |= set(st.get("traded", []))
        self.trades = [trade_from_dict(t) for t in st.get("trades", [])]
        self._next_id = max(self._next_id, int(st.get("next_id", 1)))
        self.halted = bool(st.get("halted", False))

    def recover(self, today: date) -> list[str]:
        """Call once at start-up in live mode, before trading. Rebuilds state saved by an earlier run
        today, settles whatever happened while we were down, then checks everything against what Kite says
        is really open. Anything unexplained (a position we have no record of, a mismatch) is FLATTENED and
        trading halts. Returns notes for the operator."""
        notes: list[str] = []
        if not self.live:
            return notes
        self._day = today
        st = load_state(self.state_path) if self.state_path else None
        if st and st.get("date") == str(today) and st.get("version") == 1:
            self._restore(st)
            notes.append(f"resumed saved state: {len(self.positions)} position(s), {len(self._entries)} pending entr(ies)")
        elif st:
            notes.append(f"ignored saved state from {st.get('date')} (not today)")
        try:
            orders = as_list(self.tools.call("get_orders"), "orders")
        except ToolError as e:
            self.halted = True  # cannot verify anything: do not trade on a guess
            notes.append(f"could not read orders from the broker ({e}); trading halted until you check the Kite app")
            self._event(notes[-1])
            return notes
        for o in orders:  # anything we placed today, even if our own record of it is gone
            m = re.match(r"nt(\d+)", str(o.get("tag", "")))
            if m:
                self._traded.add(o.get("tradingsymbol", ""))
                self._next_id = max(self._next_id, int(m.group(1)) + 1)
        self._traded.discard("")
        if self._safe_sync():
            mismatches = self.reconcile()
            if mismatches:
                notes.append("unexplained position(s) flattened: " + "; ".join(mismatches))
        if self.positions:
            notes.append(f"{len(self.positions)} open position(s) under management: " + ", ".join(sorted(self.positions)))
        self._save()
        return notes

    def _event(self, msg: str) -> None:
        self.events.append(msg)
        log.warning(msg)
