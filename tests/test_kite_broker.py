from datetime import datetime, timedelta

import pytest
from fakes import ALL_TOOLS, FakeKite

from nse_trader.config import Config
from nse_trader.engine import Engine
from nse_trader.kite.feed import KiteCandleFeed
from nse_trader.kite.broker import KiteMcpBroker, LiveNotEnabled, tick
from nse_trader.models import Candle, Instrument, Side
from nse_trader.strategies.orb import ORB

CFG = Config()
LIVE_ENV = {"NSE_TRADER_LIVE": "1"}
D = datetime(2026, 10, 26)


def at(h, m):
    return D.replace(hour=h, minute=m)


def bar(h, m, sym="AAA", px=100.0):
    return Candle(sym, at(h, m), px, px + 1, px - 1, px, 1000)


def live_broker(fake):
    return KiteMcpBroker(fake, CFG, live=True, environ=LIVE_ENV)


def enter(b, fake, side=Side.BUY, stop=98.0, target=104.0, qty=10, t=(9, 30)):
    """Place an entry, then deliver the next candle so the broker syncs the fill."""
    b.on_candle(bar(*t))
    b.place_entry(Instrument("AAA"), side, qty, stop, target, "orb")
    b.on_candle(bar(t[0], t[1] + 5))


# --- gates -------------------------------------------------------------
def test_live_requires_env_flag():
    with pytest.raises(LiveNotEnabled):
        KiteMcpBroker(FakeKite(), CFG, live=True, environ={})
    live_broker(FakeKite())  # ok with flag


def test_missing_order_tools_fail_fast_for_live_only():
    read_only = ALL_TOOLS - {"place_order", "cancel_order"}
    with pytest.raises(RuntimeError, match="missing tools"):
        KiteMcpBroker(FakeKite(tools=read_only), CFG, live=True, environ=LIVE_ENV)
    KiteMcpBroker(FakeKite(tools=read_only), CFG, live=False)  # dry mode is fine


def test_dry_mode_never_sends_orders():
    fake = FakeKite({"AAA": 100.0})
    b = KiteMcpBroker(fake, CFG, live=False)
    assert b.place_entry(Instrument("AAA"), Side.BUY, 10, 98, 104, "orb") is not None
    b.close_all()
    assert not fake.placed() and not fake.placed("cancel_order")
    assert b.dry_log[0]["order_type"] == "MARKET" and b.dry_log[0]["tag"] == "nt1"


def test_tick_rounding():
    assert tick(101.237) == 101.25 and tick(99.99) == 100.0


# --- order lifecycle ---------------------------------------------------
def test_entry_attaches_stop_and_target_legs():
    fake = FakeKite({"AAA": 100.0})
    b = live_broker(fake)
    enter(b, fake, stop=98.013, target=104.027)
    pos = b.positions["AAA"]
    assert (pos.qty, pos.entry_price, pos.side) == (10, 100.0, Side.BUY)
    (stop,) = fake.open_orders("SL-M")
    (tgt,) = fake.open_orders("LIMIT")
    assert stop["transaction_type"] == tgt["transaction_type"] == "SELL"
    assert stop["trigger_price"] == 98.0 and tgt["price"] == 104.05
    assert stop["product"] == "MIS" and stop["variety"] == "regular"


def test_short_legs_are_buys():
    fake = FakeKite({"AAA": 100.0})
    b = live_broker(fake)
    enter(b, fake, side=Side.SELL, stop=102.0, target=96.0)
    assert fake.open_orders("SL-M")[0]["transaction_type"] == "BUY"
    assert b.positions["AAA"].side is Side.SELL


def test_target_fill_cancels_stop_and_records_trade():
    fake = FakeKite({"AAA": 100.0})
    b = live_broker(fake)
    enter(b, fake)
    (tgt,) = fake.open_orders("LIMIT")
    fake.fill(tgt["order_id"], 104.0)
    b.on_candle(bar(9, 40))
    assert not b.positions and not fake.open_orders()  # stop leg cancelled
    (t,) = b.trades
    assert t.exit_reason == "target" and t.gross_pnl == pytest.approx(40.0) and t.costs > 0
    assert not b.halted


def test_stop_fill_cancels_target():
    fake = FakeKite({"AAA": 100.0})
    b = live_broker(fake)
    enter(b, fake)
    (stop,) = fake.open_orders("SL-M")
    fake.fill(stop["order_id"], 97.9)
    b.on_candle(bar(9, 40))
    assert b.trades[0].exit_reason == "stop" and b.trades[0].gross_pnl == pytest.approx(-21.0)
    assert not fake.open_orders()


def test_square_off_cancels_legs_and_exits_at_market():
    fake = FakeKite({"AAA": 100.0})
    b = live_broker(fake)
    enter(b, fake)
    fake.ltp["AAA"] = 101.0  # the fake fills market orders at ltp
    b.close_all()
    assert not fake.open_orders()  # both legs cancelled
    b.on_candle(bar(9, 40))  # next candle syncs the filled exit
    (t,) = b.trades
    assert t.exit_reason == "square_off" and t.exit_price == 101.0
    assert fake.net["AAA"] == 0 and not b.positions


def test_rejected_entry_returns_none():
    fake = FakeKite({"AAA": 100.0})
    fake.reject_types = {"MARKET"}
    b = live_broker(fake)
    assert b.place_entry(Instrument("AAA"), Side.BUY, 10, 98, 104, "orb") is None
    assert not b.pending_symbols() and b.events


# --- safety ------------------------------------------------------------
def test_rejected_stop_leg_triggers_emergency_flatten():
    fake = FakeKite({"AAA": 100.0})
    fake.reject_types = {"SL-M"}
    b = live_broker(fake)
    enter(b, fake)
    assert b.halted and not b.positions
    assert fake.net["AAA"] == 0  # position flattened at the broker
    assert any("could not protect" in e for e in b.events)


def test_reconcile_mismatch_flattens_and_halts():
    fake = FakeKite({"AAA": 100.0})
    b = live_broker(fake)
    enter(b, fake)
    assert not b.reconcile() and not b.halted
    fake.net["AAA"] += 5  # something else changed our position
    mismatches = b.reconcile()
    assert mismatches and b.halted
    assert fake.net["AAA"] == 0 and not fake.open_orders()


def test_reconcile_ignores_symbols_we_never_traded():
    fake = FakeKite({"AAA": 100.0})
    fake.net["MANUAL"] = 50  # user's own position in the same account
    b = live_broker(fake)
    enter(b, fake)
    assert not b.reconcile() and not b.halted


def test_dead_exit_leg_triggers_emergency():
    fake = FakeKite({"AAA": 100.0})
    b = live_broker(fake)
    enter(b, fake)
    fake.open_orders("LIMIT")[0]["status"] = "REJECTED"
    b.on_candle(bar(9, 40))
    assert b.halted and fake.net["AAA"] == 0


# --- engine integration ------------------------------------------------
def test_engine_drives_kite_broker_end_to_end():
    fake = FakeKite({"AAA": 102.0})
    broker = live_broker(fake)
    eng = Engine(CFG, [ORB()], broker=broker)
    bars = [Candle("AAA", at(9, 15 + 5 * i), 100, 101, 99, 100, 1000) for i in range(3)]
    bars.append(Candle("AAA", at(9, 30), 100, 102.5, 100, 102, 1000))  # breakout -> entry
    bars.append(Candle("AAA", at(9, 35), 102, 102.2, 101.8, 102, 1000))  # sync: legs placed
    eng.run(bars)
    assert "AAA" in broker.positions
    assert fake.open_orders("SL-M") and fake.open_orders("LIMIT")
    # target = 102 + 2*(102-99) = 108
    assert fake.open_orders("LIMIT")[0]["price"] == 108.0


# --- feed --------------------------------------------------------------
def rows(*times):
    return [{"date": f"2026-10-26T{t}:00+0530", "open": 100, "high": 101, "low": 99,
             "close": 100, "volume": 10} for t in times]


def test_feed_emits_only_completed_candles_once():
    fake = FakeKite()
    fake.candles[5000 + 3] = rows("09:15", "09:20", "09:25")  # 'AAA' -> token 5003
    clock = [at(9, 26)]  # 09:25 candle still forming
    feed = KiteCandleFeed(fake, ["AAA"], now=lambda: clock[0])
    got = feed.poll()
    assert [c.ts.minute for c in got] == [15, 20]
    assert feed.poll() == []  # no duplicates
    clock[0] = at(9, 31)
    assert [c.ts.minute for c in feed.poll()] == [25]


def test_feed_sorts_across_symbols_by_time():
    fake = FakeKite()
    fake.candles[5000 + 3] = rows("09:15", "09:20")
    fake.candles[5000 + 4] = rows("09:15", "09:20")
    feed = KiteCandleFeed(fake, ["AAA", "BBBB"], now=lambda: at(9, 30))
    got = feed.poll()
    assert [(c.ts.minute, c.symbol) for c in got] == [(15, "AAA"), (15, "BBBB"),
                                                      (20, "AAA"), (20, "BBBB")]


# --- fast protection: stop/target the moment the entry fills --------------
class Tick:
    """Deterministic clock; sleeping advances it."""

    def __init__(self):
        self.t = 100.0

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s


class SlowFill(FakeKite):
    """MARKET entries stay OPEN until the n-th get_orders poll, like a real exchange ack."""

    def __init__(self, polls_until_fill, partial=0, **kw):
        super().__init__(**kw)
        self.polls, self.until, self.partial, self.waiting = 0, polls_until_fill, partial, None

    def _t_place_order(self, a):
        if a["order_type"] != "MARKET":
            return super()._t_place_order(a)
        self._n += 1
        oid = str(self._n)
        self.orders[oid] = {**a, "order_id": oid, "status": "OPEN", "average_price": 0.0, "filled_quantity": 0}
        self.waiting = oid
        return {"order_id": oid}

    def _t_get_orders(self, a):
        self.polls += 1
        if self.waiting and self.polls >= self.until:
            if self.until < 10_000:
                self.fill(self.waiting, self.ltp[self.orders[self.waiting]["tradingsymbol"]])
                self.waiting = None
        elif self.waiting and self.partial and self.polls >= 2:
            self.orders[self.waiting].update(filled_quantity=self.partial, average_price=100.0)
        return list(self.orders.values())


def fast(fake, clk=None, **kw):
    clk = clk or Tick()
    b = KiteMcpBroker(fake, CFG, live=True, environ=LIVE_ENV, sleep=clk.sleep, clock=clk.now, **kw)
    b.on_candle(bar(9, 30))
    return b, clk


def test_stop_and_target_are_live_right_after_the_entry_without_waiting_for_a_candle():
    fake = FakeKite({"AAA": 100.0})
    b, _ = fast(fake)
    b.place_entry(Instrument("AAA"), Side.BUY, 10, 98.0, 104.0, "orb")  # note: no on_candle after
    assert "AAA" in b.positions and not b.pending_symbols()
    assert len(fake.open_orders("SL-M")) == 1 and len(fake.open_orders("LIMIT")) == 1
    placed = [a["order_type"] for t, a in fake.calls if t == "place_order"]
    assert placed == ["MARKET", "SL-M", "LIMIT"]  # the stop goes in BEFORE the target


def test_waits_for_a_slow_fill_then_protects():
    fake = SlowFill(polls_until_fill=4, ltp={"AAA": 100.0})
    b, clk = fast(fake)
    b.place_entry(Instrument("AAA"), Side.BUY, 10, 98.0, 104.0, "orb")
    assert fake.polls == 4 and "AAA" in b.positions and fake.open_orders("SL-M")
    # poll 1 was the setup candle's sync; polls 2-4 are fast-protect, with two 100 ms waits between
    # them: about 0.2 s in total, not a candle's worth
    assert clk.t == pytest.approx(100.0 + 2 * 0.1)


def test_records_a_latency_breakdown_in_order():
    fake = FakeKite({"AAA": 100.0})
    clk = Tick()
    orig = fake.call

    def slow_call(tool, args=None):  # each Kite round trip "costs" 80 ms
        clk.sleep(0.08)
        return orig(tool, args)

    fake.call = slow_call
    b, _ = fast(fake, clk)
    b.place_entry(Instrument("AAA"), Side.BUY, 10, 98.0, 104.0, "orb")
    (rec,) = b.latency
    assert rec["symbol"] == "AAA"
    assert 0 < rec["ack_ms"] <= rec["fill_seen_ms"] <= rec["stop_placed_ms"] <= rec["target_placed_ms"]
    # round trips: entry ack (1), fill poll (2), stop (3), target (4), each 80 ms
    assert rec["ack_ms"] == pytest.approx(80, abs=1) and rec["stop_placed_ms"] == pytest.approx(240, abs=2)
    assert rec["target_placed_ms"] == pytest.approx(320, abs=2)


def test_unfilled_entry_is_left_pending_then_protected_on_the_next_sync():
    fake = SlowFill(polls_until_fill=10 ** 6, ltp={"AAA": 100.0})
    b, _ = fast(fake, fill_timeout_s=0.5)
    b.place_entry(Instrument("AAA"), Side.BUY, 10, 98.0, 104.0, "orb")
    assert "AAA" not in b.positions and b.pending_symbols() == {"AAA"}
    assert any("unfilled after" in e for e in b.events) and not fake.open_orders("SL-M")
    fake.fill(fake.waiting, 100.0)  # fills later
    b.on_candle(bar(9, 40))  # the ordinary sync still catches it
    assert "AAA" in b.positions and fake.open_orders("SL-M")


def test_partial_fill_at_timeout_cancels_the_rest_and_protects_only_what_filled():
    fake = SlowFill(polls_until_fill=10 ** 6, partial=4, ltp={"AAA": 100.0})
    b, _ = fast(fake, fill_timeout_s=0.5)
    b.place_entry(Instrument("AAA"), Side.BUY, 10, 98.0, 104.0, "orb")
    assert b.positions["AAA"].qty == 4
    assert fake.open_orders("SL-M")[0]["quantity"] == 4 and fake.open_orders("LIMIT")[0]["quantity"] == 4
    entry = [o for o in fake.orders.values() if o["order_type"] == "MARKET"][0]
    assert entry["status"] == "CANCELLED"  # the unfilled 6 shares are not left working


def test_entry_rejected_while_waiting_is_dropped_cleanly():
    fake = SlowFill(polls_until_fill=10 ** 6, ltp={"AAA": 100.0})
    b, _ = fast(fake)
    orig = fake._t_get_orders

    def reject(a):
        fake.orders[fake.waiting]["status"] = "REJECTED"
        return orig(a)

    fake._t_get_orders = reject
    b.place_entry(Instrument("AAA"), Side.BUY, 10, 98.0, 104.0, "orb")
    assert not b.positions and not b.pending_symbols() and not fake.open_orders()
    assert any("REJECTED" in e for e in b.events)


def test_fast_protect_can_be_turned_off():
    fake = FakeKite({"AAA": 100.0})
    b, _ = fast(fake, fast_protect=False)
    b.place_entry(Instrument("AAA"), Side.BUY, 10, 98.0, 104.0, "orb")
    assert b.pending_symbols() == {"AAA"} and not fake.open_orders("SL-M")  # old behaviour: next sync
    b.on_candle(bar(9, 35))
    assert fake.open_orders("SL-M")


def test_failure_to_protect_after_a_fast_fill_still_flattens_and_halts():
    fake = FakeKite({"AAA": 100.0})
    fake.reject_types = {"SL-M"}
    b, _ = fast(fake)
    b.place_entry(Instrument("AAA"), Side.BUY, 10, 98.0, 104.0, "orb")
    assert b.halted and fake.net["AAA"] == 0 and not b.positions
