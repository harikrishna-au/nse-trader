import json
import os
import stat
from datetime import date, datetime

import pytest
from fakes import FakeKite

from nse_trader.config import Config
from nse_trader.kite.broker import KiteMcpBroker
from nse_trader.kite.mcp_client import ToolError
from nse_trader.kite.state import load_state, save_state
from nse_trader.models import Candle, Instrument, Side

LIVE = {"NSE_TRADER_LIVE": "1"}
TODAY = date(2026, 10, 26)
CFG = Config()


def bar(h, m, px=100.0):
    return Candle("AAA", datetime(2026, 10, 26, h, m), px, px + 1, px - 1, px, 1000)


def broker(fake, state, **kw):
    return KiteMcpBroker(fake, CFG, live=True, environ=LIVE, state_path=state, sleep=lambda s: None, **kw)


def open_position(fake, state, **kw):
    """A broker that opened and fully protected a position, as it would have before the crash."""
    b = broker(fake, state, **kw)
    b.on_candle(bar(9, 30))
    b.place_entry(Instrument("AAA"), Side.BUY, 10, 98.0, 104.0, "orb")
    return b


# --- the state file --------------------------------------------------------------------------
def test_state_is_written_atomically_owner_only_and_leaves_no_temp_file(tmp_path):
    p = tmp_path / "s" / "state.json"
    save_state(p, {"a": 1})
    assert load_state(p) == {"a": 1} and oct(stat.S_IMODE(os.stat(p).st_mode)) == "0o600"
    assert [f.name for f in p.parent.iterdir()] == ["state.json"]  # no .tmp left behind
    save_state(p, {"a": 2})
    assert load_state(p) == {"a": 2}


def test_a_damaged_state_file_reads_as_missing_instead_of_crashing_startup(tmp_path):
    p = tmp_path / "state.json"
    p.write_text('{"half written')
    assert load_state(p) is None and load_state(tmp_path / "nope.json") is None
    p.write_text("[1, 2]")
    assert load_state(p) is None


def test_state_is_saved_after_every_important_step(tmp_path):
    st = tmp_path / "state.json"
    fake = FakeKite({"AAA": 100.0})
    b = broker(fake, st, fast_protect=False)
    b.on_candle(bar(9, 30))
    b.place_entry(Instrument("AAA"), Side.BUY, 10, 98.0, 104.0, "orb")
    assert load_state(st)["entries"] and not load_state(st)["positions"]  # entry recorded BEFORE the fill is seen
    b.on_candle(bar(9, 35))  # the sync sees the fill and protects it
    s = load_state(st)
    assert s["positions"]["AAA"]["qty"] == 10 and s["legs"]["AAA"] and not s["entries"]
    b.close_all()
    b.on_candle(bar(9, 40))
    assert not load_state(st)["positions"] and len(load_state(st)["trades"]) == 1


def test_dry_mode_never_touches_the_state_file(tmp_path):
    st = tmp_path / "state.json"
    b = KiteMcpBroker(FakeKite({"AAA": 100.0}), CFG, live=False, state_path=st)
    b.place_entry(Instrument("AAA"), Side.BUY, 10, 98, 104, "orb")
    assert not st.exists() and b.recover(TODAY) == []


# --- restart scenarios --------------------------------------------------------------------------
def test_restart_resumes_a_protected_position_without_placing_any_new_orders(tmp_path):
    st, fake = tmp_path / "state.json", FakeKite({"AAA": 100.0})
    open_position(fake, st)  # ... and then the process dies
    placed_before = len(fake.placed())
    b2 = broker(fake, st)  # a brand new process
    notes = b2.recover(TODAY)
    assert "AAA" in b2.positions and b2.positions["AAA"].qty == 10 and not b2.halted
    assert len(fake.placed()) == placed_before  # nothing duplicated: exactly one stop and one target exist
    assert len(fake.open_orders("SL-M")) == 1 and len(fake.open_orders("LIMIT")) == 1
    assert any("resumed" in n for n in notes) and any("AAA" in n for n in notes)


def test_a_resumed_position_still_exits_normally_afterwards(tmp_path):
    st, fake = tmp_path / "state.json", FakeKite({"AAA": 100.0})
    open_position(fake, st)
    b2 = broker(fake, st)
    b2.recover(TODAY)
    (tgt,) = fake.open_orders("LIMIT")
    fake.fill(tgt["order_id"], 104.0)
    b2.on_candle(bar(9, 45))
    assert not b2.positions and b2.trades[-1].exit_reason == "target" and not fake.open_orders()


def test_an_exit_that_happened_while_the_program_was_down_is_booked_on_restart(tmp_path):
    st, fake = tmp_path / "state.json", FakeKite({"AAA": 100.0})
    open_position(fake, st)
    (stop,) = fake.open_orders("SL-M")
    fake.fill(stop["order_id"], 97.9)  # the stop triggered at the exchange while we were offline
    b2 = broker(fake, st)
    b2.recover(TODAY)
    assert not b2.positions and [t.exit_reason for t in b2.trades] == ["stop"]
    assert not fake.open_orders() and not b2.halted  # the orphaned target was cancelled


def test_crash_between_the_fill_and_the_protective_orders_is_repaired(tmp_path):
    st, fake = tmp_path / "state.json", FakeKite({"AAA": 100.0})
    b = broker(fake, st, fast_protect=False)  # the state says: entry pending, nothing protected yet
    b.on_candle(bar(9, 30))
    b.place_entry(Instrument("AAA"), Side.BUY, 10, 98.0, 104.0, "orb")  # the fake fills it at once
    assert not fake.open_orders("SL-M")  # ... and we die right here, unprotected
    b2 = broker(fake, st)
    b2.recover(TODAY)
    assert len(fake.open_orders("SL-M")) == 1 and len(fake.open_orders("LIMIT")) == 1  # protected on restart
    assert "AAA" in b2.positions and not b2.halted


def test_crash_after_the_stop_but_before_the_target_never_creates_a_second_stop(tmp_path):
    """Two stops on one position is the dangerous case: when the first fires, the second opens a reverse position."""
    st, fake = tmp_path / "state.json", FakeKite({"AAA": 100.0})
    b = broker(fake, st, fast_protect=False)
    b.on_candle(bar(9, 30))
    b.place_entry(Instrument("AAA"), Side.BUY, 10, 98.0, 104.0, "orb")
    entry_tag = [a["tag"] for t, a in fake.calls if t == "place_order"][0]
    # the protective stop was sent just before the crash, the target was not
    fake.call("place_order", {"variety": "regular", "exchange": "NSE", "tradingsymbol": "AAA",
                              "transaction_type": "SELL", "quantity": 10, "product": "MIS",
                              "order_type": "SL-M", "trigger_price": 98.0, "validity": "DAY",
                              "tag": entry_tag + "s"})
    b2 = broker(fake, st)
    b2.recover(TODAY)
    assert len(fake.open_orders("SL-M")) == 1  # the existing stop was reused
    assert len(fake.open_orders("LIMIT")) == 1  # only the missing target was added
    assert b2._legs["AAA"].stop_id in {o["order_id"] for o in fake.open_orders("SL-M")}


def test_a_position_with_no_record_is_flattened_not_adopted(tmp_path):
    fake = FakeKite({"AAA": 100.0})
    b = open_position(fake, tmp_path / "old.json")  # the position exists at the broker...
    b2 = broker(fake, tmp_path / "missing.json")  # ...but this run has lost every record of it
    notes = b2.recover(TODAY)
    assert b2.halted and fake.net["AAA"] == 0 and not fake.open_orders()
    assert any("flattened" in n for n in notes)


def test_state_from_a_previous_day_is_ignored(tmp_path):
    st, fake = tmp_path / "state.json", FakeKite({"AAA": 100.0})
    save_state(st, {"version": 1, "date": "2026-10-23", "positions": {"AAA": {"side": "BUY", "qty": 5,
                    "entry_price": 1, "stop": 0.5, "target": 2, "strategy": "x", "opened_at": "2026-10-23T10:00:00",
                    "entry_cost": 0}}, "legs": {}, "entries": {}, "traded": ["AAA"], "trades": [], "next_id": 99})
    b = broker(fake, st)
    notes = b.recover(TODAY)
    assert not b.positions and any("ignored saved state" in n for n in notes)


def test_a_corrupt_state_file_still_flattens_anything_unexplained(tmp_path):
    fake = FakeKite({"AAA": 100.0})
    open_position(fake, tmp_path / "old.json")
    bad = tmp_path / "state.json"
    bad.write_text('{"version": 1, "date": "2026-10-26", "positions": {')
    b = broker(fake, bad)
    b.recover(TODAY)
    assert b.halted and fake.net["AAA"] == 0


def test_cannot_read_orders_means_no_trading_on_a_guess(tmp_path):
    class Down(FakeKite):
        def _t_get_orders(self, a):
            raise ToolError("get_orders: MCP error -32603")

    b = broker(Down({"AAA": 100.0}), tmp_path / "state.json")
    notes = b.recover(TODAY)
    assert b.halted and any("could not read orders" in n for n in notes)


def test_new_order_tags_never_collide_with_tags_already_used_today(tmp_path):
    fake = FakeKite({"AAA": 100.0})
    open_position(fake, tmp_path / "state.json")
    b2 = broker(fake, tmp_path / "state.json")
    b2.recover(TODAY)
    b2.on_candle(bar(9, 50))
    b2.close_all()
    fake.net["AAA"] = 0
    b2.positions.clear()
    b2.place_entry(Instrument("AAA"), Side.BUY, 5, 98.0, 104.0, "orb")
    tags = [a["tag"] for t, a in fake.calls if t == "place_order" and a["order_type"] == "MARKET"]
    assert len(tags) == len(set(tags)) and tags[-1] != tags[0]


def test_halted_flag_survives_a_restart(tmp_path):
    st, fake = tmp_path / "state.json", FakeKite({"AAA": 100.0})
    b = broker(fake, st)
    b.on_candle(bar(9, 30))
    b._emergency("test")
    assert b.halted
    b2 = broker(fake, st)
    b2.recover(TODAY)
    assert b2.halted  # a restart must not quietly re-enable trading after an emergency


# --- API outage tolerance ---------------------------------------------------------------------------
def test_repeated_sync_failures_stop_new_entries_but_never_crash_the_run(tmp_path):
    class Flaky(FakeKite):
        broken = False

        def _t_get_orders(self, a):
            if self.broken:
                raise ToolError("get_orders: MCP error -32603")
            return super()._t_get_orders(a)

    fake = Flaky({"AAA": 100.0})
    b = broker(fake, tmp_path / "state.json", max_sync_failures=3)
    b.on_candle(bar(9, 30))
    fake.broken = True
    for i in range(1, 4):
        b.on_candle(bar(9, 30 + 5 * i))  # must not raise
    assert b.halted and any("cannot reach the broker" in e for e in b.events)
    assert len([e for e in b.events if e.startswith("sync failed")]) == 3


def test_one_blip_does_not_halt_and_the_counter_resets_on_success(tmp_path):
    class Blip(FakeKite):
        fail_next = 0

        def _t_get_orders(self, a):
            if self.fail_next > 0:
                self.fail_next -= 1
                raise ToolError("get_orders: timeout")
            return super()._t_get_orders(a)

    fake = Blip({"AAA": 100.0})
    b = broker(fake, tmp_path / "state.json", max_sync_failures=3)
    b.on_candle(bar(9, 30))
    for k in range(5):
        fake.fail_next = 2  # two failures, then a success: never reaches the limit of 3 in a row
        for j in range(3):
            b.on_candle(bar(10 + k, 5 * j))
        assert b._sync_failures == 0  # the success reset the counter
    assert not b.halted
