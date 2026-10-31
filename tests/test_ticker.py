import asyncio
import json
import struct
import threading
import time
from datetime import datetime, timedelta

import pytest
from fakes import FakeKite

from nse_trader.config import Config
from nse_trader.kite.bars import BarBuilder, TickCandleFeed, bar_start
from nse_trader.kite.broker import KiteMcpBroker
from nse_trader.kite.ticker import KiteTicker, OrderUpdateCache, Tick, divisor, parse_binary, parse_packet
from nse_trader.models import Candle, Instrument, Side

TOKEN = 408065  # INFY: token & 0xff == 1 -> NSE, prices in paise


def quote_pkt(token=TOKEN, ltp=116600, vol=25_000, o=111500, h=116600, l=110700, c=115380):
    return struct.pack(">11i", token, ltp, 12, 113868, vol, 100, 200, o, h, l, c)


def full_pkt(oi=777, bid=116550, ask=116600):
    body = quote_pkt() + struct.pack(">5i", 1_700_000_000, oi, 800, 700, 1_700_000_001)
    depth = b"".join(struct.pack(">iihh", 10 * (i + 1), (bid if i == 0 else bid - 5 * i), 3, 0) for i in range(5))
    depth += b"".join(struct.pack(">iihh", 10 * (i + 1), (ask if i == 0 else ask + 5 * i), 3, 0) for i in range(5))
    return body + depth


def frame(*pkts):
    return struct.pack(">H", len(pkts)) + b"".join(struct.pack(">H", len(p)) + p for p in pkts)


# --- binary protocol -------------------------------------------------------
def test_quote_packet_prices_are_paise_and_fields_line_up():
    t = parse_packet(quote_pkt(), 5.0)
    assert (t.token, t.ltp, t.volume, t.last_qty) == (TOKEN, 1166.0, 25_000, 12)
    assert (t.open, t.high, t.low, t.close, t.avg_price) == (1115.0, 1166.0, 1107.0, 1153.8, 1138.68)
    assert t.received == 5.0 and t.oi == 0


def test_full_packet_adds_oi_and_best_bid_ask():
    pkt = full_pkt()
    assert len(pkt) == 184
    t = parse_packet(pkt)
    assert t.oi == 777 and t.bid == 1165.5 and t.ask == 1166.0


def test_ltp_and_index_packets_give_a_price_only():
    assert parse_packet(struct.pack(">ii", TOKEN, 116600)).ltp == 1166.0
    idx = struct.pack(">7i", 256265, 2_275_320, 2_280_000, 2_260_000, 2_270_000, 2_268_000, 7_320)
    assert len(idx) == 28 and parse_packet(idx).ltp == 22_753.2
    assert parse_packet(b"\x00\x01") is None


def test_currency_segments_use_other_divisors():
    assert divisor(TOKEN) == 100 and divisor(0x0103) == 1e7 and divisor(0x0106) == 1e4


def test_frame_with_several_packets_heartbeat_and_garbage():
    ticks = parse_binary(frame(quote_pkt(), quote_pkt(token=0x0A01, ltp=5000)), 1.0)
    assert [t.ltp for t in ticks] == [1166.0, 50.0]
    assert parse_binary(b"\x00") == [] and parse_binary(b"") == []  # heartbeats
    assert parse_binary(struct.pack(">H", 5) + b"\x00\x2c" + quote_pkt()[:10]) is not None  # truncated: no crash
    assert len(parse_binary(struct.pack(">H", 3) + struct.pack(">H", 44) + quote_pkt())) == 1


# --- order update cache -------------------------------------------------------
def test_order_cache_wait_wakes_on_update_and_times_out_otherwise():
    c = OrderUpdateCache()
    t0 = time.time()
    threading.Timer(0.1, lambda: c.put({"order_id": 9, "status": "COMPLETE"})).start()
    assert c.wait("9", 3)["status"] == "COMPLETE" and time.time() - t0 < 1.5  # did not wait the full 3 s
    t0 = time.time()
    assert c.wait("nope", 0.2) is None and time.time() - t0 >= 0.19


# --- websocket client against a real local server -----------------------------
class LocalServer:
    """behaviour(conn_index, ws, received) runs per connection."""

    def __init__(self, behaviour):
        self.behaviour, self.conns, self.received = behaviour, 0, []
        self.loop = asyncio.new_event_loop()
        self.port, self._ready, self._stop = None, threading.Event(), None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        assert self._ready.wait(5)

    def _run(self):
        asyncio.set_event_loop(self.loop)
        from websockets.asyncio.server import serve

        async def handler(ws):
            idx = self.conns
            self.conns += 1
            await self.behaviour(idx, ws, self.received)

        async def main():
            self._stop = asyncio.Event()
            async with serve(handler, "127.0.0.1", 0) as s:
                self.port = s.sockets[0].getsockname()[1]
                self._ready.set()
                await self._stop.wait()

        self.loop.run_until_complete(main())

    def close(self):
        self.loop.call_soon_threadsafe(self._stop.set)
        self.thread.join(3)


async def read_subscriptions(ws, received, n=2):
    for _ in range(n):
        received.append(json.loads(await asyncio.wait_for(ws.recv(), 5)))


def wait_for(cond, timeout=6.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_ticker_subscribes_and_delivers_ticks_and_order_updates():
    async def behaviour(idx, ws, received):
        await read_subscriptions(ws, received)
        await ws.send(frame(quote_pkt(), quote_pkt(ltp=116700)))
        await ws.send(json.dumps({"type": "order", "data": {"order_id": "42", "status": "COMPLETE"}}))
        await asyncio.sleep(1)

    srv = LocalServer(behaviour)
    got, orders = [], []
    k = KiteTicker(url=f"ws://127.0.0.1:{srv.port}", on_ticks=got.extend, on_order=orders.append)
    k.subscribe([TOKEN], "quote")
    k.start()
    try:
        assert wait_for(lambda: len(got) == 2 and orders)
        assert [t.ltp for t in got] == [1166.0, 1167.0] and orders[0]["order_id"] == "42"
        assert k.orders.get("42")["status"] == "COMPLETE" and k.feed_age() < 5
        assert {"a": "subscribe", "v": [TOKEN]} in srv.received
        assert {"a": "mode", "v": ["quote", [TOKEN]]} in srv.received
    finally:
        k.stop()
        srv.close()


def test_ticker_reconnects_and_resubscribes_after_the_server_drops_it():
    async def behaviour(idx, ws, received):
        await read_subscriptions(ws, received)
        await ws.send(frame(quote_pkt(ltp=100000 + idx)))
        if idx == 0:
            await ws.close()  # server restart
        else:
            await asyncio.sleep(1)

    srv = LocalServer(behaviour)
    got = []
    k = KiteTicker(url=f"ws://127.0.0.1:{srv.port}", on_ticks=got.extend)
    k.subscribe([TOKEN], "full")
    k.start()
    try:
        assert wait_for(lambda: len(got) >= 2)
        assert srv.conns >= 2 and k.reconnects >= 1
        assert [m for m in srv.received if m["a"] == "subscribe"].__len__() >= 2  # subscribed again on the new socket
        assert {"a": "mode", "v": ["full", [TOKEN]]} in srv.received
    finally:
        k.stop()
        srv.close()


def test_a_silent_feed_is_treated_as_dead_and_reconnected():
    async def behaviour(idx, ws, received):
        await read_subscriptions(ws, received)
        await asyncio.sleep(3)  # connected but sends nothing, not even heartbeats

    srv = LocalServer(behaviour)
    k = KiteTicker(url=f"ws://127.0.0.1:{srv.port}", stale_s=0.4)
    k.subscribe([TOKEN])
    k.start()
    try:
        assert wait_for(lambda: srv.conns >= 2, 8)
        assert k.reconnects >= 1
    finally:
        k.stop()
        srv.close()


def test_a_bad_frame_does_not_kill_the_feed():
    async def behaviour(idx, ws, received):
        await read_subscriptions(ws, received)
        await ws.send("this is not json")
        await ws.send(b"\x00\x05garbage")
        await ws.send(frame(quote_pkt()))
        await asyncio.sleep(1)

    srv = LocalServer(behaviour)
    got = []
    k = KiteTicker(url=f"ws://127.0.0.1:{srv.port}", on_ticks=got.extend)
    k.subscribe([TOKEN])
    k.start()
    try:
        assert wait_for(lambda: got)
    finally:
        k.stop()
        srv.close()


def test_subscribe_validates_mode():
    with pytest.raises(ValueError):
        KiteTicker(url="ws://x").subscribe([1], "everything")


# --- ticks -> bars ------------------------------------------------------------
D = datetime(2026, 10, 26)


def at(h, m, s=0):
    return D.replace(hour=h, minute=m, second=s)


def tk(price, vol, token=TOKEN):
    return Tick(token, price, volume=vol)


def test_bar_start_alignment():
    assert bar_start(at(9, 15), 5) == at(9, 15) and bar_start(at(9, 19, 59), 5) == at(9, 15)
    assert bar_start(at(9, 20), 5) == at(9, 20) and bar_start(at(15, 29), 5) == at(15, 25)
    assert bar_start(at(9, 10), 5) == at(9, 15)  # before the open clamps to the first bar


def test_builder_makes_ohlc_and_volume_from_cumulative_ticks():
    b = BarBuilder({TOKEN: "INFY"})
    b.on_ticks([tk(100, 1000)], at(9, 15, 1))
    b.on_ticks([tk(103, 1500), tk(99, 1800)], at(9, 17))
    b.on_ticks([tk(101, 2000)], at(9, 19, 58))
    assert b.drain(at(9, 19, 59)) == []  # bar still open
    b.on_ticks([tk(102, 2300)], at(9, 20, 2))  # first tick of the next bar closes the previous
    (c,) = b.drain(at(9, 20, 3))
    assert (c.symbol, c.ts, c.open, c.high, c.low, c.close) == ("INFY", at(9, 15), 100, 103, 99, 101)
    assert c.volume == 2000 - 1000  # growth across the bar
    b.on_ticks([tk(104, 2600)], at(9, 24))
    (c2,) = b.drain(at(9, 25, 0))  # no further tick needed: the wall clock closes it
    assert c2.ts == at(9, 20) and (c2.open, c2.close) == (102, 104) and c2.volume == 2600 - 2000


def test_builder_ignores_unknown_tokens_and_zero_prices():
    b = BarBuilder({TOKEN: "INFY"})
    b.on_ticks([tk(100, 1, token=999), tk(0, 5)], at(9, 15, 1))
    assert b.drain(at(9, 30)) == []


def test_builder_output_is_time_ordered_across_symbols():
    b = BarBuilder({1: "B", 2: "A"})
    b.on_ticks([tk(10, 1, 1), tk(20, 1, 2)], at(9, 16))
    b.on_ticks([tk(11, 2, 1), tk(21, 2, 2)], at(9, 21))
    assert [(c.ts, c.symbol) for c in b.drain(at(9, 27))] == [(at(9, 15), "A"), (at(9, 15), "B"), (at(9, 20), "A"), (at(9, 20), "B")]


class FakeTicker:
    def __init__(self):
        self.on_ticks, self.subscribed = None, None

    def subscribe(self, tokens, mode):
        self.subscribed = (sorted(tokens), mode)


def test_tick_feed_warms_up_from_history_then_streams_live_bars_without_duplicates():
    fake = FakeKite()
    fake.candles[5003] = [{"date": f"2026-10-26T09:{m:02d}:00+0530", "open": 100, "high": 101, "low": 99,
                           "close": 100, "volume": 500} for m in (15, 20)]  # 'AAA'
    clock = [at(9, 31)]
    ticker = FakeTicker()
    feed = TickCandleFeed(fake, ["AAA"], ticker, now=lambda: clock[0], sleep=lambda s: None)

    warm = feed.poll()
    assert [c.ts.minute for c in warm] == [15, 20]

    feed._start()  # what stream() does on first use: build the bar builder, subscribe to ticks
    assert ticker.subscribed == ([5003], "quote")

    clock[0] = at(9, 21)  # a late tick for a bar the history API already gave us in warm-up
    ticker.on_ticks([Tick(5003, 100.0, volume=900)])
    clock[0] = at(9, 31, 5)  # live ticks inside the 09:30 bar
    ticker.on_ticks([Tick(5003, 100.0, volume=1000)])
    clock[0] = at(9, 33)
    ticker.on_ticks([Tick(5003, 101.0, volume=1400)])

    clock[0] = at(9, 36, 1)  # the 09:30 bar has ended; no further tick was needed to close it
    out = list(feed.stream(until=at(9, 36, 1)))
    assert [c.ts for c in out] == [at(9, 30)]  # the 09:20 bar was NOT re-emitted
    c = out[0]
    # volume = growth of the day's cumulative volume since the last tick BEFORE the bar opened
    # (900 from the late 09:20 tick), so 1400 - 900 = 500: trades between those ticks belong here
    assert (c.open, c.high, c.low, c.close, c.volume) == (100.0, 101.0, 100.0, 101.0, 500.0)

    clock[0] = at(9, 36, 2)  # the clock must move, or waiting for `until` would never end
    assert list(feed.stream(until=at(9, 36, 2))) == []  # and nothing is ever emitted twice


def test_tick_feed_calls_on_tick_every_wakeup_so_the_clock_square_off_still_works():
    clock = [at(15, 10)]
    ticker = FakeTicker()
    feed = TickCandleFeed(FakeKite(), ["AAA"], ticker, now=lambda: clock[0],
                          sleep=lambda s: clock.__setitem__(0, clock[0] + timedelta(seconds=30)))
    seen = []
    list(feed.stream(until=at(15, 16), on_tick=seen.append))
    assert seen[0] == at(15, 10) and any(t >= at(15, 15) for t in seen)


# --- broker uses pushed fills --------------------------------------------------
def test_broker_protects_from_a_pushed_fill_without_any_rest_polling():
    cache = OrderUpdateCache()

    class PushFake(FakeKite):
        def _t_place_order(self, a):
            r = super()._t_place_order(a)
            if a["order_type"] == "MARKET":  # the websocket delivers the fill before we even ask
                cache.put({**self.orders[r["order_id"]]})
            return r

        def _t_get_orders(self, a):
            if self.polls_blocked:
                raise AssertionError("fast-protect must not need a REST poll when the push already arrived")
            return super()._t_get_orders(a)

    fake = PushFake({"AAA": 100.0})
    fake.polls_blocked = False
    b = KiteMcpBroker(fake, Config(), live=True, environ={"NSE_TRADER_LIVE": "1"}, order_updates=cache)
    b.on_candle(Candle("AAA", at(9, 30), 100, 101, 99, 100, 1))
    fake.polls_blocked = True
    b.place_entry(Instrument("AAA"), Side.BUY, 10, 98.0, 104.0, "orb")
    assert "AAA" in b.positions and len(fake.open_orders("SL-M")) == 1 and len(fake.open_orders("LIMIT")) == 1


def test_broker_falls_back_to_rest_when_no_push_arrives():
    cache = OrderUpdateCache()  # websocket silent
    fake = FakeKite({"AAA": 100.0})
    b = KiteMcpBroker(fake, Config(), live=True, environ={"NSE_TRADER_LIVE": "1"}, order_updates=cache)
    b.on_candle(Candle("AAA", at(9, 30), 100, 101, 99, 100, 1))
    b.place_entry(Instrument("AAA"), Side.BUY, 10, 98.0, 104.0, "orb")
    assert "AAA" in b.positions and fake.open_orders("SL-M")
