"""Kite WebSocket client: live ticks and order updates.

Protocol (Kite Connect v3, documented): connect to wss://ws.kite.trade?api_key=..&access_token=..;
send JSON {"a":"subscribe","v":[tokens]} and {"a":"mode","v":["quote",[tokens]]}. Binary frames:
2-byte packet count, then per packet a 2-byte length and the data; a 1-byte frame is a heartbeat.
Quote packet = 11 big-endian int32 (44 bytes); full = 184 bytes with OI and 5-level depth. Prices
are integers in paise (x100). Text frames are JSON, e.g. {"type":"order","data":{...}}.

UNVERIFIED against the live service until you supply credentials and a Kite Connect plan that
includes streaming. Parser and reconnect logic are tested against a local WebSocket server.
Reconnects with backoff, re-subscribes, and treats a silent feed (no heartbeat) as dead.
"""
from __future__ import annotations

import asyncio
import json
import logging
import struct
import threading
import time
from dataclasses import dataclass
from typing import Callable

log = logging.getLogger("nse_trader.ticker")
URL = "wss://ws.kite.trade?api_key={api_key}&access_token={access_token}"
MODES = ("ltp", "quote", "full")


@dataclass(frozen=True)
class Tick:
    token: int
    ltp: float
    volume: int = 0  # cumulative for the day
    last_qty: int = 0
    avg_price: float = 0.0
    open: float = 0.0
    high: float = 0.0
    low: float = 0.0
    close: float = 0.0  # previous close
    oi: int = 0
    bid: float = 0.0
    ask: float = 0.0
    received: float = 0.0  # time.time() when the frame arrived: for measuring feed lag


def divisor(token: int) -> float:
    seg = token & 0xFF
    return 1e7 if seg == 3 else 1e4 if seg == 6 else 100.0  # CDS, BCD, everything else


def parse_packet(pkt: bytes, received: float = 0.0) -> Tick | None:
    n = len(pkt)
    if n < 8:
        return None
    token, ltp = struct.unpack(">ii", pkt[:8])
    d = divisor(token)
    if n < 44:  # ltp-only (8) or index packets (28/32): price only
        return Tick(token, ltp / d, received=received)
    (_, _, last_qty, avg, vol, _bq, _sq, o, h, l, c) = struct.unpack(">11i", pkt[:44])
    oi, bid, ask = 0, 0.0, 0.0
    if n >= 64:
        oi = struct.unpack(">i", pkt[48:52])[0]
    if n >= 184:  # depth: 5 buy then 5 sell, each qty int32, price int32, orders int16, 2 pad
        bid = struct.unpack(">i", pkt[68:72])[0] / d
        ask = struct.unpack(">i", pkt[128:132])[0] / d
    return Tick(token, ltp / d, vol, last_qty, avg / d, o / d, h / d, l / d, c / d, oi, bid, ask, received)


def parse_binary(buf: bytes, received: float = 0.0) -> list[Tick]:
    if len(buf) < 4:  # heartbeat
        return []
    (count,) = struct.unpack(">H", buf[:2])
    ticks, off = [], 2
    for _ in range(count):
        if off + 2 > len(buf):
            break
        (ln,) = struct.unpack(">H", buf[off:off + 2])
        off += 2
        t = parse_packet(buf[off:off + ln], received)
        off += ln
        if t:
            ticks.append(t)
    return ticks


class OrderUpdateCache:
    """Latest pushed state of each order, so fills are noticed the instant Kite pushes them
    instead of at the next poll."""

    def __init__(self):
        self._orders: dict[str, dict] = {}
        self._cv = threading.Condition()

    def put(self, order: dict) -> None:
        with self._cv:
            self._orders[str(order.get("order_id"))] = order
            self._cv.notify_all()

    def get(self, order_id: str) -> dict | None:
        with self._cv:
            return self._orders.get(str(order_id))

    def wait(self, order_id: str, timeout: float) -> dict | None:
        """Sleep until the order is updated (or the timeout), whichever is first."""
        with self._cv:
            before = self._orders.get(str(order_id))
            self._cv.wait_for(lambda: self._orders.get(str(order_id)) is not before, timeout)
            return self._orders.get(str(order_id))


class KiteTicker:
    def __init__(self, api_key: str = "", access_token: str = "", *, url: str | None = None,
                 on_ticks: Callable[[list[Tick]], None] | None = None,
                 on_order: Callable[[dict], None] | None = None,
                 stale_s: float = 10.0, max_backoff_s: float = 30.0):
        self.url = url or URL.format(api_key=api_key, access_token=access_token)
        self.on_ticks, self.on_order = on_ticks, on_order
        self.stale_s, self.max_backoff_s = stale_s, max_backoff_s
        self.orders = OrderUpdateCache()
        self.connected = threading.Event()
        self.reconnects = 0
        self.last_frame = 0.0
        self._subs: dict[str, set[int]] = {m: set() for m in MODES}  # mode -> tokens
        self._ws = None
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._task: asyncio.Future | None = None
        self._stopping = False

    # -- public ---------------------------------------------------------------
    def start(self) -> None:
        self._thread.start()
        self._task = asyncio.run_coroutine_threadsafe(self._run(), self._loop)

    def stop(self) -> None:
        self._stopping = True

        async def close():
            if self._ws is not None:
                await self._ws.close()

        try:
            asyncio.run_coroutine_threadsafe(close(), self._loop).result(5)
        except Exception:  # noqa: BLE001
            pass
        if self._task is not None:
            try:
                self._task.result(5)
            except Exception:  # noqa: BLE001
                pass
        self._loop.call_soon_threadsafe(self._loop.stop)

    def subscribe(self, tokens: list[int], mode: str = "quote") -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        for m in MODES:
            self._subs[m] -= set(tokens)
        self._subs[mode] |= set(tokens)
        if self._ws is not None:
            asyncio.run_coroutine_threadsafe(self._send_subs({mode: set(tokens)}), self._loop)

    def feed_age(self) -> float:
        """Seconds since the last frame of any kind (heartbeats count)."""
        return time.time() - self.last_frame if self.last_frame else float("inf")

    # -- internals --------------------------------------------------------------
    async def _send_subs(self, subs: dict[str, set[int]]) -> None:
        ws = self._ws
        if ws is None:
            return
        for mode, toks in subs.items():
            if toks:
                await ws.send(json.dumps({"a": "subscribe", "v": sorted(toks)}))
                await ws.send(json.dumps({"a": "mode", "v": [mode, sorted(toks)]}))

    async def _run(self) -> None:
        from websockets.asyncio.client import connect
        backoff = 1.0
        while not self._stopping:
            try:
                async with connect(self.url, open_timeout=10, ping_interval=None, max_size=2 ** 22) as ws:
                    self._ws, backoff = ws, 1.0
                    self.last_frame = time.time()
                    await self._send_subs(self._subs)
                    self.connected.set()
                    while not self._stopping:
                        try:
                            frame = await asyncio.wait_for(ws.recv(), self.stale_s)
                        except asyncio.TimeoutError:
                            log.warning("no frame for %.0fs: feed is stale, reconnecting", self.stale_s)
                            break
                        self.last_frame = now = time.time()
                        self._handle(frame, now)
            except Exception as e:  # noqa: BLE001 - network errors, server restarts, auth failures
                if self._stopping:
                    break
                log.warning("ticker connection lost: %s: %s", type(e).__name__, e)
            finally:
                self._ws = None
                self.connected.clear()
            if self._stopping:
                break
            self.reconnects += 1
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, self.max_backoff_s)

    def _handle(self, frame, now: float) -> None:
        try:
            if isinstance(frame, (bytes, bytearray)):
                ticks = parse_binary(bytes(frame), now)
                if ticks and self.on_ticks:
                    self.on_ticks(ticks)
            else:
                msg = json.loads(frame)
                if msg.get("type") == "order":
                    self.orders.put(msg["data"])
                    if self.on_order:
                        self.on_order(msg["data"])
                elif msg.get("type") == "error":
                    log.warning("ticker error message: %s", msg.get("data"))
        except Exception:  # noqa: BLE001 - a bad frame must never kill the feed
            log.exception("could not handle a ticker frame")
