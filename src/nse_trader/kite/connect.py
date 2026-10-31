"""Direct Kite Connect REST client: no MCP hop, one warm keep-alive connection.

`KiteConnectTools` exposes the SAME tool interface as the MCP session (call/list_tools, same
result shapes), so KiteMcpBroker, the candle feed, the pre-market agent and the option-chain
code all run on it unchanged. UNVERIFIED against the live API until you supply your own
api_key/access_token: written from Kite Connect v3's documented endpoints.

Safety: order placement is never retried blindly. If the network fails mid-order the outcome is
ambiguous, so we look the order up by its unique tag instead of sending it again.
"""
from __future__ import annotations

import csv
import gzip
import io
import logging
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable

from .mcp_client import RETRY_DELAYS, ToolError, is_read_only

log = logging.getLogger("nse_trader.connect")
BASE = "https://api.kite.trade"
SUPPORTED = {"get_profile", "get_orders", "get_order_history", "get_positions", "get_margins",
             "get_ltp", "get_quotes", "get_ohlc", "get_historical_data", "search_instruments",
             "place_order", "modify_order", "cancel_order"}


class KiteConnectError(ToolError):
    def __init__(self, msg: str, error_type: str = "", status: int = 0, transient: bool = False):
        super().__init__(msg)
        self.error_type, self.status, self.transient = error_type, status, transient


class KiteConnectClient:
    def __init__(self, api_key: str, access_token: str, session=None,
                 timeout: tuple[float, float] = (3.0, 5.0), base: str = BASE):
        if session is None:
            import requests
            session = requests.Session()  # keep-alive pool: the TLS handshake (~270 ms cold) is paid once
        self.api_key, self.base, self.timeout = api_key, base, timeout
        self.session = session
        self.session.headers.update({"X-Kite-Version": "3",
                                     "Authorization": f"token {api_key}:{access_token}"})

    def request(self, method: str, path: str, *, params=None, data=None, raw: bool = False):
        try:
            r = self.session.request(method, self.base + path, params=params, data=data,
                                     timeout=self.timeout)
        except Exception as e:  # noqa: BLE001 - timeouts, resets, DNS: the caller decides what that means
            raise KiteConnectError(f"{method} {path}: network failure: {type(e).__name__}",
                                   "NetworkFailure", 0, True) from e
        if raw and r.status_code == 200:
            return r.content
        try:
            body = r.json()
        except ValueError:
            raise KiteConnectError(f"{method} {path}: HTTP {r.status_code} non-JSON response",
                                   "BadResponse", r.status_code, r.status_code >= 500) from None
        if r.status_code != 200 or body.get("status") != "success":
            et = body.get("error_type", "")
            transient = r.status_code in (429, 500, 502, 503, 504) or et == "NetworkException"
            raise KiteConnectError(f"{method} {path}: {et or r.status_code}: {body.get('message', '')}",
                                   et, r.status_code, transient)
        return body["data"]


def _iso(raw: str) -> str:
    return raw  # Kite sends 2026-10-26T09:15:00+0530; the feed's parser reads the first 19 chars


class KiteConnectTools:
    """ToolClient over the direct REST API. Results mirror the MCP tools' shapes."""

    def __init__(self, client: KiteConnectClient, *, cache_dir: Path | str | None = None,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
                 min_interval: float = 0.1):
        self.c, self._cache_dir = client, Path(cache_dir) if cache_dir else None
        self._sleep, self._clock = sleep, clock
        self._min_interval, self._last = min_interval, -1e9
        self._instruments: dict[str, list[dict]] = {}
        self._last_traffic = clock()

    # -- ToolClient --------------------------------------------------------
    def list_tools(self) -> set[str]:
        return set(SUPPORTED)

    def call(self, tool: str, args: dict[str, Any] | None = None) -> Any:
        fn = getattr(self, f"_t_{tool}", None)
        if fn is None:
            raise ToolError(f"{tool}: not supported by the direct Kite Connect adapter")
        delays = RETRY_DELAYS if is_read_only(tool) else ()  # orders are never retried
        for attempt in range(len(delays) + 1):
            wait = self._min_interval - (self._clock() - self._last)
            if wait > 0:
                self._sleep(wait)
            self._last = self._last_traffic = self._clock()
            try:
                return fn(args or {})
            except KiteConnectError as e:
                if attempt < len(delays) and e.transient:
                    self._sleep(delays[attempt])
                    continue
                raise

    def credentials(self) -> tuple[str, str]:
        """(api_key, access_token), for opening the WebSocket with the same login."""
        return self.c.api_key, self.c.session.headers["Authorization"].split(":", 1)[1]

    def close(self) -> None:
        close = getattr(self.c.session, "close", None)
        if close:
            close()

    def warm_if_idle(self, idle_s: float = 15.0) -> None:
        """Keep the TLS connection alive so the next order does not pay a cold handshake."""
        if self._clock() - self._last_traffic >= idle_s:
            try:
                self.call("get_profile")
            except ToolError:
                pass

    # -- account -------------------------------------------------------------
    def _t_get_profile(self, a):
        return self.c.request("GET", "/user/profile")

    def _t_get_margins(self, a):
        return self.c.request("GET", "/user/margins")

    def _t_get_orders(self, a):
        return self.c.request("GET", "/orders")

    def _t_get_order_history(self, a):
        return self.c.request("GET", f"/orders/{a['order_id']}")

    def _t_get_positions(self, a):
        return self.c.request("GET", "/portfolio/positions")

    # -- market data -----------------------------------------------------------
    def _t_get_ltp(self, a):
        return self.c.request("GET", "/quote/ltp", params=[("i", i) for i in a["instruments"]])

    def _t_get_quotes(self, a):
        return self.c.request("GET", "/quote", params=[("i", i) for i in a["instruments"]])

    def _t_get_ohlc(self, a):
        return self.c.request("GET", "/quote/ohlc", params=[("i", i) for i in a["instruments"]])

    def _t_get_historical_data(self, a):
        data = self.c.request("GET", f"/instruments/historical/{a['instrument_token']}/{a['interval']}",
                              params={"from": a["from_date"], "to": a["to_date"], "oi": 1 if a.get("oi") else 0})
        out = []
        for row in data.get("candles", []):
            ts, o, h, l, c, v, *rest = row
            out.append({"date": _iso(ts), "open": o, "high": h, "low": l, "close": c, "volume": v,
                        "oi": rest[0] if rest else 0})
        return out

    # -- instruments (CSV dump, cached per day) ----------------------------------
    def _load_instruments(self, exchange: str) -> list[dict]:
        if exchange in self._instruments:
            return self._instruments[exchange]
        cache = self._cache_dir / f"instruments_{exchange}_{date.today()}.csv" if self._cache_dir else None
        if cache is not None and cache.exists():
            text = cache.read_text()
        else:
            raw = self.c.request("GET", f"/instruments/{exchange}", raw=True)
            text = (gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw).decode()
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(text)
        rows = []
        for r in csv.DictReader(io.StringIO(text)):
            rows.append({
                "id": f"{r['exchange']}:{r['tradingsymbol']}", "instrument_token": int(r["instrument_token"]),
                "tradingsymbol": r["tradingsymbol"], "exchange": r["exchange"], "name": r.get("name", ""),
                "strike": float(r["strike"] or 0), "instrument_type": r["instrument_type"],
                "expiry_date": r.get("expiry", "") or "", "lot_size": int(float(r.get("lot_size") or 1)),
                "tick_size": float(r.get("tick_size") or 0.05), "segment": r.get("segment", "")})
        self._instruments[exchange] = rows
        return rows

    def _t_search_instruments(self, a):
        exch, _, sym = a["query"].partition(":")
        if not sym:
            raise ToolError("search_instruments: the direct adapter needs EXCHANGE:SYMBOL queries")
        rows = self._load_instruments(exch)
        if a.get("filter_on") == "underlying":
            found = [r for r in rows if r["name"] == sym]  # options and futures on this underlying
        else:
            found = [r for r in rows if r["tradingsymbol"] == sym]
        if a.get("limit"):
            return {"data": found[: int(a["limit"])], "pagination": {"total": len(found)}}
        return found

    # -- orders -----------------------------------------------------------------
    @staticmethod
    def _order_form(a: dict) -> dict:
        keys = ("exchange", "tradingsymbol", "transaction_type", "quantity", "product", "order_type",
                "price", "trigger_price", "validity", "validity_ttl", "disclosed_quantity", "tag")
        return {k: a[k] for k in keys if k in a and a[k] is not None}

    def _t_place_order(self, a):
        variety = a.get("variety", "regular")
        try:
            data = self.c.request("POST", f"/orders/{variety}", data=self._order_form(a))
        except KiteConnectError as e:
            if e.error_type != "NetworkFailure":
                raise  # a clean rejection from Kite: the order does not exist
            # Ambiguous: the request may have reached Kite. Never resend; look it up by its tag.
            tag = a.get("tag")
            if tag:
                try:
                    for o in self.c.request("GET", "/orders"):
                        if o.get("tag") == tag:
                            log.warning("place_order outcome was ambiguous; found order %s by tag", o["order_id"])
                            return {"order_id": str(o["order_id"])}
                except KiteConnectError:
                    pass
            raise KiteConnectError(f"place_order: network failure and the order could not be confirmed "
                                   f"(tag {tag!r}); NOT retried. Check your orders manually.",
                                   "AmbiguousOrder", 0, False) from e
        return {"order_id": str(data["order_id"])}

    def _t_modify_order(self, a):
        variety = a.get("variety", "regular")
        form = {k: a[k] for k in ("quantity", "price", "trigger_price", "order_type", "validity") if k in a}
        data = self.c.request("PUT", f"/orders/{variety}/{a['order_id']}", data=form)
        return {"order_id": str(data["order_id"])}

    def _t_cancel_order(self, a):
        variety = a.get("variety", "regular")
        data = self.c.request("DELETE", f"/orders/{variety}/{a['order_id']}")
        return {"order_id": str(data["order_id"])}
