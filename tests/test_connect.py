import gzip
import json
from datetime import datetime

import pytest

from nse_trader.config import Config
from nse_trader.kite.broker import KiteMcpBroker
from nse_trader.kite.connect import KiteConnectClient, KiteConnectError, KiteConnectTools
from nse_trader.kite.mcp_client import ToolError
from nse_trader.models import Candle, Instrument, Side

LIVE = {"NSE_TRADER_LIVE": "1"}


class Resp:
    def __init__(self, status=200, body=None, content=b""):
        self.status_code, self._body, self.content = status, body, content

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body


def ok(data):
    return Resp(200, {"status": "success", "data": data})


def err(et, msg="boom", status=400):
    return Resp(status, {"status": "error", "error_type": et, "message": msg})


class Net(Exception):
    pass


class Session:
    """Scripted stand-in for requests.Session. `handler(method, path, params, data)` returns a
    Resp, or raises to simulate a network failure."""

    def __init__(self, handler):
        self.handler, self.headers, self.calls = handler, {}, []

    def request(self, method, url, params=None, data=None, timeout=None):
        path = url.replace("https://api.kite.trade", "")
        self.calls.append((method, path, params, data, timeout))
        return self.handler(method, path, params, data)


def tools(handler, **kw):
    s = Session(handler)
    t = KiteConnectTools(KiteConnectClient("KEY", "TOK", session=s), sleep=lambda x: None,
                         min_interval=0, **kw)
    return t, s


def n_calls(s, method=None, path=None):
    return sum(1 for m, p, *_ in s.calls if (method is None or m == method) and (path is None or p == path))


# --- auth, orders ---------------------------------------------------------
def test_auth_headers():
    _, s = tools(lambda *a: ok({}))
    assert s.headers == {"X-Kite-Version": "3", "Authorization": "token KEY:TOK"}


def test_place_order_form_and_response():
    t, s = tools(lambda m, p, q, d: ok({"order_id": 151220000000000}))
    r = t.call("place_order", {"variety": "regular", "exchange": "NSE", "tradingsymbol": "INFY",
                               "transaction_type": "BUY", "quantity": 5, "product": "MIS",
                               "order_type": "MARKET", "validity": "DAY", "tag": "nt1",
                               "junk": "dropped", "price": None})
    assert r == {"order_id": "151220000000000"}
    (m, path, _, form, _) = s.calls[0]
    assert (m, path) == ("POST", "/orders/regular")
    assert form == {"exchange": "NSE", "tradingsymbol": "INFY", "transaction_type": "BUY", "quantity": 5,
                    "product": "MIS", "order_type": "MARKET", "validity": "DAY", "tag": "nt1"}


def test_clean_rejection_is_not_retried_and_keeps_the_error_type():
    t, s = tools(lambda *a: err("OrderException", "Insufficient funds"))
    with pytest.raises(KiteConnectError, match="Insufficient funds") as e:
        t.call("place_order", {"exchange": "NSE", "tradingsymbol": "X", "tag": "t"})
    assert e.value.error_type == "OrderException" and n_calls(s, "POST") == 1


def test_network_failure_mid_order_looks_up_the_tag_and_never_resends():
    def h(m, p, q, d):
        if m == "POST":
            raise Net("connection reset")  # did it reach Kite? unknown
        return ok([{"order_id": "777", "tag": "other"}, {"order_id": "888", "tag": "nt5"}])

    t, s = tools(h)
    assert t.call("place_order", {"exchange": "NSE", "tradingsymbol": "X", "tag": "nt5"}) == {"order_id": "888"}
    assert n_calls(s, "POST") == 1  # exactly one attempt


def test_network_failure_with_no_trace_of_the_order_raises_and_still_does_not_retry():
    def h(m, p, q, d):
        if m == "POST":
            raise Net("timeout")
        return ok([])

    t, s = tools(h)
    with pytest.raises(KiteConnectError, match="could not be confirmed") as e:
        t.call("place_order", {"exchange": "NSE", "tradingsymbol": "X", "tag": "nt9"})
    assert e.value.error_type == "AmbiguousOrder" and not e.value.transient and n_calls(s, "POST") == 1


def test_cancel_and_modify():
    t, s = tools(lambda m, p, q, d: ok({"order_id": "42"}))
    assert t.call("cancel_order", {"variety": "regular", "order_id": "42"}) == {"order_id": "42"}
    assert t.call("modify_order", {"variety": "regular", "order_id": "42", "trigger_price": 99.5}) == {"order_id": "42"}
    assert [(c[0], c[1]) for c in s.calls] == [("DELETE", "/orders/regular/42"), ("PUT", "/orders/regular/42")]
    assert s.calls[1][3] == {"trigger_price": 99.5}


# --- retries (reads only) ---------------------------------------------------
def test_reads_retry_transient_errors_then_succeed():
    seq = iter([err("NetworkException", status=502), Resp(429, {"status": "error", "message": "slow down"}),
                ok([{"order_id": "1"}])])
    t, s = tools(lambda *a: next(seq))
    assert t.call("get_orders") == [{"order_id": "1"}] and n_calls(s) == 3


def test_reads_do_not_retry_real_errors_and_give_up_eventually():
    t, s = tools(lambda *a: err("InputException", "bad param"))
    with pytest.raises(KiteConnectError):
        t.call("get_orders")
    assert n_calls(s) == 1
    t2, s2 = tools(lambda *a: err("NetworkException", status=503))
    with pytest.raises(KiteConnectError):
        t2.call("get_positions")
    assert n_calls(s2) == 4  # first try + 3 retries


def test_unsupported_tool_is_a_clear_error():
    t, _ = tools(lambda *a: ok({}))
    with pytest.raises(ToolError, match="not supported"):
        t.call("get_holdings")


# --- market data shapes match what the rest of the system expects --------------
def test_quotes_and_ltp_send_repeated_i_params():
    t, s = tools(lambda *a: ok({"NSE:INFY": {"last_price": 1}}))
    t.call("get_quotes", {"instruments": ["NSE:INFY", "NSE:TCS"]})
    assert s.calls[0][2] == [("i", "NSE:INFY"), ("i", "NSE:TCS")]


def test_historical_candles_become_dicts_the_feed_can_parse():
    from nse_trader.kite.feed import parse_candles
    rows = [["2026-10-26T09:15:00+0530", 100, 101, 99, 100.5, 1200], ["2026-10-26T09:20:00+0530", 100.5, 102, 100, 101, 900, 5]]
    t, s = tools(lambda *a: ok({"candles": rows}))
    out = t.call("get_historical_data", {"instrument_token": 408065, "interval": "5minute",
                                         "from_date": "2026-10-26 09:15:00", "to_date": "2026-10-26 15:30:00"})
    assert s.calls[0][1] == "/instruments/historical/408065/5minute"
    assert s.calls[0][2] == {"from": "2026-10-26 09:15:00", "to": "2026-10-26 15:30:00", "oi": 0}
    assert out[0] == {"date": "2026-10-26T09:15:00+0530", "open": 100, "high": 101, "low": 99,
                      "close": 100.5, "volume": 1200, "oi": 0} and out[1]["oi"] == 5
    c = parse_candles("INFY", out)
    assert c[0].ts == datetime(2026, 10, 26, 9, 15) and c[1].close == 101


CSV = ("instrument_token,exchange_token,tradingsymbol,name,last_price,expiry,strike,tick_size,lot_size,"
       "instrument_type,segment,exchange\n"
       "408065,1594,INFY,INFOSYS,0,,0,0.05,1,EQ,NSE,NSE\n"
       "111,2,INFY26NOV1200CE,INFY,0,2026-11-23,1200,0.05,400,CE,NFO-OPT,NFO\n"
       "112,3,INFY26NOV1200PE,INFY,0,2026-11-23,1200,0.05,400,PE,NFO-OPT,NFO\n"
       "113,4,INFY26NOVFUT,INFY,0,2026-11-23,0,0.05,400,FUT,NFO-FUT,NFO\n"
       "114,5,TCS26NOV4000CE,TCS,0,2026-11-23,4000,0.05,175,CE,NFO-OPT,NFO\n")


def csv_handler(m, p, q, d):
    return Resp(200, None, gzip.compress(CSV.encode())) if p.startswith("/instruments/") else ok({})


def test_instrument_search_matches_the_shapes_feed_and_option_chain_use():
    t, s = tools(csv_handler)
    eq = t.call("search_instruments", {"query": "NSE:INFY", "filter_on": "id", "limit": 5})
    assert eq["data"][0]["instrument_token"] == 408065 and eq["data"][0]["exchange"] == "NSE"
    opts = t.call("search_instruments", {"query": "NFO:INFY", "filter_on": "underlying"})
    assert {r["instrument_type"] for r in opts} == {"CE", "PE", "FUT"} and all(r["name"] == "INFY" for r in opts)
    assert opts[0]["expiry_date"] == "2026-11-23" and opts[0]["strike"] == 1200.0
    n = n_calls(s)
    t.call("search_instruments", {"query": "NFO:TCS", "filter_on": "underlying"})
    assert n_calls(s) == n  # the dump is downloaded once per exchange, then served from memory


def test_feed_and_option_chain_work_end_to_end_over_the_adapter():
    from nse_trader.kite.feed import KiteCandleFeed
    from nse_trader.optionchain.kite import fetch_chain
    from datetime import date

    def h(m, p, q, d):
        if p.startswith("/instruments/historical"):
            return ok({"candles": [["2026-10-26T09:15:00+0530", 1, 2, 0.5, 1.5, 10]]})
        if p.startswith("/instruments/"):
            return Resp(200, None, CSV.encode())
        if p == "/quote":
            return ok({f"NFO:{i.split(':')[1]}": {"oi": 50, "volume": 3, "last_price": 9} for _, i in q})
        return ok({})

    t, _ = tools(h)
    f = KiteCandleFeed(t, ["INFY"], now=lambda: datetime(2026, 10, 26, 10, 0))
    assert [c.symbol for c in f.poll()] == ["INFY"]
    ch = fetch_chain(t, "INFY", 1200.0, date(2026, 10, 26), now=datetime(2026, 10, 26, 9, 8))
    assert ch is not None and {r.right for r in ch.rows} == {"CE", "PE"}


def test_warm_if_idle_pings_only_after_the_idle_period():
    now = [0.0]
    s = Session(lambda *a: ok({"user_id": "x"}))
    t = KiteConnectTools(KiteConnectClient("K", "T", session=s), sleep=lambda x: None, min_interval=0,
                         clock=lambda: now[0])
    t.warm_if_idle(15)
    assert n_calls(s) == 0
    now[0] = 20.0
    t.warm_if_idle(15)
    assert n_calls(s, "GET", "/user/profile") == 1
    t.warm_if_idle(15)  # just talked to the server
    assert n_calls(s) == 1


# --- the whole live order path over the direct adapter ---------------------------
class Exchange:
    """Tiny Kite-shaped order book behind the fake HTTP session."""

    def __init__(self, ltp):
        self.ltp, self.orders, self.net, self.n = ltp, {}, {}, 5000

    def __call__(self, m, p, q, d):
        if m == "POST" and p.startswith("/orders/"):
            self.n += 1
            oid = str(self.n)
            o = {**d, "order_id": oid, "status": "OPEN", "average_price": 0, "filled_quantity": 0}
            if d["order_type"] == "SL-M":
                o["status"] = "TRIGGER PENDING"
            if d["order_type"] == "MARKET":
                sign = 1 if d["transaction_type"] == "BUY" else -1
                o.update(status="COMPLETE", average_price=self.ltp[d["tradingsymbol"]], filled_quantity=d["quantity"])
                self.net[d["tradingsymbol"]] = self.net.get(d["tradingsymbol"], 0) + sign * d["quantity"]
            self.orders[oid] = o
            return ok({"order_id": oid})
        if m == "DELETE":
            self.orders[p.rsplit("/", 1)[1]]["status"] = "CANCELLED"
            return ok({"order_id": p.rsplit("/", 1)[1]})
        if p == "/orders":
            return ok(list(self.orders.values()))
        if p == "/portfolio/positions":
            day = [{"tradingsymbol": s, "product": "MIS", "quantity": q_, "pnl": 0.0} for s, q_ in self.net.items()]
            return ok({"net": day, "day": day})
        return ok({})


def test_broker_runs_the_full_entry_protect_exit_cycle_over_direct_rest():
    ex = Exchange({"AAA": 100.0})
    t, s = tools(ex)
    b = KiteMcpBroker(t, Config(), live=True, environ=LIVE, sleep=lambda x: None)
    b.on_candle(Candle("AAA", datetime(2026, 10, 26, 9, 30), 100, 101, 99, 100, 1))
    b.place_entry(Instrument("AAA"), Side.BUY, 10, 98.0, 104.0, "orb")
    kinds = [o["order_type"] for o in ex.orders.values()]
    assert kinds == ["MARKET", "SL-M", "LIMIT"] and "AAA" in b.positions  # protected with no candle needed
    assert ex.orders["5002"]["trigger_price"] == 98.0 and ex.orders["5003"]["price"] == 104.0
    b.close_all()
    assert [o["status"] for o in ex.orders.values() if o["order_type"] in ("SL-M", "LIMIT")] == ["CANCELLED"] * 2
    assert ex.net["AAA"] == 0  # flattened
    assert [r["symbol"] for r in b.latency] == ["AAA"]


def test_credentials_expose_the_login_for_the_websocket():
    t, _ = tools(lambda *a: ok({}))
    assert t.credentials() == ("KEY", "TOK")


def test_latency_helpers():
    from nse_trader.kite.latency import measure, percentile, summarize
    ticks = iter([0.0, 0.1, 0.1, 0.35, 0.35, 0.40])
    ms = measure(lambda: None, n=3, clock=lambda: next(ticks))
    assert [round(x) for x in ms] == [100, 250, 50]
    assert percentile([10, 20, 30, 40, 50], 50) == 30 and percentile([1], 95) == 1
    assert "median" in summarize("x", ms) and "n=3" in summarize("x", ms)
