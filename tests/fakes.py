"""In-memory stand-in for the Kite MCP server, matching the tool names and
parameters of zerodha/kite-mcp-server. Response *shapes* are assumptions
(gokiteconnect JSON tags) and must be checked against the real server."""
from __future__ import annotations

from nse_trader.kite.mcp_client import ToolError

ALL_TOOLS = {"get_orders", "get_positions", "get_ltp", "get_historical_data",
             "search_instruments", "place_order", "cancel_order", "login", "get_profile",
             "get_quotes"}


class FakeKite:
    def __init__(self, ltp: dict[str, float] | None = None, tools: set[str] | None = None):
        self.ltp = ltp or {}
        self.tool_names = tools or set(ALL_TOOLS)
        self.orders: dict[str, dict] = {}
        self.net: dict[str, int] = {}
        self.calls: list[tuple[str, dict]] = []
        self.reject_types: set[str] = set()  # order_types whose placement errors
        self.candles: dict[int, list[dict]] = {}
        self.tokens: dict[str, int] = {}  # explicit symbol -> token (default: 5000 + len)
        self.quotes: dict[str, dict] = {}  # "NSE:SYM" -> quote
        self.options: dict[str, list[dict]] = {}  # underlying -> option instrument rows
        self._n = 1000

    # ToolClient -------------------------------------------------------
    def list_tools(self) -> set[str]:
        return set(self.tool_names)

    def call(self, tool, args=None):
        args = args or {}
        self.calls.append((tool, args))
        return getattr(self, f"_t_{tool}")(args)

    # simulation controls ---------------------------------------------
    def fill(self, oid: str, price: float) -> None:
        o = self.orders[oid]
        o.update(status="COMPLETE", average_price=price, filled_quantity=o["quantity"])
        sign = 1 if o["transaction_type"] == "BUY" else -1
        self.net[o["tradingsymbol"]] = self.net.get(o["tradingsymbol"], 0) + sign * o["quantity"]

    def open_orders(self, order_type: str | None = None) -> list[dict]:
        return [o for o in self.orders.values()
                if o["status"] in ("OPEN", "TRIGGER PENDING")
                and (order_type is None or o["order_type"] == order_type)]

    def placed(self, tool="place_order") -> list[dict]:
        return [a for t, a in self.calls if t == tool]

    # tools ------------------------------------------------------------
    def _t_place_order(self, a):
        if a["order_type"] in self.reject_types:
            raise ToolError("place_order: Failed to place order")
        self._n += 1
        oid = str(self._n)
        status = {"MARKET": "OPEN", "LIMIT": "OPEN", "SL-M": "TRIGGER PENDING"}[a["order_type"]]
        self.orders[oid] = {**a, "order_id": oid, "status": status,
                            "average_price": 0.0, "filled_quantity": 0}
        if a["order_type"] == "MARKET":
            self.fill(oid, self.ltp[a["tradingsymbol"]])
        return {"order_id": oid}

    def _t_cancel_order(self, a):
        o = self.orders.get(a["order_id"])
        if o is None or o["status"] in ("COMPLETE", "CANCELLED"):
            raise ToolError("cancel_order: cannot cancel")
        o["status"] = "CANCELLED"
        return {"order_id": a["order_id"]}

    def _t_get_orders(self, a):
        return list(self.orders.values())

    def _t_get_positions(self, a):
        day = [{"tradingsymbol": s, "product": "MIS", "quantity": q, "pnl": 0.0}
               for s, q in self.net.items()]
        return {"net": day, "day": day}

    def _t_get_ltp(self, a):
        return {i: {"last_price": self.ltp[i.split(":")[1]]} for i in a["instruments"]}

    def _t_search_instruments(self, a):
        sym = a["query"].split(":")[1]
        if a.get("filter_on") == "underlying":
            # real server: the query must be NFO:<SYMBOL>; NSE:<SYMBOL> returns an empty list
            if not a["query"].startswith("NFO:"):
                return []
            return list(self.options.get(sym, []))
        return [{"exchange": "NSE", "tradingsymbol": sym,
                 "instrument_token": self.tokens.get(sym, 5000 + len(sym))}]

    def _t_get_quotes(self, a):
        return {i: self.quotes[i] for i in a["instruments"] if i in self.quotes}

    def _t_get_historical_data(self, a):
        return self.candles.get(a["instrument_token"], [])

    def _t_login(self, a):
        return "https://kite.example/login"

    def _t_get_profile(self, a):
        return {"user_id": "AB1234"}
