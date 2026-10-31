"""Fetch a stock/index option chain through Kite MCP.

Verified against the real server on 2026-10-26 (read-only probe): the underlying search must be
queried as "NFO:<SYMBOL>" ("NSE:<SYMBOL>" returns nothing); rows carry expiry_date ("YYYY-MM-DD"),
strike, instrument_type (CE/PE, plus FUT which is ignored) and tradingsymbol. Quote fields oi,
volume and last_price are present (oi is 0 for cash equities); option quotes with real OI were
NOT probed because the market was closed, so confirm on a live session.
"""
from __future__ import annotations

import logging
from datetime import date, datetime

from ..kite.broker import as_list
from ..kite.mcp_client import ToolClient, ToolError
from .models import Chain, OptionRow

log = logging.getLogger("nse_trader.optionchain")
CHUNK = 400  # get_quotes allows 500 instruments; stay well under


def _expiry(raw) -> date | None:
    try:
        return datetime.strptime(str(raw)[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def fetch_chain(tools: ToolClient, underlying: str, spot: float, today: date,
                window_pct: float = 0.10, exchange: str = "NFO",
                now: datetime | None = None) -> Chain | None:
    """Nearest-expiry chain with strikes within +-window_pct of spot, or None if the
    underlying has no listed options (many stocks are not in F&O)."""
    try:
        res = tools.call("search_instruments", {"query": f"NFO:{underlying}",
                                                 "filter_on": "underlying"})
    except ToolError as e:
        log.warning("instrument search failed for %s: %s", underlying, e)
        return None
    opts = []
    for r in as_list(res, "instruments"):
        exp, kind = _expiry(r.get("expiry_date")), r.get("instrument_type")
        if kind in ("CE", "PE") and exp and exp >= today and r.get("strike") is not None:
            opts.append((exp, float(r["strike"]), kind, r.get("tradingsymbol", "")))
    if not opts:
        return None
    expiry = min(o[0] for o in opts)
    lo, hi = spot * (1 - window_pct), spot * (1 + window_pct)
    wanted = [o for o in opts if o[0] == expiry and lo <= o[1] <= hi and o[3]]
    if not wanted:
        return None

    quotes: dict = {}
    for i in range(0, len(wanted), CHUNK):
        keys = [f"{exchange}:{o[3]}" for o in wanted[i:i + CHUNK]]
        try:
            res = tools.call("get_quotes", {"instruments": keys})
        except ToolError as e:
            log.warning("quote fetch failed for %s chain: %s", underlying, e)
            return None
        if isinstance(res, dict):
            quotes.update(res)

    rows = []
    for _, strike, kind, ts in wanted:
        q = quotes.get(f"{exchange}:{ts}")
        if not q:
            continue
        try:
            rows.append(OptionRow(strike, kind, float(q.get("oi", 0) or 0),
                                  float(q.get("volume", 0) or 0),
                                  float(q.get("last_price", 0) or 0), ts))
        except (TypeError, ValueError):
            continue
    return Chain(underlying, spot, expiry, now or datetime.now(), rows) if rows else None
