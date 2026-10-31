"""Read-only probe of the real Kite MCP server: does every data tool this system uses return
what the code assumes? Calls NO order tools. Personal account tools (profile, positions,
orders, margins) are shown as structure only, with values masked.

  python -u -m nse_trader.kite.probe [--out runs_test/probe]
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

from ..notify import Notifier
from .login import wait_for_login
from .mcp_client import McpSession, ToolError

DEFAULT_URL = "https://mcp.kite.trade/mcp"


def mask(x, depth=0):
    """Structure with values replaced by their type names (for personal data)."""
    if isinstance(x, dict):
        return {k: mask(v, depth + 1) for k, v in list(x.items())[:30]}
    if isinstance(x, list):
        return [mask(x[0], depth + 1), f"... {len(x)} items"] if x else []
    return type(x).__name__


def short(x, n=500):
    t = json.dumps(x, default=str)
    return t if len(t) <= n else t[:n] + f"...(+{len(t) - n} chars)"


def find_token(x):
    if isinstance(x, dict):
        if "instrument_token" in x:
            return int(x["instrument_token"])
        for v in x.values():
            t = find_token(v)
            if t:
                return t
    if isinstance(x, list):
        for v in x:
            t = find_token(v)
            if t:
                return t
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="nse_trader.kite.probe")
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--out", default="runs_test/probe")
    ap.add_argument("--symbol", default="INFY")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    s = McpSession(url=a.url)
    saved: dict = {}

    def step(label, tool, args=None, personal=False):
        try:
            res = s.call(tool, args or {})
        except ToolError as e:
            print(f"[ERR ] {label}: {tool} {short(args or {}, 120)}\n         -> {str(e)[:300]}", flush=True)
            saved[label] = {"error": str(e)}
            return None
        shown = mask(res) if personal else res
        saved[label] = {"args": args, "personal_masked": personal, "result": shown}
        kind = f"{type(res).__name__}" + (f" len={len(res)}" if hasattr(res, "__len__") else "")
        print(f"[ OK ] {label}: {tool} {short(args or {}, 100)}\n         {kind}: {short(shown, 420)}", flush=True)
        return res

    try:
        tools = s.list_tools()
        print(f"server tools ({len(tools)}): {sorted(tools)}", flush=True)
        wait_for_login(s, Notifier(), timeout_min=10)
        print("\n=== logged in ===", flush=True)
        step("profile (masked)", "get_profile", personal=True)

        print("\n--- instrument search: which query forms does the server accept?", flush=True)
        sym = a.symbol
        r1 = step("search id form", "search_instruments", {"query": f"NSE:{sym}", "filter_on": "id"})
        step("search id form + limit", "search_instruments", {"query": f"NSE:{sym}", "filter_on": "id", "limit": 5})
        r3 = step("search plain", "search_instruments", {"query": sym})
        step("search tradingsymbol", "search_instruments", {"query": sym, "filter_on": "tradingsymbol", "limit": 5})
        token = find_token(r1) or find_token(r3)
        print(f"   instrument_token found: {token}", flush=True)

        print("\n--- prices", flush=True)
        step("ltp", "get_ltp", {"instruments": [f"NSE:{sym}"]})
        step("quotes", "get_quotes", {"instruments": [f"NSE:{sym}"]})
        step("ohlc", "get_ohlc", {"instruments": [f"NSE:{sym}"]})

        if token:
            print("\n--- history", flush=True)
            now = datetime.now()
            step("hist 5minute today", "get_historical_data", {
                "instrument_token": token, "interval": "5minute",
                "from_date": now.strftime("%Y-%m-%d 09:15:00"), "to_date": now.strftime("%Y-%m-%d %H:%M:%S")})
            step("hist day x40", "get_historical_data", {
                "instrument_token": token, "interval": "day",
                "from_date": (now - timedelta(days=40)).strftime("%Y-%m-%d 00:00:00"),
                "to_date": now.strftime("%Y-%m-%d %H:%M:%S")})

        print("\n--- option chain", flush=True)
        for q in (f"NSE:{sym}", f"NFO:{sym}"):
            r = step(f"underlying search {q}", "search_instruments", {"query": q, "filter_on": "underlying"})
            if isinstance(r, list) and r:
                print(f"         {len(r)} rows; first: {short(r[0], 300)}", flush=True)

        print("\n--- account (structure only, values masked)", flush=True)
        for t in ("get_positions", "get_orders", "get_margins"):
            step(t, t, personal=True)
    finally:
        s.close()
        (out / "probe.json").write_text(json.dumps(saved, indent=2, default=str))
        print(f"\nsaved {out / 'probe.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
