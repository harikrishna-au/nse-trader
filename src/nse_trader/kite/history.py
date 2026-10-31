"""Download long intraday history from Kite into a local SQLite store.

Kite caps how many days one request may span (minute 60, 3/5/10-minute 100, 15/30-minute 200,
60-minute 400, day 2000). We walk backwards from today in windows within that cap, paced for the
~3 requests/second historical limit, resuming where an earlier run stopped. Use a SEPARATE
database from the Yahoo data (default data/kite.db): the two sources differ in small ways (Yahoo
reports zero volume for the 09:15 bar, ends the day at 15:15) and must not be mixed.

  python -u -m nse_trader.kite.history --years 3 --interval 5minute              # equities (MCP login)
  python -u -m nse_trader.kite.history --years 3 --connect --indices             # direct API + Nifty
"""
from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable

from ..backtest.store import CandleStore
from ..premarket.universe import load_universe
from .feed import FMT, KiteCandleFeed, parse_candles
from .mcp_client import ToolError

log = logging.getLogger("nse_trader.history")
MAX_DAYS = {"minute": 60, "3minute": 100, "5minute": 100, "10minute": 100,
            "15minute": 200, "30minute": 200, "60minute": 400, "day": 2000}
INDICES = {"NIFTY 50": "NIFTY", "NIFTY BANK": "BANKNIFTY"}  # Kite tradingsymbol -> our label


@dataclass
class Report:
    bars: int = 0
    requests: int = 0
    skipped_chunks: int = 0
    failures: list[str] = field(default_factory=list)
    per_symbol: dict[str, int] = field(default_factory=dict)


GRID_BASE = date(2015, 1, 1).toordinal()


def windows(since: date, until: date, max_days: int) -> list[tuple[date, date]]:
    """Newest-first windows covering since..until, each at most max_days wide. Windows sit on a
    FIXED calendar grid (clipped to the requested range), so the same window is requested on every
    run no matter what day it is, which is what lets a rerun recognise work already done."""
    out: list[tuple[date, date]] = []
    if since > until:
        return out
    k = (until.toordinal() - GRID_BASE) // max_days
    while True:
        ws = date.fromordinal(GRID_BASE + k * max_days)
        we = ws + timedelta(days=max_days - 1)
        if we < since:
            break
        out.append((max(ws, since), min(we, until)))
        k -= 1
    return out


def covered(done: list[tuple[date, date]], start: date, end: date) -> bool:
    return any(a <= start and end <= b for a, b in done)


def download(tools, symbols: dict[str, tuple[str, str]], interval: str, since: date, until: date,
             store: CandleStore, *, sleep: Callable[[float], None] = time.sleep, pace_s: float = 0.4,
             progress: Callable[[str], None] = print, resume: bool = True,
             today: date | None = None) -> Report:
    """`symbols` maps our label -> (exchange, kite tradingsymbol). Returns a Report.
    A window is recorded as done only if it was fetched successfully AND is entirely in the past
    (today's session is still forming, so the window containing it is always fetched again)."""
    if interval not in MAX_DAYS:
        raise ValueError(f"interval must be one of {sorted(MAX_DAYS)}")
    today = today or date.today()
    rep = Report()
    feed = KiteCandleFeed(tools, [], interval=interval)
    for label, (exch, ts_) in symbols.items():
        feed.exchange = exch
        try:
            token = feed._token(ts_)
        except ToolError as e:
            rep.failures.append(f"{label}: could not resolve token ({e})")
            progress(f"  {label:<12} SKIPPED: {e}")
            continue
        done = store.done_ranges(label, interval) if resume else []
        empty_in_a_row, got = 0, 0
        for start, end in windows(since, until, MAX_DAYS[interval]):
            if covered(done, start, end):
                rep.skipped_chunks += 1
                empty_in_a_row = 0
                continue
            sleep(pace_s)
            rep.requests += 1
            try:
                rows = tools.call("get_historical_data", {
                    "instrument_token": token, "interval": interval,
                    "from_date": datetime.combine(start, datetime.min.time()).strftime(FMT),
                    "to_date": datetime.combine(end, datetime.max.time().replace(microsecond=0)).strftime(FMT)})
            except ToolError as e:
                rep.failures.append(f"{label} {start}..{end}: {e}")
                continue  # NOT recorded: the next run retries exactly this window
            candles = parse_candles(label, rows if isinstance(rows, list) else rows.get("data", []))
            done_to = min(end, today - timedelta(days=1))
            if done_to >= start:
                store.mark_chunk(label, interval, start, done_to)
            if not candles:
                empty_in_a_row += 1
                if empty_in_a_row >= 2:  # before the instrument existed: stop going further back
                    if since < start:  # ... and remember it, so a rerun does not walk back here again
                        store.mark_chunk(label, interval, since, start - timedelta(days=1))
                    break
                continue
            empty_in_a_row = 0
            got += store.upsert(interval, candles)
        rep.bars += got
        rep.per_symbol[label] = got
        progress(f"  {label:<12} +{got:>7,} bars")
    return rep


def quality(store: CandleStore, interval: str) -> list[str]:
    """Per-symbol summary: span, bars per day, suspicious gaps. Computed in SQL: millions of bars
    must not be loaded into memory just to be counted."""
    from collections import defaultdict
    by_sym: dict[str, list[tuple[date, int]]] = defaultdict(list)
    for sym, day, n in store.db.execute(
            "SELECT symbol, substr(ts, 1, 10), COUNT(*) FROM candles WHERE interval=? "
            "GROUP BY symbol, substr(ts, 1, 10) ORDER BY symbol, 2", (interval,)):
        by_sym[sym].append((date.fromisoformat(day), n))
    lines = []
    for sym, days in sorted(by_sym.items()):
        counts = sorted(n for _, n in days)
        ds = [d for d, _ in days]
        gaps = sum(1 for a, b in zip(ds, ds[1:]) if (b - a).days > 5)
        lines.append(f"{sym:<12} {ds[0]} .. {ds[-1]}  {len(ds):>4} days  median {counts[len(counts) // 2]:>3} bars/day"
                     f"  short days {sum(1 for n in counts if n < 60):>3}  gaps>5d {gaps}")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="nse_trader.kite.history")
    ap.add_argument("--years", type=float, default=3.0)
    ap.add_argument("--interval", default="5minute", choices=sorted(MAX_DAYS))
    ap.add_argument("--db", default="data/kite.db")
    ap.add_argument("--symbols", default="", help="comma-separated; default = the universe file")
    ap.add_argument("--indices", action="store_true", help="also download the Nifty 50 and Bank Nifty indices")
    ap.add_argument("--only-indices", action="store_true")
    ap.add_argument("--connect", action="store_true", help="use the direct Kite Connect API")
    ap.add_argument("--url", default="https://mcp.kite.trade/mcp")
    a = ap.parse_args(argv)

    from ..notify import Notifier
    notifier = Notifier()
    if a.connect:
        from .connect_login import connect_tools
        tools = connect_tools(notifier=notifier)
    else:
        from .login import wait_for_login
        from .mcp_client import McpSession
        tools = McpSession(url=a.url)
        wait_for_login(tools, notifier, timeout_min=10)
    try:
        syms: dict[str, tuple[str, str]] = {}
        if not a.only_indices:
            names = [s.strip().upper() for s in a.symbols.split(",") if s.strip()] or list(load_universe())
            syms.update({s: ("NSE", s) for s in names})
        if a.indices or a.only_indices:
            syms.update({label: ("NSE", ks) for ks, label in INDICES.items()})
        store = CandleStore(a.db)
        until = date.today()
        since = until - timedelta(days=int(a.years * 365))
        print(f"Downloading {a.interval} bars for {len(syms)} instruments, {since} .. {until} -> {a.db}")
        rep = download(tools, syms, a.interval, since, until, store)
        print(f"\n{rep.bars:,} bars in {rep.requests} requests ({rep.skipped_chunks} chunks already present).")
        if rep.failures:
            print(f"{len(rep.failures)} failures (re-run to retry; completed chunks are skipped):")
            for f in rep.failures[:15]:
                print("  ", f[:160])
        print("\nQuality:")
        print("\n".join(quality(store, a.interval)))
    finally:
        getattr(tools, "close", lambda: None)()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
