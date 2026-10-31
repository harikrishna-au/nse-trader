"""Local candle store (SQLite) so backtests never depend on the network."""
from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

from ..models import Candle

ISO = "%Y-%m-%dT%H:%M:%S"


class CandleStore:
    def __init__(self, path: Path | str = "data/candles.db"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.execute("PRAGMA temp_store = MEMORY")  # sorts must not need free disk space (a full disk once crashed us)
        self.db.execute("""CREATE TABLE IF NOT EXISTS candles (
            symbol TEXT NOT NULL, interval TEXT NOT NULL, ts TEXT NOT NULL,
            open REAL, high REAL, low REAL, close REAL, volume REAL,
            PRIMARY KEY (symbol, interval, ts))""")
        # Which date windows were fetched successfully (an empty reply still counts: the
        # instrument simply did not exist then). A FAILED window is never recorded, so reruns retry it.
        self.db.execute("""CREATE TABLE IF NOT EXISTS chunks (
            symbol TEXT NOT NULL, interval TEXT NOT NULL, start TEXT NOT NULL, end TEXT NOT NULL,
            PRIMARY KEY (symbol, interval, start, end))""")

    def upsert(self, interval: str, candles: list[Candle]) -> int:
        self.db.executemany(
            "INSERT OR REPLACE INTO candles VALUES (?,?,?,?,?,?,?,?)",
            [(c.symbol, interval, c.ts.strftime(ISO), c.open, c.high, c.low, c.close, c.volume)
             for c in candles])
        self.db.commit()
        return len(candles)

    def load(self, interval: str, symbols: list[str] | None = None,
             start: datetime | None = None, end: datetime | None = None) -> list[Candle]:
        q, args = "SELECT symbol, ts, open, high, low, close, volume FROM candles WHERE interval=?", [interval]
        if symbols:
            q += f" AND symbol IN ({','.join('?' * len(symbols))})"
            args += symbols
        if start:
            q += " AND ts >= ?"
            args.append(start.strftime(ISO))
        if end:
            q += " AND ts <= ?"
            args.append(end.strftime(ISO))
        q += " ORDER BY ts, symbol"
        return [Candle(s, datetime.strptime(ts, ISO), o, h, l, c, v)
                for s, ts, o, h, l, c, v in self.db.execute(q, args)]

    def mark_chunk(self, symbol: str, interval: str, start, end) -> None:
        self.db.execute("INSERT OR REPLACE INTO chunks VALUES (?,?,?,?)", (symbol, interval, str(start), str(end)))
        self.db.commit()

    def done_ranges(self, symbol: str, interval: str) -> list[tuple]:
        """Merged, sorted list of (start_date, end_date) windows already fetched."""
        from datetime import date, timedelta
        rows = sorted((date.fromisoformat(a), date.fromisoformat(b)) for a, b in self.db.execute(
            "SELECT start, end FROM chunks WHERE symbol=? AND interval=?", (symbol, interval)))
        merged: list[list] = []
        for a, b in rows:
            if merged and a <= merged[-1][1] + timedelta(days=1):
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        return [tuple(m) for m in merged]

    def coverage(self, interval: str) -> dict[str, tuple[datetime, datetime, int]]:
        """symbol -> (first bar, last bar, bar count)."""
        return {s: (datetime.strptime(a, ISO), datetime.strptime(b, ISO), n) for s, a, b, n in self.db.execute(
            "SELECT symbol, MIN(ts), MAX(ts), COUNT(*) FROM candles WHERE interval=? GROUP BY symbol", (interval,))}

    def symbols(self, interval: str) -> list[str]:
        return [r[0] for r in self.db.execute(
            "SELECT DISTINCT symbol FROM candles WHERE interval=? ORDER BY symbol", (interval,))]

    def close(self) -> None:
        self.db.close()
