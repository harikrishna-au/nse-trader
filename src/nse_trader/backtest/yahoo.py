"""Stopgap NSE history from Yahoo Finance (free, unofficial, ~60 days of 5-minute bars).
Replace with Kite history when available: same Candle output, same store."""
from __future__ import annotations

import logging
import warnings
from datetime import datetime, time

from ..models import Candle

log = logging.getLogger("nse_trader.backtest")
OPEN, LAST_BAR = time(9, 15), time(15, 25)  # regular session, 5-minute bar start times


def df_to_candles(symbol: str, df) -> list[Candle]:
    """Convert a Yahoo history frame (tz-aware index, Open/High/Low/Close/Volume) to
    naive-IST candles inside the regular session. Rows with missing prices are dropped."""
    out: list[Candle] = []
    for idx, row in df.iterrows():
        ts = idx
        if getattr(ts, "tzinfo", None) is not None:
            ts = ts.tz_convert("Asia/Kolkata").tz_localize(None)
        ts = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts
        if not OPEN <= ts.time() <= LAST_BAR:
            continue
        vals = [row["Open"], row["High"], row["Low"], row["Close"]]
        if any(v != v or v <= 0 for v in vals):  # NaN or non-positive
            continue
        out.append(Candle(symbol, ts, *map(float, vals), float(row.get("Volume", 0) or 0)))
    return out


def fetch_yahoo(symbols: list[str], days: int = 59, interval: str = "5m") -> dict[str, list[Candle]]:
    import yfinance as yf
    out: dict[str, list[Candle]] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for sym in symbols:
            try:
                df = yf.Ticker(f"{sym}.NS").history(period=f"{days}d", interval=interval,
                                                    auto_adjust=False)
                out[sym] = df_to_candles(sym, df)
            except Exception as e:
                log.warning("yahoo fetch failed for %s: %s", sym, e)
    return out


def quality_report(candles: list[Candle], bars_per_day: int = 75) -> dict:
    """Spot data problems before trusting a backtest on it."""
    by_day: dict[tuple[str, object], list[Candle]] = {}
    for c in candles:
        by_day.setdefault((c.symbol, c.ts.date()), []).append(c)
    short = [(s, d, len(v)) for (s, d), v in by_day.items() if len(v) < bars_per_day - 5]
    zero_first = sum(1 for v in by_day.values() if min(v, key=lambda c: c.ts).volume == 0)
    no_close = sum(1 for v in by_day.values() if max(c.ts for c in v).time() < time(15, 20))
    return {"symbol_days": len(by_day), "short_days": len(short), "short_examples": short[:5],
            "zero_volume_first_bar": zero_first, "missing_closing_bars": no_close}
