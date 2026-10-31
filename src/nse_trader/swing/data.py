"""Daily bars (split/dividend-adjusted) from Yahoo. ts = the session date at 00:00."""
from __future__ import annotations

import logging
import warnings
from datetime import datetime

from ..models import Candle

log = logging.getLogger("nse_trader.swing")


def df_to_daily(symbol: str, df) -> list[Candle]:
    out: list[Candle] = []
    for idx, row in df.iterrows():
        d = idx.date() if hasattr(idx, "date") else idx
        vals = [row["Open"], row["High"], row["Low"], row["Close"]]
        if any(v != v or v <= 0 for v in vals):
            continue
        out.append(Candle(symbol, datetime(d.year, d.month, d.day), *map(float, vals),
                          float(row.get("Volume", 0) or 0)))
    out.sort(key=lambda c: c.ts)
    return out


def fetch_daily(symbols: list[str], years: int = 10) -> dict[str, list[Candle]]:
    import yfinance as yf
    out: dict[str, list[Candle]] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in symbols:
            try:
                df = yf.Ticker(f"{s}.NS").history(period=f"{years}y", interval="1d", auto_adjust=True)
                out[s] = df_to_daily(s, df)
            except Exception as e:  # noqa: BLE001
                log.warning("daily fetch failed for %s: %s", s, e)
    return out
