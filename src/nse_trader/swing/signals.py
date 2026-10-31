"""Swing-trade signal generators. Each returns [(entry_idx, exit_idx), ...] where fills
happen at the OPEN of those bars; the decision was made on the CLOSE of the bar before.
No parameter here was tuned on this project's data: all are the textbook values."""
from __future__ import annotations

from typing import Callable

from ..models import Candle
from ..strategies.indicators import RSI


def sma(values: list[float], n: int) -> list[float | None]:
    out: list[float | None] = [None] * len(values)
    run = 0.0
    for i, v in enumerate(values):
        run += v
        if i >= n:
            run -= values[i - n]
        if i >= n - 1:
            out[i] = run / n
    return out


def rsi_series(closes: list[float], period: int) -> list[float | None]:
    r = RSI(period)
    return [r.update(c) for c in closes]


def walk(n: int, start: int, enter: Callable[[int], bool], leave: Callable[[int, int], bool],
         max_hold: int) -> list[tuple[int, int]]:
    """State machine over bars. enter(i): decide at close of i. leave(j, entry): decide at
    close of j (j >= entry). Trades still open when data ends are dropped, not marked-to-market."""
    trades: list[tuple[int, int]] = []
    i = start
    while i < n - 1:
        if not enter(i):
            i += 1
            continue
        entry = i + 1
        j, exit_i = entry, None
        while j < n - 1:
            if leave(j, entry) or (j - entry + 1) >= max_hold:
                exit_i = j + 1
                break
            j += 1
        if exit_i is None:
            break
        trades.append((entry, exit_i))
        i = exit_i
    return trades


def trend_sma200(bars: list[Candle]) -> list[tuple[int, int]]:
    """S1: buy when the close crosses above the 200-day average; sell when it closes below."""
    c = [b.close for b in bars]
    m = sma(c, 200)
    return walk(len(c), 201,
                lambda i: c[i] > m[i] and c[i - 1] <= m[i - 1],
                lambda j, e: c[j] < m[j], max_hold=10_000)


def rsi2_pullback(bars: list[Candle]) -> list[tuple[int, int]]:
    """S2: in an uptrend (close > 200-day), buy a deep 2-day RSI dip; sell on a close above
    the 5-day average, or after 10 days."""
    c = [b.close for b in bars]
    m200, m5, r = sma(c, 200), sma(c, 5), rsi_series(c, 2)
    return walk(len(c), 200,
                lambda i: m200[i] is not None and r[i] is not None and c[i] > m200[i] and r[i] < 10,
                lambda j, e: m5[j] is not None and c[j] > m5[j], max_hold=10)


def donchian(bars: list[Candle], up: int = 55, down: int = 20) -> list[tuple[int, int]]:
    """S3: buy a close above the prior 55-day high; sell a close below the prior 20-day low."""
    c, h, l = ([getattr(b, k) for b in bars] for k in ("close", "high", "low"))
    return walk(len(c), up,
                lambda i: c[i] > max(h[i - up:i]),
                lambda j, e: j >= down and c[j] < min(l[j - down:j]), max_hold=250)


TIME_SERIES = {"S1 trend: close crosses above SMA200": trend_sma200,
               "S2 RSI(2)<10 pullback in uptrend": rsi2_pullback,
               "S3 Donchian 55/20 breakout": donchian}


def momentum_picks(closes_by_sym: dict[str, list[float]], i_by_sym: dict[str, int],
                   lookback: int = 126, top_n: int = 10) -> list[str]:
    """S4 helper: rank symbols by trailing return at their own index; return the top_n."""
    scored = []
    for s, c in closes_by_sym.items():
        i = i_by_sym.get(s)
        if i is not None and i >= lookback:
            scored.append((c[i] / c[i - lookback] - 1, s))
    return [s for _, s in sorted(scored, reverse=True)[:top_n]]
