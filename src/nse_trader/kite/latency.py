"""Measure YOUR real round-trip latency to Kite. Read-only: no order is ever sent.

  KITE_API_KEY=... KITE_API_SECRET=... python -m nse_trader.kite.latency

Reports the cold-connection cost (TLS handshake) separately from warm requests, because the
whole point of the direct path is to pay the cold cost once, before the market opens.
"""
from __future__ import annotations

import argparse
import statistics
import time

from .connect_login import connect_tools
from ..notify import Notifier


def percentile(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def measure(call, n: int = 30, clock=time.perf_counter) -> list[float]:
    out = []
    for _ in range(n):
        t0 = clock()
        call()
        out.append((clock() - t0) * 1000)
    return out


def summarize(label: str, ms: list[float]) -> str:
    return (f"{label:<26} median {statistics.median(ms):6.0f} ms | p95 {percentile(ms, 95):6.0f} ms | "
            f"min {min(ms):6.0f} | max {max(ms):6.0f}   (n={len(ms)})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="nse_trader.kite.latency")
    ap.add_argument("-n", type=int, default=30)
    a = ap.parse_args(argv)
    tools = connect_tools(notifier=Notifier())
    t0 = time.perf_counter()
    tools.call("get_profile")
    cold = (time.perf_counter() - t0) * 1000
    warm = measure(lambda: tools.call("get_profile"), a.n)
    quote = measure(lambda: tools.call("get_ltp", {"instruments": ["NSE:INFY"]}), a.n)
    print(f"first request (cold TLS)   {cold:6.0f} ms")
    print(summarize("get_profile, warm", warm))
    print(summarize("get_ltp, warm", quote))
    print("\nAn order is one such round trip to place, plus ~1 more for the stop. Exchange matching "
          "time is on top and is not measured here.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
