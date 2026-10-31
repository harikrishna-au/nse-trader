"""  python -m nse_trader.swing fetch [--years 10]
     python -m nse_trader.swing study"""
from __future__ import annotations

import argparse

from ..backtest.store import CandleStore
from ..premarket.universe import load_universe
from .data import fetch_daily
from .study import MIN_HOLDOUT_MONTHS, T_MIN, run_study

INTERVAL = "day"


def fmt(r) -> str:
    return (f"{r.n:>6}{r.months:>7}{r.hold_days:>7.1f}{r.gross:>9.2%}{r.bench:>9.2%}{r.net:>9.2%}"
            f"{r.excess_net:>9.2%}{r.win:>6.0%}{r.t:>7.2f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="nse_trader.swing")
    ap.add_argument("--db", default="data/candles.db")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--years", type=int, default=10)
    sub.add_parser("study")
    a = ap.parse_args(argv)
    store = CandleStore(a.db)
    if a.cmd == "fetch":
        data = fetch_daily(list(load_universe()), a.years)
        n = sum(store.upsert(INTERVAL, cs) for cs in data.values())
        got = [s for s, cs in data.items() if cs]
        print(f"Stored {n:,} daily bars for {len(got)} symbols "
              f"({min(cs[0].ts for cs in data.values() if cs).date()} .. "
              f"{max(cs[-1].ts for cs in data.values() if cs).date()}).")
        return 0
    candles = store.load(INTERVAL)
    if not candles:
        raise SystemExit("No daily bars. Run: python -m nse_trader.swing fetch")
    bars: dict = {}
    for c in candles:
        bars.setdefault(c.symbol, []).append(c)
    rows, cut, cost, n_sym = run_study(bars)
    print(f"\nSwing study: {n_sym} stocks, delivery round-trip cost incl. slippage {cost:.3%}. "
          f"Development before {cut}, HOLDOUT from {cut}.\n"
          f"Benchmark = average of all other stocks over the same dates. Pass (holdout only): net>0, "
          f"excess>0, month-clustered t>={T_MIN}, >={MIN_HOLDOUT_MONTHS} months.\n")
    print(f"{'':<46}{'trades':>6}{'months':>7}{'hold d':>7}{'gross':>9}{'bench':>9}{'net':>9}{'excess':>9}{'win':>6}{'t':>7}")
    passed = 0
    for name, (dev, hold) in rows.items():
        print(f"{name:<46}{fmt(dev)}   development")
        verdict = "PASS" if hold.passes else "-"
        passed += hold.passes
        print(f"{'':<46}{fmt(hold)}   HOLDOUT {verdict}")
    print(f"\n{passed} of {len(rows)} strategies pass on the holdout.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
