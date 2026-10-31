"""Search for a high-win-rate intraday strategy, honestly.

THE TRAP THIS MODULE EXISTS TO EXPOSE: win rate is set mostly by the payoff geometry (a small target and
a wide stop win most of the time by construction) and says nothing about profit. A strategy is only worth
trading if its AVERAGE trade is positive after costs. So the search requires BOTH: win rate >= 70% AND a
significantly positive net average.

PRE-REGISTERED (fixed before any result was seen):
  * Signals: the 7 entry rules already defined in backtest/study.py (H2-H8), no new ones, no tuning.
  * Exits: target in {0.3%, 0.5%, 0.8%} x stop in {0.5%, 1.0%, 1.5%}, plus a time exit at the 15:05 close.
    Entry at the NEXT bar's open; a bar touching both levels counts as a stop (conservative).
  * 7 signals x 9 geometries = 63 tests, so the bar is |t| >= 3.16 (0.05 / 63), day-clustered.
  * Split: first 24 months = development, last 12 months = HOLDOUT. A candidate must clear the bar on
    development AND hold >= 70% win rate; ONLY candidates that do are evaluated on the holdout, once.
  * A random-entry control with the same geometry is reported for every cell: it shows how much of a
    win rate is geometry alone.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, time

from ..backtest.study import Bar, HYPOTHESES, WINDOW_END, WINDOW_START
from ..models import Candle

TARGETS = (0.003, 0.005, 0.008)
STOPS = (0.005, 0.010, 0.015)
GEOMETRIES = [(t, s) for t in TARGETS for s in STOPS]
SIGNALS = [(hid, desc, fn) for hid, desc, fn in HYPOTHESES if hid not in ("H0", "H1")]  # H2..H8
N_TESTS = len(SIGNALS) * len(GEOMETRIES)
T_BAR = 3.16
MIN_WIN = 0.70
EXIT_TIME = time(15, 5)


@dataclass
class Trade:
    day: date
    side: int
    entry: float
    exit: float
    reason: str  # "target" | "stop" | "time"

    def gross(self) -> float:
        return self.side * (self.exit / self.entry - 1)


def simulate(day_bars: list[Bar], i: int, side: int, target: float, stop: float) -> Trade | None:
    """Enter at the open of bar i+1; walk forward bar by bar. Stop is checked before target within a bar."""
    e = i + 1
    if e >= len(day_bars):
        return None
    entry = day_bars[e].c.open
    if entry <= 0:
        return None
    tgt = entry * (1 + side * target)
    stp = entry * (1 - side * stop)
    last = e
    for j in range(e, len(day_bars)):
        c = day_bars[j].c
        if c.ts.time() > EXIT_TIME:
            break
        last = j
        if side > 0:
            if c.open <= stp or c.low <= stp:
                return Trade(c.ts.date(), side, entry, min(stp, c.open), "stop")
            if c.open >= tgt or c.high >= tgt:
                return Trade(c.ts.date(), side, entry, max(tgt, c.open), "target")
        else:
            if c.open >= stp or c.high >= stp:
                return Trade(c.ts.date(), side, entry, max(stp, c.open), "stop")
            if c.open <= tgt or c.low <= tgt:
                return Trade(c.ts.date(), side, entry, min(tgt, c.open), "target")
    return Trade(day_bars[last].c.ts.date(), side, entry, day_bars[last].c.close, "time")


def events(bars: dict[str, list[list[Bar]]], fn) -> list[tuple[list[Bar], int, int]]:
    """First firing per symbol-day inside the 09:30-13:30 entry window: (that day's bars, index, side)."""
    out = []
    for days in bars.values():
        for day_bars in days:
            for i, b in enumerate(day_bars):
                if not WINDOW_START <= b.c.ts.time() <= WINDOW_END:
                    continue
                side = fn(b)
                if side:
                    out.append((day_bars, i, side))
                    break
    return out


def random_events(bars, seed: int = 3) -> list[tuple[list[Bar], int, int]]:
    """Control: one entry per symbol-day at a random bar in the entry window, random side."""
    rng = random.Random(seed)
    out = []
    for days in bars.values():
        for day_bars in days:
            idx = [i for i, b in enumerate(day_bars) if WINDOW_START <= b.c.ts.time() <= WINDOW_END]
            if idx:
                out.append((day_bars, rng.choice(idx), rng.choice((-1, 1))))
    return out


@dataclass
class Cell:
    signal: str
    target: float
    stop: float
    trades: list = field(default_factory=list)  # Trade

    def stats(self, cost: float, start: date | None = None, end: date | None = None) -> dict:
        ts = [t for t in self.trades if (start is None or t.day >= start) and (end is None or t.day <= end)]
        nets = [t.gross() - cost for t in ts]
        by_day: dict[date, list[float]] = defaultdict(list)
        for t, x in zip(ts, nets):
            by_day[t.day].append(x)
        means = [sum(v) / len(v) for v in by_day.values()]
        n = len(means)
        t_stat = 0.0
        if n >= 3:
            mu = sum(means) / n
            sd = math.sqrt(sum((x - mu) ** 2 for x in means) / (n - 1))
            t_stat = mu / (sd / math.sqrt(n)) if sd > 0 else 0.0
        m = len(nets)
        return {"n": m, "days": n, "win": (sum(1 for x in nets if x > 0) / m) if m else 0.0,
                "hit_target": (sum(1 for t in ts if t.reason == "target") / m) if m else 0.0,
                "net": (sum(nets) / m) if m else 0.0, "t": t_stat}

    def qualifies(self, st: dict) -> bool:
        return st["n"] >= 200 and st["win"] >= MIN_WIN and st["net"] > 0 and st["t"] >= T_BAR


def run_grid(evs: list[tuple[list[Bar], int, int]], name: str) -> dict[tuple[float, float], Cell]:
    cells = {g: Cell(name, *g) for g in GEOMETRIES}
    for day_bars, i, side in evs:
        for (t, s), cell in cells.items():
            tr = simulate(day_bars, i, side, t, s)
            if tr is not None:
                cell.trades.append(tr)
    return cells


# --- the search --------------------------------------------------------------------------
def _pct(x: float) -> str:
    return f"{x * 100:+.2f}%"


def search(db: str = "data/kite.db", cost: float | None = None) -> str:
    from datetime import timedelta
    from ..backtest.store import CandleStore
    from ..backtest.study import build_bars, round_trip_cost_frac
    from ..premarket.universe import load_universe
    from ..rules import load_rules

    cost = cost if cost is not None else round_trip_cost_frac(load_rules().config.costs)
    store = CandleStore(db)
    have = set(store.symbols("5minute"))
    syms = [s for s in load_universe() if s in have]
    cells: dict[str, dict[tuple[float, float], Cell]] = {name: {g: Cell(name, *g) for g in GEOMETRIES}
                                                           for name in [s[0] for s in SIGNALS] + ["RANDOM"]}
    for k, sym in enumerate(syms):  # one stock at a time: millions of bars never sit in memory together
        bars = build_bars(store.load("5minute", [sym]))
        for hid, _, fn in SIGNALS:
            for g, c in run_grid(events(bars, fn), hid).items():
                cells[hid][g].trades.extend(c.trades)
        for g, c in run_grid(random_events(bars, seed=3 + k), "RANDOM").items():
            cells["RANDOM"][g].trades.extend(c.trades)
        del bars
    all_days = sorted({t.day for c in cells["RANDOM"].values() for t in c.trades})
    hold_from = all_days[-1] - timedelta(days=365)
    dev_end = hold_from - timedelta(days=1)

    out = [f"Search for a high-win-rate intraday strategy: {len(syms)} stocks, {all_days[0]} .. {all_days[-1]}; "
           f"round-trip cost {cost:.3%} on every trade.",
           f"{len(SIGNALS)} signals x {len(GEOMETRIES)} target/stop geometries = {N_TESTS} tests -> bar: win >= {MIN_WIN:.0%}, "
           f"net > 0, day-clustered t >= {T_BAR}. Selected on DEVELOPMENT ({all_days[0]} .. {dev_end}); only qualifiers touch the "
           f"HOLDOUT ({hold_from} .. {all_days[-1]}).", ""]

    out.append("1) THE WIN-RATE TRAP: random entries (no skill at all), whole period. 'win' = trade profit > 0 after costs.")
    out.append("   rows = stop, columns = target:      " + "".join(f"{'target ' + format(t, '.1%'):>26}" for t in TARGETS))
    for s in STOPS:
        row = []
        for t in TARGETS:
            st = cells["RANDOM"][(t, s)].stats(cost)
            row.append(f"win {st['win']:>4.0%} net {_pct(st['net']):>7}")
        out.append(f"   stop {s:>5.1%}                          " + "".join(f"{r:>26}" for r in row))
    out.append("")

    out.append("2) Each signal on DEVELOPMENT data: win% / net per trade (t) for every geometry")
    qualifiers = []
    for hid, desc, _ in SIGNALS:
        out.append(f"   {hid} {desc}")
        out.append("      stop \\ target " + "".join(f"{format(t, '.1%'):>27}" for t in TARGETS))
        for s in STOPS:
            row = []
            for t in TARGETS:
                c = cells[hid][(t, s)]
                st = c.stats(cost, end=dev_end)
                row.append(f"{st['win']:>4.0%} {_pct(st['net']):>7} ({st['t']:>5.1f}) n={st['n']}")
                if c.qualifies(st):
                    qualifiers.append((hid, t, s, st))
            out.append(f"      {s:>5.1%}         " + "".join(f"{r:>27}" for r in row))
    out.append("")
    best_win = max(((cells[h][g].stats(cost, end=dev_end), h, g) for h, _, _ in SIGNALS for g in GEOMETRIES),
                   key=lambda x: x[0]["win"] if x[0]["n"] >= 200 else -1)
    st, h, g = best_win
    out.append(f"3) Highest win rate on development: {st['win']:.0%} ({h}, target {g[0]:.1%} / stop {g[1]:.1%}) "
               f"but net per trade {_pct(st['net'])} (t {st['t']:.1f}).")

    out.append(f"\n4) Candidates that clear the bar on DEVELOPMENT (win >= {MIN_WIN:.0%}, net > 0, t >= {T_BAR}): {len(qualifiers)}")
    for hid, t, s, st in qualifiers:
        c = cells[hid][(t, s)]
        h = c.stats(cost, start=hold_from)
        ok = h["net"] > 0 and h["win"] >= MIN_WIN and h["t"] >= 2.0
        out.append(f"   {hid} target {t:.1%} / stop {s:.1%}: dev win {st['win']:.0%} net {_pct(st['net'])} t {st['t']:.1f} | "
                   f"HOLDOUT win {h['win']:.0%} net {_pct(h['net'])} t {h['t']:.1f} n={h['n']} -> {'HOLDS' if ok else 'FAILS'}")
    if not qualifiers:
        out.append("   NONE. No signal x geometry combination reaches a 70% win rate with a significantly positive "
                   "average after costs, so nothing was taken to the holdout.")
    return "\n".join(out)


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="nse_trader.research.bracket_search")
    ap.add_argument("--db", default="data/kite.db")
    print(search(ap.parse_args(argv).db))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
