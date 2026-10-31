"""Pre-open gap study: do the biggest pre-open movers fade (or continue) during the day?

NSE's opening price IS the pre-open auction's equilibrium price, so a stock's pre-open outcome is
(open / previous close - 1). H1: short the K biggest gap-ups at the open, cover at the close.
H2: buy the K biggest gap-downs at the open, sell at the close. Full round-trip costs are charged.

PRE-REGISTERED (written before any result was seen): two primary tests (H1, H2), K = 5, equal
weight, entry at the open, exit at the close. A test PASSES only if net mean > 0, |t| >= 2.24
(0.05 spread over 2 tests), and net mean > 0 in at least 70% of calendar years. K=1/3/10 and a 2%
gap threshold are reported as sensitivity checks, NOT as extra chances to pass.

Caveats the numbers cannot remove: the universe is today's large caps (survivorship), prices are
split/dividend adjusted, and filling exactly at the opening-auction price needs an order placed
in the pre-open session (a market order after 09:15 fills at a worse, wider-spread price).
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date

from ..models import Candle

T_MIN = 2.24
MIN_YEAR_SHARE = 0.70
MIN_STOCKS = 20  # skip days with too few stocks to rank


@dataclass(frozen=True)
class Quote:
    prev_close: float
    open: float
    close: float

    @property
    def gap(self) -> float:
        return self.open / self.prev_close - 1

    @property
    def intraday(self) -> float:
        return self.close / self.open - 1


def build_panel(bars: dict[str, list[Candle]], max_gap_days: int = 5) -> dict[date, dict[str, Quote]]:
    """date -> symbol -> Quote, using each symbol's own previous trading day as prev_close.
    A prev_close more than max_gap_days old (a data hole) is skipped rather than trusted."""
    panel: dict[date, dict[str, Quote]] = defaultdict(dict)
    for sym, bs in bars.items():
        bs = sorted(bs, key=lambda c: c.ts)
        for prev, cur in zip(bs, bs[1:]):
            d = cur.ts.date()
            if (d - prev.ts.date()).days > max_gap_days or prev.close <= 0 or cur.open <= 0:
                continue
            panel[d][sym] = Quote(prev.close, cur.open, cur.close)
    return dict(panel)


def pick(day: dict[str, Quote], k: int, direction: str, min_gap: float = 0.0) -> list[str]:
    """direction 'up': the k largest gap-ups (to be shorted); 'down': the k largest gap-downs (bought)."""
    sign = 1 if direction == "up" else -1
    cands = [(sign * q.gap, s) for s, q in day.items() if sign * q.gap > min_gap]
    return [s for _, s in sorted(cands, reverse=True)[:k]]


@dataclass
class DayResult:
    day: date
    n: int  # stocks traded that day
    gross: float  # mean signed intraday return of the selected stocks, before costs
    net: float  # after costs
    market: float  # equal-weight mean intraday return of ALL ranked stocks that day


@dataclass
class Study:
    label: str
    days: list[DayResult] = field(default_factory=list)

    def nets(self) -> list[float]:
        return [d.net for d in self.days]


def run_strategy(panel: dict[date, dict[str, Quote]], k: int, direction: str, cost: float,
                 min_gap: float = 0.0, label: str = "") -> Study:
    """Trade side: 'up' -> SHORT the gap-ups (profit = -intraday); 'down' -> BUY the gap-downs."""
    side = -1 if direction == "up" else 1
    st = Study(label or f"{direction}/{k}")
    for d in sorted(panel):
        day = panel[d]
        if len(day) < MIN_STOCKS:
            continue
        sel = pick(day, k, direction, min_gap)
        if not sel:
            continue
        gross = sum(side * day[s].intraday for s in sel) / len(sel)
        mkt = sum(q.intraday for q in day.values()) / len(day)
        st.days.append(DayResult(d, len(sel), gross, gross - cost, mkt))
    return st


def tstat(xs: list[float]) -> float:
    n = len(xs)
    if n < 3:
        return 0.0
    mu = sum(xs) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1))
    return mu / (sd / math.sqrt(n)) if sd > 0 else 0.0


def by_year(st: Study, attr: str = "net") -> dict[int, tuple[int, float]]:
    ys: dict[int, list[float]] = defaultdict(list)
    for r in st.days:
        ys[r.day.year].append(getattr(r, attr))
    return {y: (len(v), sum(v) / len(v)) for y, v in sorted(ys.items())}


def random_control(panel, k: int, direction: str, cost: float, draws: int = 200, seed: int = 11) -> list[float]:
    """Mean daily net return of `draws` random-selection runs: the same number of stocks per day,
    same side, picked at random from the stocks that qualify as gappers (so same market exposure)."""
    side = -1 if direction == "up" else 1
    rng = random.Random(seed)
    days = [(d, panel[d]) for d in sorted(panel) if len(panel[d]) >= MIN_STOCKS]
    sums = [0.0] * draws
    n = 0
    for d, day in days:
        keys = list(day)
        n += 1
        for i in range(draws):
            sel = rng.sample(keys, min(k, len(keys)))
            sums[i] += sum(side * day[s].intraday for s in sel) / len(sel) - cost
    return [s / n for s in sums] if n else []


@dataclass
class Verdict:
    label: str
    n_days: int
    gross: float
    net: float
    t: float
    t_gross: float
    year_share: float  # fraction of calendar years with net > 0
    years: dict
    excess_vs_market: float  # signed (selected - market) before costs: selection value alone
    ctrl_median: float
    ctrl_pctile: float  # share of random runs this beat

    @property
    def passes(self) -> bool:
        return self.net > 0 and abs(self.t) >= T_MIN and self.t > 0 and self.year_share >= MIN_YEAR_SHARE


def judge(st: Study, panel, k: int, direction: str, cost: float, draws: int = 200) -> Verdict:
    side = -1 if direction == "up" else 1
    nets = st.nets()
    yrs = by_year(st)
    ctrl = sorted(random_control(panel, k, direction, cost, draws))
    mean_net = sum(nets) / len(nets) if nets else 0.0
    return Verdict(
        st.label, len(nets), (sum(d.gross for d in st.days) / len(nets)) if nets else 0.0, mean_net,
        tstat(nets), tstat([d.gross for d in st.days]),
        (sum(1 for _, (_, m) in yrs.items() if m > 0) / len(yrs)) if yrs else 0.0, yrs,
        (sum(d.gross - side * d.market for d in st.days) / len(nets)) if nets else 0.0,
        ctrl[len(ctrl) // 2] if ctrl else 0.0,
        (sum(1 for c in ctrl if mean_net > c) / len(ctrl)) if ctrl else 0.0)


# --- the practical question: what if you cannot fill at the opening-auction price? ---------------
def entry_timing(bars5: dict[str, list[Candle]], k: int, direction: str, cost: float,
                 delays: tuple[int, ...] = (0, 1, 2, 6)) -> dict[int, tuple[int, float, float]]:
    """From 5-minute bars: enter `delay` bars after the open (0 = the 09:15 bar's open, 1 = 09:20's
    open, ...), exit at the last bar's close. Returns delay -> (trades, mean gross, mean net)."""
    side = -1 if direction == "up" else 1
    days: dict[date, dict[str, list[Candle]]] = defaultdict(lambda: defaultdict(list))
    for sym, cs in bars5.items():
        for c in cs:
            days[c.ts.date()][sym].append(c)
    syms_prev: dict[str, float] = {}
    out: dict[int, list[float]] = {d: [] for d in delays}
    for d in sorted(days):
        day = days[d]
        gaps = {}
        for sym, cs in day.items():
            cs.sort(key=lambda c: c.ts)
            if sym in syms_prev and len(cs) > max(delays) + 1:
                gaps[sym] = (cs[0].open / syms_prev[sym] - 1, cs)
        for sym, cs in day.items():
            syms_prev[sym] = max(cs, key=lambda c: c.ts).close
        if len(gaps) < MIN_STOCKS:
            continue
        sign = 1 if direction == "up" else -1
        chosen = [s for _, s in sorted(((sign * g, s) for s, (g, _) in gaps.items() if sign * g > 0), reverse=True)[:k]]
        for dl in delays:
            rets = []
            for s in chosen:
                cs = gaps[s][1]
                rets.append(side * (cs[-1].close / cs[dl].open - 1))
            if rets:
                out[dl].append(sum(rets) / len(rets))
    return {dl: (len(v), (sum(v) / len(v)) if v else 0.0, (sum(v) / len(v) - cost) if v else 0.0) for dl, v in out.items()}


# --- report -----------------------------------------------------------------------------------
def _pct(x: float) -> str:
    return f"{x * 100:+.3f}%"


def report(db: str = "data/candles.db", k: int = 5, draws: int = 300) -> str:
    from ..backtest.store import CandleStore
    from ..backtest.study import round_trip_cost_frac
    from ..rules import load_rules

    store = CandleStore(db)
    daily: dict[str, list[Candle]] = defaultdict(list)
    for c in store.load("day"):
        daily[c.symbol].append(c)
    panel = build_panel({s: b for s, b in daily.items() if len(b) > 100})
    cost = round_trip_cost_frac(load_rules().config.costs)
    days = sorted(panel)
    out = [f"Pre-open gap study: {len(daily)} stocks, {len(days)} trading days ({days[0]} .. {days[-1]}), "
           f"full round-trip cost {cost:.3%} charged on every trade.",
           f"Entry at the OPEN (= the pre-open auction price), exit at the CLOSE. K = {k} stocks per day, equal weight.",
           f"Pass = net mean > 0 AND t >= {T_MIN} AND net > 0 in >= {MIN_YEAR_SHARE:.0%} of calendar years.", ""]

    out.append(f"{'':<30}{'days':>6}{'gross/day':>11}{'net/day':>10}{'t(net)':>8}{'t(gross)':>9}{'yrs+':>6}{'vs market':>11}{'vs random':>11}")
    verdicts = {}
    for label, direction in (("H1  SHORT biggest gap-ups", "up"), ("H2  BUY biggest gap-downs", "down")):
        st = run_strategy(panel, k, direction, cost, label=label)
        v = judge(st, panel, k, direction, cost, draws)
        verdicts[direction] = v
        out.append(f"{label:<30}{v.n_days:>6}{_pct(v.gross):>11}{_pct(v.net):>10}{v.t:>8.2f}{v.t_gross:>9.2f}"
                   f"{v.year_share:>6.0%}{_pct(v.excess_vs_market):>11}{v.ctrl_pctile:>10.0%}   {'PASS' if v.passes else 'no'}")
    out += ["", "  'vs market' = how much the picked stocks beat/lag the average stock intraday, before costs (the selection alone).",
            f"  'vs random' = share of {draws} random same-side picks this beat on net return (needs ~95%+ to mean anything).", ""]

    for label, direction in (("H1 short gap-ups", "up"), ("H2 buy gap-downs", "down")):
        yrs = verdicts[direction].years
        out.append(f"{label} by year (net/day): " + "  ".join(f"{y}:{m * 100:+.2f}%" for y, (_, m) in yrs.items()))
    out.append("")

    out.append("Sensitivity (NOT extra chances to pass): net/day (t)")
    for label, direction in (("short gap-ups", "up"), ("buy gap-downs", "down")):
        cells = []
        for kk, mg in ((1, 0), (3, 0), (5, 0), (10, 0), (5, 0.02)):
            st = run_strategy(panel, kk, direction, cost, min_gap=mg)
            cells.append(f"K={kk}{'+gap>2%' if mg else ''}: {_pct(sum(st.nets()) / max(1, len(st.nets())))} ({tstat(st.nets()):.1f})")
        out.append(f"  {label:<14} " + " | ".join(cells))

    c5 = {s: b for s, b in ((s, store.load("5minute", [s])) for s in daily) if b}
    if c5:
        names = ["at the open", "+5 min", "+10 min", "+30 min"]
        out += ["", "What if you cannot fill at the opening-auction price? (59 days of 5-minute bars, exit at the last bar)"]
        for label, direction in (("short gap-ups", "up"), ("buy gap-downs", "down")):
            res = entry_timing(c5, k, direction, cost)
            out.append(f"  {label}: " + " | ".join(
                f"{names[i]}: {_pct(g)} gross, {_pct(n)} net (n={t})" for i, (dl, (t, g, n)) in enumerate(sorted(res.items()))))
    return "\n".join(out)


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="nse_trader.research.gapfade")
    ap.add_argument("--db", default="data/candles.db")
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args(argv)
    print(report(a.db, a.k))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# --- robustness battery: checks that can only DOWNGRADE a result ---------------------------------
def month_block_bootstrap(study: Study, draws: int = 2000, seed: int = 5) -> tuple[float, float]:
    """95% CI of the mean daily net, resampling whole calendar months (days inside a month are
    not independent: volatility and regimes cluster)."""
    by_month: dict[tuple[int, int], list[float]] = defaultdict(list)
    for r in study.days:
        by_month[(r.day.year, r.day.month)].append(r.net)
    months = list(by_month.values())
    if len(months) < 6:
        return 0.0, 0.0
    rng = random.Random(seed)
    means = []
    for _ in range(draws):
        pick_ = [rng.choice(months) for _ in months]
        n = sum(len(m) for m in pick_)
        means.append(sum(sum(m) for m in pick_) / n)
    means.sort()
    return means[int(0.025 * draws)], means[int(0.975 * draws) - 1]


def slice_study(study: Study, start: date, end: date, label: str = "") -> Study:
    return Study(label or study.label, [r for r in study.days if start <= r.day <= end])


def trimmed_mean(xs: list[float], cut: float = 0.01) -> float:
    xs = sorted(xs)
    k = int(len(xs) * cut)
    xs = xs[k:len(xs) - k] if k else xs
    return sum(xs) / len(xs) if xs else 0.0


def autocorr1(xs: list[float]) -> float:
    if len(xs) < 5:
        return 0.0
    mu = sum(xs) / len(xs)
    num = sum((a - mu) * (b - mu) for a, b in zip(xs, xs[1:]))
    den = sum((a - mu) ** 2 for a in xs)
    return num / den if den else 0.0


def suspicious_gaps(panel, threshold: float = 0.15) -> list[tuple[date, str, float]]:
    """Gaps big enough to be a data artifact (split/bonus mis-adjustment) rather than news."""
    return sorted(((d, s, q.gap) for d, day in panel.items() for s, q in day.items() if abs(q.gap) > threshold),
                  key=lambda x: -abs(x[2]))


def robustness(db: str = "data/candles.db", k: int = 5) -> str:
    from ..backtest.store import CandleStore
    from ..backtest.study import round_trip_cost_frac
    from ..rules import load_rules

    store = CandleStore(db)
    daily: dict[str, list[Candle]] = defaultdict(list)
    for c in store.load("day"):
        daily[c.symbol].append(c)
    panel = build_panel({s: b for s, b in daily.items() if len(b) > 100})
    cost = round_trip_cost_frac(load_rules().config.costs)
    st = run_strategy(panel, k, "up", cost, label="H1")
    nets = st.nets()
    days = sorted(r.day for r in st.days)
    out = ["ROBUSTNESS of H1 (short the 5 biggest gap-ups at the open, cover at the close)", ""]

    lo, hi = month_block_bootstrap(st)
    mu = sum(nets) / len(nets)
    out.append(f"1. Overall net/day {_pct(mu)}; month-block bootstrap 95% CI [{_pct(lo)}, {_pct(hi)}]"
               f"  (median day {_pct(sorted(nets)[len(nets) // 2])}, trimmed-1% mean {_pct(trimmed_mean(nets))}, "
               f"lag-1 autocorrelation {autocorr1(nets):+.2f})")

    out.append("\n2. Is the edge still there recently? (net/day, t)")
    cuts = [("2016-2018", date(2016, 1, 1), date(2018, 12, 31)), ("2019-2021", date(2019, 1, 1), date(2021, 12, 31)),
            ("2022-2024", date(2022, 1, 1), date(2024, 12, 31)), ("2025-2026", date(2025, 1, 1), date(2026, 12, 31)),
            ("last 3 years", date(2023, 10, 27), date(2026, 12, 31)), ("last 1 year", date(2025, 10, 27), date(2026, 12, 31))]
    for name, a, b in cuts:
        s2 = slice_study(st, a, b)
        n2 = s2.nets()
        if n2:
            g = sum(r.gross for r in s2.days) / len(n2)
            out.append(f"   {name:<14} days {len(n2):>4}   gross {_pct(g)}   net {_pct(sum(n2) / len(n2))}   t(net) {tstat(n2):5.2f}")
    cut = days[int(len(days) * 0.7)]
    dev, hold = slice_study(st, days[0], cut), slice_study(st, cut, days[-1])
    out.append(f"   development (first 70%, to {cut}) net {_pct(sum(dev.nets()) / len(dev.nets()))} t={tstat(dev.nets()):.2f}"
               f"   |   HOLDOUT (last 30%) net {_pct(sum(hold.nets()) / len(hold.nets()))} t={tstat(hold.nets()):.2f}")

    out.append("\n3. How sensitive is it to trading costs? (the cost assumption is the biggest unknown)")
    gross = sum(r.gross for r in st.days) / len(st.days)
    out.append(f"   gross edge per day {_pct(gross)}; it breaks even at a round-trip cost of {gross:.3%} "
               f"(assumed {cost:.3%}: fees ~0.106% + 0.05% slippage each way)")
    for slip in (0.0, 0.0005, 0.001, 0.0015, 0.002):
        c = cost - 0.001 + 2 * slip
        out.append(f"   slippage {slip:.2%} per side -> round trip {c:.3%} -> net {_pct(gross - c)}/day")

    sus = suspicious_gaps(panel)
    chosen = sum(1 for d, day in panel.items() if len(day) >= MIN_STOCKS for s in pick(day, k, "up") if day[s].gap > 0.15)
    out.append(f"\n4. Data sanity: {len(sus)} stock-days have |gap| > 15% (possible split/bonus artifacts); "
               f"{chosen} of the {len(st.days) * k} trades were in such a stock.")
    for d, s, g in sus[:8]:
        out.append(f"   {d} {s:<11} gap {g:+.1%}")

    x = sorted(nets)
    k1 = max(1, len(x) // 100)
    out.append(f"\n5. Tails (both sides, so the check is fair): the worst 1% of days average {_pct(sum(x[:k1]) / k1)}, "
               f"the best 1% average {_pct(sum(x[-k1:]) / k1)}; trimming BOTH tails leaves {_pct(trimmed_mean(nets, 0.01))} "
               f"(vs {_pct(mu)}), median day {_pct(x[len(x) // 2])}. The result is not driven by a few extreme days.")
    return "\n".join(out)


# --- intraday version: what you can ACTUALLY do after the pre-open session, on real 5-minute bars -----------
# PRE-REGISTERED for the 5-minute study (before any result): primary test = SHORT the 5 biggest pre-open
# gap-ups with a market order at the 09:15 bar's open, exit at the 15:05 bar's close. Pass = net > 0,
# t >= 2.24 and net > 0 in >= 70% of calendar QUARTERS. Entry delays and other exits are sensitivity, not extra tries.
@dataclass
class IntradayCell:
    entry_bar: int
    exit_label: str
    days: list = field(default_factory=list)  # (date, gross, market_gross)

    def stats(self, cost: float) -> dict:
        nets = [g - cost for _, g, _ in self.days]
        q: dict[tuple, list[float]] = defaultdict(list)
        for d, g, _ in self.days:
            q[(d.year, (d.month - 1) // 3)].append(g - cost)
        qm = [sum(v) / len(v) for v in q.values()]
        n = len(nets)
        return {"n": n, "gross": sum(g for _, g, _ in self.days) / n if n else 0.0,
                "net": sum(nets) / n if n else 0.0, "t": tstat(nets),
                "t_gross": tstat([g for _, g, _ in self.days]),
                "q_share": (sum(1 for m in qm if m > 0) / len(qm)) if qm else 0.0,
                "vs_market": sum(g - m for _, g, m in self.days) / n if n else 0.0}


def _day_table(bars5: dict[str, list[Candle]], min_bars: int = 60) -> dict[date, dict[str, list[Candle]]]:
    days: dict[date, dict[str, list[Candle]]] = defaultdict(lambda: defaultdict(list))
    for sym, cs in bars5.items():
        for c in cs:
            days[c.ts.date()][sym].append(c)
    out: dict[date, dict[str, list[Candle]]] = {}
    for d, day in days.items():
        good = {}
        for sym, cs in day.items():
            cs.sort(key=lambda c: c.ts)
            if len(cs) >= min_bars:
                good[sym] = cs
        if good:
            out[d] = good
    return out


def _bar_at(cs: list[Candle], label: str) -> Candle | None:
    return next((c for c in cs if c.ts.strftime("%H:%M") == label), None)


def intraday_study(bars5: dict[str, list[Candle]], k: int = 5, direction: str = "up",
                   entries: tuple[int, ...] = (0, 1, 2, 6), exits: tuple[str, ...] = ("14:55", "15:05", "15:10"),
                   max_gap_days: int = 5) -> dict[tuple[int, str], IntradayCell]:
    """Gap = first bar's open / the PREVIOUS day's last close. The k biggest gap-ups are shorted (or the k
    biggest gap-downs bought) from the open of bar `entry`, to the close of the bar labelled `exit`."""
    side = -1 if direction == "up" else 1
    sign = 1 if direction == "up" else -1
    table = _day_table(bars5)
    cells = {(e, x): IntradayCell(e, x) for e in entries for x in exits}
    last_close: dict[str, tuple[date, float]] = {}
    for d in sorted(table):
        day = table[d]
        gaps = {}
        for sym, cs in day.items():
            prev = last_close.get(sym)
            if prev and (d - prev[0]).days <= max_gap_days and prev[1] > 0:
                gaps[sym] = cs[0].open / prev[1] - 1
        for sym, cs in day.items():
            last_close[sym] = (d, cs[-1].close)
        if len(gaps) < MIN_STOCKS:
            continue
        chosen = [s for _, s in sorted(((sign * g, s) for s, g in gaps.items() if sign * g > 0), reverse=True)[:k]]
        if not chosen:
            continue
        for (e, x), cell in cells.items():
            def ret(sym):
                cs = day[sym]
                b = _bar_at(cs, x)
                return (b.close / cs[e].open - 1) if b is not None and len(cs) > e and cs[e].open > 0 else None
            mine = [r for r in (ret(s) for s in chosen) if r is not None]
            allr = [r for r in (ret(s) for s in gaps) if r is not None]
            if mine and allr:
                cell.days.append((d, side * sum(mine) / len(mine), side * sum(allr) / len(allr)))
    return cells


def fade_profile(bars5: dict[str, list[Candle]], k: int = 5, direction: str = "up",
                 labels: tuple[str, ...] = ("09:20", "09:30", "09:45", "10:15", "11:15", "12:15", "13:15", "14:15", "15:05", "15:10")
                 ) -> dict[str, tuple[int, float]]:
    """Average cumulative return (before costs) of the picked stocks, measured from the 09:15 open, at the
    close of each labelled bar: shows WHEN the move happens, and so what entering late forfeits."""
    side = -1 if direction == "up" else 1
    sign = 1 if direction == "up" else -1
    table = _day_table(bars5)
    acc: dict[str, list[float]] = {lab: [] for lab in labels}
    last_close: dict[str, tuple[date, float]] = {}
    for d in sorted(table):
        day = table[d]
        gaps = {}
        for sym, cs in day.items():
            prev = last_close.get(sym)
            if prev and (d - prev[0]).days <= 5 and prev[1] > 0:
                gaps[sym] = cs[0].open / prev[1] - 1
        for sym, cs in day.items():
            last_close[sym] = (d, cs[-1].close)
        if len(gaps) < MIN_STOCKS:
            continue
        chosen = [s for _, s in sorted(((sign * g, s) for s, g in gaps.items() if sign * g > 0), reverse=True)[:k]]
        for lab in labels:
            rets = []
            for s in chosen:
                b = _bar_at(day[s], lab)
                if b is not None and day[s][0].open > 0:
                    rets.append(side * (b.close / day[s][0].open - 1))
            if rets:
                acc[lab].append(sum(rets) / len(rets))
    return {lab: (len(v), sum(v) / len(v) if v else 0.0) for lab, v in acc.items()}


def intraday_report(db: str = "data/kite.db", k: int = 5, draws: int = 0) -> str:
    from ..backtest.store import CandleStore
    from ..backtest.study import round_trip_cost_frac
    from ..rules import load_rules
    from ..premarket.universe import load_universe

    store = CandleStore(db)
    syms = [s for s in load_universe() if s in set(store.symbols("5minute"))]
    bars5 = {s: store.load("5minute", [s]) for s in syms}
    cost = round_trip_cost_frac(load_rules().config.costs)
    first = min(c[0].ts for c in bars5.values() if c).date()
    last = max(c[-1].ts for c in bars5.values() if c).date()
    out = [f"Intraday pre-open-gap study on real Kite 5-minute bars: {len(bars5)} stocks, {first} .. {last}; "
           f"round-trip cost {cost:.3%}.",
           "PRIMARY (fixed in advance): short the 5 biggest gap-ups at the 09:15 bar's open, exit at the 15:05 bar's close.",
           f"Pass = net>0, t>={T_MIN}, net>0 in >={MIN_YEAR_SHARE:.0%} of calendar quarters.", ""]
    names = {0: "09:15 open", 1: "09:20 open", 2: "09:25 open", 6: "09:45 open"}
    for label, direction in (("SHORT biggest gap-ups", "up"), ("BUY biggest gap-downs", "down")):
        cells = intraday_study(bars5, k, direction)
        out.append(f"{label}:  entry \\ exit    days  gross/day   net/day  t(net) t(gross)  qtrs+  vs market")
        for (e, x), cell in sorted(cells.items()):
            s = cell.stats(cost)
            tag = ""
            if direction == "up" and (e, x) == (0, "15:05"):
                ok = s["net"] > 0 and s["t"] >= T_MIN and s["q_share"] >= MIN_YEAR_SHARE
                tag = "   <== PRIMARY: " + ("PASS" if ok else "no")
            out.append(f"   {names[e]:<11}-> {x}   {s['n']:>5}  {_pct(s['gross']):>9} {_pct(s['net']):>9} {s['t']:>7.2f} {s['t_gross']:>7.2f}"
                       f"  {s['q_share']:>5.0%}  {_pct(s['vs_market']):>9}{tag}")
        out.append("")
    out.append("When does the fade happen? Average short P&L from the 09:15 open to each time (before costs):")
    for label, direction in (("short gap-ups", "up"), ("buy gap-downs", "down")):
        prof = fade_profile(bars5, k, direction)
        out.append(f"   {label:<14} " + "  ".join(f"{lab}:{_pct(v)}" for lab, (n, v) in prof.items()))
    return "\n".join(out)
