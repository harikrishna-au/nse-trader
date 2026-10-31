"""Backtest CLI.

  python -m nse_trader.backtest fetch                 # download ~60 days of 5m NSE bars (Yahoo)
  python -m nse_trader.backtest run                   # ORB vs controls, with stress tests
  python -m nse_trader.backtest walkforward           # out-of-sample evaluation
"""
from __future__ import annotations

import argparse
import statistics
from dataclasses import replace

from ..premarket.universe import DEFAULT as DEFAULT_UNIVERSE
from ..premarket.universe import load_universe
from ..rules import DEFAULT_RULES, load_rules
from ..strategies.controls import RandomEntry
from ..strategies.ema_rsi import EmaRsi
from ..strategies.orb import ORB
from .metrics import Summary
from .runner import AtrGapSelector, daily_bars, run_backtest
from .store import CandleStore
from .study import HYPOTHESES, PRIMARY, T_MIN, build_bars, round_trip_cost_frac, run_study
from .walkforward import walk_forward
from .yahoo import fetch_yahoo, quality_report

INTERVAL = "5minute"


def row(label: str, s: Summary) -> str:
    pf = "inf" if s.profit_factor == float("inf") else f"{s.profit_factor:.2f}"
    flag = "EDGE>0" if s.edge_distinguishable else "no proven edge"
    return (f"{label:<34}{s.trades:>6}{s.win_rate:>7.0%}{s.net:>11,.0f}{s.gross:>11,.0f}"
            f"{s.costs:>9,.0f}{s.avg_net:>9.1f} [{s.ci_low:>6.1f},{s.ci_high:>6.1f}]"
            f"{pf:>7}{s.max_drawdown:>9,.0f}{s.sharpe_daily:>7.2f}  {flag}")


HEADER = (f"{'':<34}{'trades':>6}{'win%':>7}{'net Rs':>11}{'gross Rs':>11}{'costs':>9}"
          f"{'avg/trade (95% CI)':>27}{'PF':>7}{'maxDD':>9}{'Sharpe':>7}")


def cmd_fetch(a, rules) -> None:
    symbols = list(load_universe(rules.universe_file or DEFAULT_UNIVERSE))
    if a.limit:
        symbols = symbols[: a.limit]
    print(f"Fetching {len(symbols)} symbols from Yahoo (5m, last ~{a.days} days)...")
    data = fetch_yahoo(symbols, days=a.days)
    store = CandleStore(a.db)
    total = 0
    for sym, cs in data.items():
        total += store.upsert(INTERVAL, cs)
    allc = store.load(INTERVAL)
    q = quality_report(allc)
    days = sorted({c.ts.date() for c in allc})
    print(f"Stored {total} candles for {len(data)} symbols, {len(days)} days "
          f"({days[0]} .. {days[-1]}).")
    print(f"Quality: {q['short_days']} of {q['symbol_days']} symbol-days have missing bars; "
          f"{q['zero_volume_first_bar']} have a zero-volume first bar (Yahoo quirk; prices fine).\n"
          f"         {q['missing_closing_bars']} end before 15:20 (missing closing bars; the backtest "
          f"force-closes those at the last price).")


def load(a):
    candles = CandleStore(a.db).load(INTERVAL)
    if not candles:
        raise SystemExit("No candles stored. Run: python -m nse_trader.backtest fetch")
    return candles


def factories(rules, name: str):
    """(strategy factory, random-control factory with matching risk geometry, label)."""
    if name == "orb":
        o = rules.orb
        return (lambda: [o.build()],
                lambda seed: [RandomEntry(o.range_candles, o.rr, seed)], "ORB")
    e = rules.ema_rsi
    return (lambda: [e.build()],
            lambda seed: [RandomEntry(rr=e.rr, seed=seed, atr_mult=e.atr_mult,
                                      atr_period=e.atr_period)], "EMA/RSI")


def cmd_run(a, rules) -> None:
    candles = load(a)
    cfg = rules.config
    selector = AtrGapSelector(daily_bars(candles), rules.premarket.final_n,
                              rules.premarket.stage1_n, rules.premarket.atr_period,
                              rules.premarket.weights)
    mk, mk_ctrl, label = factories(rules, a.strategy)
    gate = rules.filters.wrap  # the volume/VWAP gate from rules.yaml (identity if disabled)

    print(f"\n{len(candles):,} candles, {len({c.symbol for c in candles})} symbols. "
          f"Capital Rs {cfg.risk.starting_capital:,.0f}. All figures after costs unless 'gross'.\n")
    print(HEADER)
    print(row(f"{label}, all stocks", run_backtest(candles, cfg, mk()).summary))

    variants = [("plain", lambda: mk(), lambda seed: mk_ctrl(seed))]
    if rules.filters.spec is not None:
        variants.append(("+ volume/VWAP gate", lambda: [gate(s) for s in mk()],
                         lambda seed: [gate(s) for s in mk_ctrl(seed)]))
    nocost = replace(cfg, costs=replace(cfg.costs, brokerage_pct=0, brokerage_cap=0, stt_sell_pct=0,
                                        exchange_txn_pct=0, sebi_pct=0, stamp_buy_pct=0, gst_pct=0,
                                        slippage_pct=0))
    slip2 = replace(cfg, costs=replace(cfg.costs, slippage_pct=cfg.costs.slippage_pct * 2))
    verdicts = []
    for vname, build, build_ctrl in variants:
        res = run_backtest(candles, cfg, build(), selector)
        print(row(f"{label} {vname}, selector", res.summary))
        print(row("  same, ZERO costs (theory)", run_backtest(candles, nocost, build(), selector).summary))
        print(row("  same, 2x slippage", run_backtest(candles, slip2, build(), selector).summary))
        nets = []
        for seed in range(a.seeds):
            r = run_backtest(candles, cfg, build_ctrl(seed), selector)
            nets.append(r.summary.net)
            if seed == 0:
                print(row(f"  random control {vname} (seed 0)", r.summary))
        beat = sum(res.summary.net > n for n in nets)
        print(f"  vs {a.seeds} random controls with the same gate: median net Rs "
              f"{statistics.median(nets):,.0f}, range [{min(nets):,.0f}, {max(nets):,.0f}]; "
              f"{label} {vname} beat {beat}/{a.seeds} (needs ~95%+).\n")
        verdicts.append((vname, res.summary, beat, res.forced_closes))
    for vname, s_, beat, forced in verdicts:
        print(f"{vname}: {s_.trades} trades over {s_.days} days, forced EOD closes {forced}")
    print("\nShort samples produce convincing-looking noise; treat any result here as a "
          "hypothesis, not proof.")


def cmd_walkforward(a, rules) -> None:
    candles = load(a)
    cfg = rules.config
    selector = AtrGapSelector(daily_bars(candles), rules.premarket.final_n,
                              rules.premarket.stage1_n, rules.premarket.atr_period,
                              rules.premarket.weights)
    if a.strategy == "orb":
        spec = {"range_candles": [2, 3, 6], "rr": [1.0, 1.5, 2.0, 3.0]}
        build = lambda p: [rules.filters.wrap(ORB(p["range_candles"], p["rr"], rules.orb.last_entry))]
    else:  # deliberately small grid: more combinations = more false discoveries
        e = rules.ema_rsi
        spec = {"fast": [5, 9], "slow": [21, 30], "rr": [1.5, 2.5]}
        build = lambda p: [rules.filters.wrap(EmaRsi(
            p["fast"], p["slow"], e.rsi_period, e.rsi_long, e.rsi_short, e.atr_period, e.atr_mult,
            p["rr"], e.first_entry, e.last_entry, e.max_trades))]
    res = walk_forward(candles, cfg, spec, build, selector, a.train, a.test)
    if not res.folds:
        raise SystemExit("Not enough usable days for even one fold; fetch more history or "
                         "reduce --train/--test.")
    print(f"\nWalk-forward: train {a.train} days, test {a.test} days, "
          f"grid {sum(1 for _ in __import__('itertools').product(*spec.values()))} combos\n")
    print(HEADER)
    for i, f in enumerate(res.folds, 1):
        print(f"fold {i}: best params {f.params}  (train {f.train_days[0]}..{f.train_days[-1]})")
        print(row("  in-sample (train)", f.train))
        print(row("  OUT-OF-SAMPLE (test)", f.test))
    print()
    print(row("ALL OUT-OF-SAMPLE combined", res.oos))
    print(f"\nIn-sample avg Rs/day {res.is_avg_per_day:,.0f}  vs  out-of-sample {res.oos_avg_per_day:,.0f}. "
          f"A big drop is the signature of overfitting.")


def cmd_study(a, rules) -> None:
    candles = load(a)
    cost = round_trip_cost_frac(rules.config.costs)
    bars = build_bars(candles)
    results = run_study(bars, cost)
    n_tests = (len(HYPOTHESES) - 1) * len(PRIMARY)
    print(f"\nEvent study: {len(candles):,} candles, {len(bars)} symbols. Entry = next bar open; "
          f"round-trip cost incl. slippage = {cost:.3%}.\n"
          f"Pass = net>0 AND day-clustered |t|>={T_MIN} AND positive in every month "
          f"(counted over {n_tests} primary tests). H0 is the untouched reference.\n")
    print(f"{'':<4}{'signal':<58}{'hold':>5}{'events':>8}{'days':>6}{'gross%':>8}{'net%':>8}"
          f"{'win%':>6}{'t(net)':>8}{'t(gross)':>9}  months(net%)       verdict")
    for r in results:
        if r.horizon not in PRIMARY and not a.all_horizons:
            continue
        months = " ".join(f"{m[1] * 100:+.2f}" for _, m in sorted(r.months.items()) if m[0] >= 5)
        verdict = "" if r.hid == "H0" else ("PASS" if r.passes else "-")
        print(f"{r.hid:<4}{r.desc:<58}{str(r.horizon):>5}{r.n:>8}{r.days:>6}{r.gross * 100:>8.3f}"
              f"{r.net * 100:>8.3f}{r.win:>6.0%}{r.t:>8.2f}{r.t_gross:>9.2f}  {months:<20}{verdict}")
    passed = [r for r in results if r.hid != "H0" and r.horizon in PRIMARY and r.passes]
    print(f"\n{len(passed)} of {n_tests} primary tests pass. "
          + ("NONE show a tradable edge on this sample." if not passed else
             "Passing results still need a fresh out-of-sample period before they are believed."))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="nse_trader.backtest")
    ap.add_argument("--db", default="data/candles.db")
    ap.add_argument("--rules", default=str(DEFAULT_RULES))
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--days", type=int, default=59)
    f.add_argument("--limit", type=int, default=0, help="only the first N symbols (testing)")
    r = sub.add_parser("run")
    r.add_argument("--seeds", type=int, default=30)
    r.add_argument("--strategy", choices=["orb", "ema_rsi"], default="ema_rsi")
    st = sub.add_parser("study")
    st.add_argument("--all-horizons", action="store_true")
    w = sub.add_parser("walkforward")
    w.add_argument("--strategy", choices=["orb", "ema_rsi"], default="ema_rsi")
    w.add_argument("--train", type=int, default=20)
    w.add_argument("--test", type=int, default=10)
    a = ap.parse_args(argv)
    rules = load_rules(a.rules)
    {"fetch": cmd_fetch, "run": cmd_run, "walkforward": cmd_walkforward,
     "study": cmd_study}[a.cmd](a, rules)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
