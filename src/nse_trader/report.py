"""Cumulative forward-test report from the verified ledger.

  python -m nse_trader.report [--runs-dir runs]
"""
from __future__ import annotations

import argparse
import math
import statistics
import sys
from datetime import date

from .backtest.metrics import summarize
from .journal import load_summaries, trade_from_dict, verify_ledger


def trades_needed(nets: list[float]) -> int | None:
    """Trades needed for a 95% CI half-width to shrink below |mean|, at the observed
    spread. None if the mean is not positive (no sample size confirms a profit)."""
    if len(nets) < 2:
        return None
    mean, sd = statistics.fmean(nets), statistics.stdev(nets)
    if mean <= 0 or sd == 0:
        return None
    return math.ceil((1.96 * sd / mean) ** 2)


def build_report(runs_dir: str, capital: float) -> tuple[str, int]:
    problems = verify_ledger(runs_dir)
    if problems:
        return "LEDGER INTEGRITY PROBLEMS (do not trust this record):\n  " + "\n  ".join(problems), 2
    summaries = load_summaries(runs_dir)
    if not summaries:
        return f"No days recorded yet in {runs_dir}/ledger.jsonl", 0
    trades = [trade_from_dict(t) for s in summaries for t in s["trades"]]
    days = [date.fromisoformat(s["date"]) for s in summaries]
    s = summarize(trades, days, capital)
    modes = sorted({x["mode"] for x in summaries})
    rules_versions = len({x["rules_sha256"] for x in summaries})
    code_versions = len({x["code_sha256"] for x in summaries})
    nets = [t.net_pnl for t in trades]
    need = trades_needed(nets)

    lines = [
        f"Forward record: {days[0]} .. {days[-1]}  ({len(days)} days recorded, modes: {', '.join(modes)})",
        "Ledger verified intact.",
        f"Rules versions in this record: {rules_versions}; code versions: {code_versions}"
        + ("  <- the strategy changed during the record; judge each version separately"
           if rules_versions > 1 or code_versions > 1 else ""),
        "",
        f"Trades          {s.trades}   (win rate {s.win_rate:.0%}, profit factor "
        f"{'inf' if s.profit_factor == math.inf else f'{s.profit_factor:.2f}'})",
        f"Net P&L         Rs {s.net:,.0f}   ({s.ret_pct:+.2%} of Rs {capital:,.0f})",
        f"Gross / costs   Rs {s.gross:,.0f} / Rs {s.costs:,.0f}",
        f"Avg per trade   Rs {s.avg_net:,.1f}   95% CI [{s.ci_low:,.1f}, {s.ci_high:,.1f}]",
        f"Max drawdown    Rs {s.max_drawdown:,.0f}",
        "",
    ]
    if s.trades < 100:
        lines.append(f"Only {s.trades} trades: far too few to conclude anything. Treat every number above as noise.")
    elif s.edge_distinguishable:
        lines.append("The 95% CI is above zero. Encouraging, but confirm on a fresh period before trusting it.")
    elif s.ci_high < 0:
        lines.append("The 95% CI is entirely below zero: the strategy is losing money after costs.")
    else:
        lines.append("The 95% CI spans zero: no profit (or loss) is established yet.")
    if need is not None:
        lines.append(f"At the current average and spread, about {need} trades are needed to be 95% sure "
                     f"the average is positive ({max(0, need - s.trades)} more).")
    elif s.trades >= 2:
        lines.append("The average per trade is not positive, so no amount of extra trades would confirm a profit.")
    return "\n".join(lines), 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="nse_trader.report")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--capital", type=float, default=None, help="default: from the latest recorded rules")
    a = ap.parse_args(argv)
    capital = a.capital
    if capital is None:
        import yaml
        sums = load_summaries(a.runs_dir)
        capital = float(yaml.safe_load(sums[-1]["rules_text"])["capital"]["starting"]) if sums else 100_000.0
    text, code = build_report(a.runs_dir, capital)
    print(text)
    return code


if __name__ == "__main__":
    sys.exit(main())
