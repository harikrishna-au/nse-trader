"""Walk-forward evaluation: pick parameters on a training window, judge them ONLY on
the following unseen window, roll forward. The in-sample vs out-of-sample gap is the
overfitting meter."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from itertools import product
from typing import Callable

from ..config import Config
from ..models import Candle, Trade
from ..strategies.base import Strategy
from .metrics import Summary, summarize
from .runner import AtrGapSelector, run_backtest


@dataclass
class Fold:
    train_days: list[date]
    test_days: list[date]
    params: dict
    train: Summary
    test: Summary
    test_trades: list[Trade]


@dataclass
class WalkForwardResult:
    folds: list[Fold]
    oos_trades: list[Trade]
    oos_days: list[date]
    oos: Summary

    @property
    def is_avg_per_day(self) -> float:
        d = sum(len(f.train_days) for f in self.folds)
        return sum(f.train.net for f in self.folds) / d if d else 0.0

    @property
    def oos_avg_per_day(self) -> float:
        return self.oos.net / self.oos.days if self.oos.days else 0.0


def grid(spec: dict[str, list]) -> list[dict]:
    keys = list(spec)
    return [dict(zip(keys, vals)) for vals in product(*(spec[k] for k in keys))]


def walk_forward(candles: list[Candle], cfg: Config, spec: dict[str, list],
                 build: Callable[[dict], list[Strategy]], selector: AtrGapSelector | None,
                 train_days: int, test_days: int, min_train_trades: int = 15) -> WalkForwardResult:
    days = sorted({c.ts.date() for c in candles})
    if selector is not None:  # days with no usable history can't be traded
        days = [d for d in days if selector.pick(d) is not None]
    folds: list[Fold] = []
    i = 0
    while i + train_days + test_days <= len(days):
        tr, te = days[i:i + train_days], days[i + train_days:i + train_days + test_days]
        best, best_res, best_net = None, None, float("-inf")
        for params in grid(spec):
            r = run_backtest(candles, cfg, build(params), selector, set(tr))
            enough = r.summary.trades >= min_train_trades
            if enough and r.summary.net > best_net:
                best, best_res, best_net = params, r, r.summary.net
        if best is None:  # nothing traded enough in training: skip rather than guess
            i += test_days
            continue
        test = run_backtest(candles, cfg, build(best), selector, set(te))
        folds.append(Fold(tr, te, best, best_res.summary, test.summary, test.trades))
        i += test_days
    oos_trades = [t for f in folds for t in f.test_trades]
    oos_days = [d for f in folds for d in f.test_days]
    return WalkForwardResult(folds, oos_trades, oos_days,
                             summarize(oos_trades, oos_days, cfg.risk.starting_capital))

