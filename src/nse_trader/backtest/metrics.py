"""Performance statistics. Honest about uncertainty: every mean comes with a bootstrap CI."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import date

from ..models import Trade


@dataclass(frozen=True)
class Summary:
    trades: int
    days: int
    net: float
    gross: float
    costs: float
    win_rate: float
    avg_net: float  # per trade
    ci_low: float  # 95% bootstrap CI of avg_net
    ci_high: float
    profit_factor: float
    max_drawdown: float  # in Rs, on the closed-trade equity curve
    sharpe_daily: float  # annualised, over all trading days (zero-trade days count as 0)
    ret_pct: float  # net / capital

    @property
    def edge_distinguishable(self) -> bool:
        """True only if the whole 95% CI of average net per trade is above zero."""
        return self.trades > 0 and self.ci_low > 0


def bootstrap_ci(values: list[float], n: int = 2000, seed: int = 7) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    k = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(k)) / k for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def max_drawdown(pnls: list[float]) -> float:
    peak = cum = worst = 0.0
    for p in pnls:
        cum += p
        peak = max(peak, cum)
        worst = max(worst, peak - cum)
    return worst


def summarize(trades: list[Trade], days: list[date], capital: float) -> Summary:
    ordered = sorted(trades, key=lambda t: t.closed_at)
    nets = [t.net_pnl for t in ordered]
    wins = [x for x in nets if x > 0]
    losses = [x for x in nets if x < 0]
    daily: dict[date, float] = {d: 0.0 for d in days}
    for t in ordered:
        daily[t.closed_at.date()] = daily.get(t.closed_at.date(), 0.0) + t.net_pnl
    series = [daily[d] for d in sorted(daily)]
    mean = sum(series) / len(series) if series else 0.0
    sd = math.sqrt(sum((x - mean) ** 2 for x in series) / (len(series) - 1)) if len(series) > 1 else 0.0
    lo, hi = bootstrap_ci(nets)
    net = sum(nets)
    return Summary(
        trades=len(ordered), days=len(days), net=net,
        gross=sum(t.gross_pnl for t in ordered), costs=sum(t.costs for t in ordered),
        win_rate=len(wins) / len(nets) if nets else 0.0,
        avg_net=net / len(nets) if nets else 0.0, ci_low=lo, ci_high=hi,
        profit_factor=(sum(wins) / -sum(losses)) if losses else (math.inf if wins else 0.0),
        max_drawdown=max_drawdown(nets),
        sharpe_daily=(mean / sd * math.sqrt(252)) if sd else 0.0,
        ret_pct=net / capital if capital else 0.0)
