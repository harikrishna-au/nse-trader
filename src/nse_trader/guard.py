"""Multi-day trading guard: a brake for a bad week, not just a bad day.

Reads the tamper-evident ledger (journal.py) and, before a new day starts, refuses to trade if the
recorded results for THIS mode show:
  * peak-to-trough drawdown above risk.max_drawdown_pct of starting capital, or
  * a net loss over the last 5 recorded days above risk.max_5day_loss_pct, or
  * risk.max_losing_streak_days net-losing days in a row, or
  * a ledger that fails its integrity check (the record cannot be trusted).
It is sticky by construction: while it blocks trading no new day is recorded, so the numbers cannot
improve on their own. A human must pass --override-guard (which lets that one day trade and is written
into the day's record).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .config import RiskConfig
from .journal import load_summaries, verify_ledger


@dataclass
class GuardResult:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def evaluate(runs_dir: str, mode: str, risk: RiskConfig) -> GuardResult:
    problems = verify_ledger(runs_dir)
    if problems:
        return GuardResult(False, ["ledger integrity problems: " + "; ".join(problems[:3])])
    nets = [s["totals"]["net"] for s in load_summaries(runs_dir) if s.get("mode") == mode]
    cap = risk.starting_capital
    if not nets:
        return GuardResult(True, stats={"days": 0})

    equity = peak = worst_dd = 0.0
    for x in nets:
        equity += x
        peak = max(peak, equity)
        worst_dd = max(worst_dd, peak - equity)
    current_dd = peak - equity
    last5 = sum(nets[-5:])
    streak = 0
    for x in reversed(nets):
        if x < 0:
            streak += 1
        else:
            break
    stats = {"days": len(nets), "equity": equity, "drawdown": current_dd, "last5": last5, "streak": streak}

    reasons = []
    if current_dd > risk.max_drawdown_pct * cap:
        reasons.append(f"drawdown Rs {current_dd:,.0f} exceeds {risk.max_drawdown_pct:.0%} of capital "
                       f"(Rs {risk.max_drawdown_pct * cap:,.0f})")
    if len(nets) >= 5 and last5 < -risk.max_5day_loss_pct * cap:
        reasons.append(f"last 5 days lost Rs {-last5:,.0f}, more than {risk.max_5day_loss_pct:.0%} of capital "
                       f"(Rs {risk.max_5day_loss_pct * cap:,.0f})")
    if streak >= risk.max_losing_streak_days:
        reasons.append(f"{streak} losing days in a row (limit {risk.max_losing_streak_days})")
    return GuardResult(not reasons, reasons, stats)
