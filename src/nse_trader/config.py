from __future__ import annotations

from dataclasses import dataclass, field
from datetime import time


@dataclass(frozen=True)
class CostModel:
    """NSE equity intraday (MIS) charges, Zerodha-style.

    Rates are from memory of the published schedule; verify against the
    broker's current brokerage calculator before trusting P&L.
    """

    brokerage_pct: float = 0.0003
    brokerage_cap: float = 20.0
    stt_sell_pct: float = 0.00025
    exchange_txn_pct: float = 0.0000297
    sebi_pct: float = 0.000001
    stamp_buy_pct: float = 0.00003
    gst_pct: float = 0.18
    slippage_pct: float = 0.0005  # adverse fill slippage per side


@dataclass(frozen=True)
class RiskConfig:
    starting_capital: float = 100_000.0
    risk_per_trade_pct: float = 0.01
    max_daily_loss_pct: float = 0.03
    max_open_positions: int = 5
    max_position_notional_pct: float = 0.30  # of capital, per position
    max_total_notional_pct: float = 1.00  # gross exposure cap
    min_stop_pct: float = 0.002  # reject stops tighter than 0.2% (noise)
    # Multi-day guard (guard.py): the daily limit resets every morning, so a bad WEEK needs its own brake.
    max_drawdown_pct: float = 0.10  # peak-to-trough of recorded P&L, as a fraction of starting capital
    max_5day_loss_pct: float = 0.05  # net loss over the last 5 recorded days
    max_losing_streak_days: int = 5  # consecutive net-losing days
    entry_cutoff: time = time(14, 30)
    # Since 2026-08-03 F&O-listed stocks stop CONTINUOUS trading at 15:15 and go into a closing auction,
    # so exits must be done before then. 15:05 leaves a margin. Check your broker's own MIS cut-off too.
    square_off: time = time(15, 5)


@dataclass(frozen=True)
class Config:
    costs: CostModel = field(default_factory=CostModel)
    risk: RiskConfig = field(default_factory=RiskConfig)
