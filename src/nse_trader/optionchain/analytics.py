"""Option-chain analytics: pure functions over a Chain.

STATUS: UNVALIDATED. No historical chain data was available to backtest these, so
nothing here has been shown to predict price. Defaults are conventional retail
heuristics (high put OI = support), not findings. Record snapshots (recorder.py) and
validate with the event study before letting any of it influence a trade.
"""
from __future__ import annotations

from dataclasses import dataclass

from .models import Chain


def pcr_oi(chain: Chain) -> float | None:
    """Put/call ratio by open interest. None if there is no call OI."""
    calls = sum(r.oi for r in chain.side("CE"))
    puts = sum(r.oi for r in chain.side("PE"))
    return puts / calls if calls > 0 else None


def pcr_volume(chain: Chain) -> float | None:
    calls = sum(r.volume for r in chain.side("CE"))
    puts = sum(r.volume for r in chain.side("PE"))
    return puts / calls if calls > 0 else None


def max_pain(chain: Chain) -> float | None:
    """Strike at which total option-writer payout is smallest: the expiry price that
    would hurt the most buyers. Evaluated over the strikes present in the chain."""
    strikes = sorted({r.strike for r in chain.rows})
    if not strikes:
        return None
    calls, puts = chain.side("CE"), chain.side("PE")
    best, best_loss = None, float("inf")
    for k in strikes:
        loss = sum(max(0.0, k - c.strike) * c.oi for c in calls) + \
               sum(max(0.0, p.strike - k) * p.oi for p in puts)
        if loss < best_loss:
            best, best_loss = k, loss
    return best


@dataclass(frozen=True)
class Walls:
    support: float | None  # strike with the largest put OI at or below spot
    resistance: float | None  # strike with the largest call OI at or above spot


def oi_walls(chain: Chain) -> Walls:
    below = [r for r in chain.side("PE") if r.strike <= chain.spot and r.oi > 0]
    above = [r for r in chain.side("CE") if r.strike >= chain.spot and r.oi > 0]
    sup = max(below, key=lambda r: r.oi).strike if below else None
    res = max(above, key=lambda r: r.oi).strike if above else None
    return Walls(sup, res)


@dataclass(frozen=True)
class ChainView:
    bias: str  # "bullish" | "bearish" | "neutral" | "insufficient"
    pcr: float | None
    max_pain: float | None
    walls: Walls
    total_oi: float
    reasons: list[str]


def read_chain(chain: Chain, pcr_bullish: float = 1.2, pcr_bearish: float = 0.7,
               min_total_oi: float = 50_000) -> ChainView:
    """Directional lean from OI put/call ratio. Thin or one-sided chains give no view."""
    pcr, mp, walls = pcr_oi(chain), max_pain(chain), oi_walls(chain)
    total = chain.total_oi
    if total < min_total_oi or pcr is None:
        return ChainView("insufficient", pcr, mp, walls, total,
                         [f"total OI {total:,.0f} below {min_total_oi:,.0f} or no call OI"])
    reasons = [f"PCR(OI) {pcr:.2f}"]
    if mp is not None:
        reasons.append(f"max pain {mp:g} vs spot {chain.spot:g}")
    if walls.support is not None or walls.resistance is not None:
        reasons.append(f"put wall {walls.support}, call wall {walls.resistance}")
    bias = "bullish" if pcr >= pcr_bullish else "bearish" if pcr <= pcr_bearish else "neutral"
    return ChainView(bias, pcr, mp, walls, total, reasons)
