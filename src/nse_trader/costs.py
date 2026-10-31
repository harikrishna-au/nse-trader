from __future__ import annotations

from .config import CostModel
from .models import Side


def leg_costs(model: CostModel, side: Side, qty: int, price: float) -> float:
    """Total statutory + brokerage charges for one leg of an intraday equity trade."""
    turnover = qty * price
    brokerage = min(model.brokerage_cap, turnover * model.brokerage_pct)
    stt = turnover * model.stt_sell_pct if side is Side.SELL else 0.0
    txn = turnover * model.exchange_txn_pct
    sebi = turnover * model.sebi_pct
    stamp = turnover * model.stamp_buy_pct if side is Side.BUY else 0.0
    gst = model.gst_pct * (brokerage + txn + sebi)
    return brokerage + stt + txn + sebi + stamp + gst


def slipped_price(model: CostModel, side: Side, price: float) -> float:
    """Adverse slippage: buys fill higher, sells fill lower."""
    return price * (1 + side.sign * model.slippage_pct)
