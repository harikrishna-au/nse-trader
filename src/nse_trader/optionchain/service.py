from __future__ import annotations

import logging
from datetime import date, datetime
from pathlib import Path

from ..kite.mcp_client import ToolClient
from ..premarket.models import Candidate
from .analytics import read_chain
from .kite import fetch_chain
from .recorder import record

log = logging.getLogger("nse_trader.optionchain")


def attach_views(tools: ToolClient, candidates: list[Candidate], oc, today: date,
                 out_dir: Path | str | None, now: datetime | None = None) -> dict[str, str]:
    """For each candidate: fetch its option chain, record the raw snapshot, read a bias.
    `oc` is rules.option_chain. Failures are logged and skipped: chain data is context,
    and must never stop the trading day. Returns symbol -> bias for symbols with a view."""
    biases: dict[str, str] = {}
    for c in candidates:
        if not c.preopen_price:
            continue
        try:
            chain = fetch_chain(tools, c.symbol, c.preopen_price, today, oc.strike_window_pct, now=now)
            if chain is None:
                c.reasons.append("no option chain (not in F&O or fetch failed)")
                continue
            if oc.record_snapshots and out_dir is not None:
                record(chain, out_dir)
            view = read_chain(chain, oc.pcr_bullish, oc.pcr_bearish, oc.min_total_oi)
        except Exception as e:  # noqa: BLE001 - context only, never fatal
            log.warning("option chain for %s failed: %s", c.symbol, e)
            continue
        c.chain_bias = view.bias
        c.reasons.append(f"chain {view.bias}: " + "; ".join(view.reasons))
        if view.bias != "insufficient":
            biases[c.symbol] = view.bias
    return biases
