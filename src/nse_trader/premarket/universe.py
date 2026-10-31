from __future__ import annotations

import csv
from pathlib import Path

DEFAULT = Path(__file__).with_name("universe_nifty50.csv")


def load_universe(path: Path = DEFAULT) -> dict[str, str]:
    """symbol -> company name. Edit the CSV to change the stock universe.

    The bundled file is an APPROXIMATE list of liquid large caps, checked 2026-10-26 only for
    "does this symbol return data" (TATAMOTORS no longer does: it demerged into TMPV and TMCV).
    Exact Nifty 50 membership is NOT verified; one secondary source says Wipro left the index
    on 2026-09-30, which I could not confirm. The system needs liquid stocks, not index
    fidelity, but check against NSE's constituents CSV before relying on it."""
    with open(path, newline="") as f:
        return {r["symbol"].strip().upper(): r["name"].strip() for r in csv.DictReader(f)}
