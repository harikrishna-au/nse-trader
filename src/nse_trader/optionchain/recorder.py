"""Save raw chain snapshots so option-chain signals can be validated LATER.
Nothing about chain predictiveness is known today; this builds the dataset that makes
it knowable (a few months of daily pre-open and mid-day snapshots)."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from .models import Chain


def record(chain: Chain, out_dir: Path | str) -> Path:
    day = Path(out_dir) / chain.taken_at.strftime("%Y-%m-%d") / "chains"
    day.mkdir(parents=True, exist_ok=True)
    path = day / f"{chain.underlying}_{chain.taken_at.strftime('%H%M')}.json"
    payload = {"underlying": chain.underlying, "spot": chain.spot, "expiry": str(chain.expiry),
               "taken_at": str(chain.taken_at), "rows": [asdict(r) for r in chain.rows]}
    path.write_text(json.dumps(payload, indent=1))
    return path


def load(path: Path | str) -> Chain:
    from datetime import date, datetime
    from .models import OptionRow
    d = json.loads(Path(path).read_text())
    return Chain(d["underlying"], d["spot"], date.fromisoformat(d["expiry"]),
                 datetime.fromisoformat(d["taken_at"]), [OptionRow(**r) for r in d["rows"]])
