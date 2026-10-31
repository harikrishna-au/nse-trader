"""Append-only forward-test journal.

Each trading day writes runs/<date>/summary.json (rules in force, symbols, every trade,
events) and appends a hash-chained entry to runs/ledger.jsonl:

    entry_hash = sha256(prev_hash | date | sha256(summary file))

Editing, deleting or reordering any past day breaks every later hash, and verify_ledger()
says exactly where. This is tamper-EVIDENT, not tamper-proof: someone who rewrites the whole
chain leaves no trace. To close that gap, publish or commit ledger.jsonl somewhere you can't
silently rewrite (a git remote, a gist, an email to yourself).
"""
from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from pathlib import Path

from .models import Trade

GENESIS = "0" * 64
LEDGER = "ledger.jsonl"
PKG = Path(__file__).resolve().parent


class LedgerError(RuntimeError):
    pass


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def code_sha256(pkg: Path = PKG) -> str:
    """Hash of every .py file in the package, so a code change between two days is visible."""
    h = hashlib.sha256()
    for f in sorted(pkg.rglob("*.py")):
        h.update(str(f.relative_to(pkg)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def _entry_hash(prev: str, day: str, summary_sha: str) -> str:
    return sha256_bytes(f"{prev}|{day}|{summary_sha}".encode())


def _read_ledger(runs: Path) -> list[dict]:
    p = runs / LEDGER
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def trade_to_dict(t: Trade) -> dict:
    return {"symbol": t.symbol, "side": t.side.value, "qty": t.qty, "entry_price": t.entry_price,
            "exit_price": t.exit_price, "opened_at": t.opened_at.isoformat(),
            "closed_at": t.closed_at.isoformat(), "gross_pnl": t.gross_pnl, "costs": t.costs,
            "net_pnl": t.net_pnl, "exit_reason": t.exit_reason, "strategy": t.strategy}


def trade_from_dict(d: dict) -> Trade:
    from .models import Side
    return Trade(d["symbol"], Side(d["side"]), d["qty"], d["entry_price"], d["exit_price"],
                 datetime.fromisoformat(d["opened_at"]), datetime.fromisoformat(d["closed_at"]),
                 d["gross_pnl"], d["costs"], d["exit_reason"], d["strategy"])


def record_day(runs_dir: Path | str, day: date, *, mode: str, symbols: list[str],
               trades: list[Trade], rules_text: str, persona_text: str | None,
               events: list[str], forced_closes: int = 0, extra: dict | None = None) -> dict:
    """Write the day's summary and append it to the ledger. Refuses to overwrite a day
    or to record a day earlier than one already in the ledger."""
    runs = Path(runs_dir)
    ledger = _read_ledger(runs)
    d = day.isoformat()
    if any(e["date"] == d for e in ledger):
        raise LedgerError(f"{d} is already in the ledger (append-only)")
    if ledger and d < ledger[-1]["date"]:
        raise LedgerError(f"{d} is earlier than the latest ledger entry {ledger[-1]['date']}")

    summary = {
        "schema": 1, "date": d, "mode": mode, "symbols": symbols,
        "rules_sha256": sha256_bytes(rules_text.encode()), "rules_text": rules_text,
        "persona_sha256": sha256_bytes(persona_text.encode()) if persona_text else None,
        "code_sha256": code_sha256(),
        "trades": [trade_to_dict(t) for t in trades],
        "totals": {"trades": len(trades), "gross": sum(t.gross_pnl for t in trades),
                   "costs": sum(t.costs for t in trades), "net": sum(t.net_pnl for t in trades)},
        "events": events, "forced_closes": forced_closes, **(extra or {}),
    }
    out = runs / d / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise LedgerError(f"{out} already exists but is not in the ledger; refusing to overwrite")
    data = json.dumps(summary, indent=2, sort_keys=True, default=str).encode()
    out.write_bytes(data)

    prev = ledger[-1]["entry_hash"] if ledger else GENESIS
    sha = sha256_bytes(data)
    entry = {"date": d, "file": f"{d}/summary.json", "summary_sha256": sha, "prev_hash": prev,
             "entry_hash": _entry_hash(prev, d, sha)}
    with open(runs / LEDGER, "a") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry


def verify_ledger(runs_dir: Path | str) -> list[str]:
    """Empty list = intact. Otherwise one message per problem found."""
    runs = Path(runs_dir)
    problems: list[str] = []
    prev, last_date = GENESIS, ""
    for i, e in enumerate(_read_ledger(runs), 1):
        if e["prev_hash"] != prev:
            problems.append(f"entry {i} ({e['date']}): chain broken (an earlier entry changed, "
                            "was removed or was reordered)")
        if e["entry_hash"] != _entry_hash(e["prev_hash"], e["date"], e["summary_sha256"]):
            problems.append(f"entry {i} ({e['date']}): entry hash does not match its contents")
        if e["date"] <= last_date:
            problems.append(f"entry {i} ({e['date']}): dates are not strictly increasing")
        f = runs / e["file"]
        if not f.exists():
            problems.append(f"entry {i} ({e['date']}): {e['file']} is missing")
        elif sha256_bytes(f.read_bytes()) != e["summary_sha256"]:
            problems.append(f"entry {i} ({e['date']}): {e['file']} was modified after it was recorded")
        prev, last_date = e["entry_hash"], e["date"]
    return problems


def load_summaries(runs_dir: Path | str) -> list[dict]:
    runs = Path(runs_dir)
    return [json.loads((runs / e["file"]).read_text()) for e in _read_ledger(runs)]
