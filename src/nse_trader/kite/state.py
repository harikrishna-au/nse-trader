"""Crash-safe persistence of the live broker's state.

The file is written atomically (temp file in the same directory, fsync, rename), so a crash or power
cut mid-write leaves either the old state or the new one, never half of each. Owner-only permissions.
"""
from __future__ import annotations

import json
import os
from pathlib import Path


def save_state(path: Path | str, state: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(state, f, sort_keys=True, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)  # atomic on POSIX


def load_state(path: Path | str) -> dict | None:
    """None if the file is missing OR unreadable: a damaged state file must never crash the start-up;
    recovery then falls back to asking the broker what is really open."""
    try:
        d = json.loads(Path(path).read_text())
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None
