"""Single-instance lock. Two copies of the trader running at once would both place orders.

Uses an OS advisory lock (flock) on a file: the OS releases it the instant the process dies, however
it dies (crash, kill -9, power loss), so a stale lock can never block tomorrow's run. The file also
records who holds it, so the refusal message says which process to look at.
"""
from __future__ import annotations

import fcntl
import json
import os
import time
from pathlib import Path

DEFAULT = Path.home() / ".nse_trader" / "run.lock"


class AlreadyRunning(RuntimeError):
    pass


class InstanceLock:
    def __init__(self, path: Path | str = DEFAULT, label: str = ""):
        self.path, self.label, self._fd = Path(path), label, None

    def acquire(self) -> "InstanceLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            holder = self._read(fd)
            os.close(fd)
            raise AlreadyRunning(
                f"another nse-trader run holds {self.path}"
                + (f" (pid {holder['pid']}, started {holder.get('started', '?')}, {holder.get('label', '')})"
                   if holder else "")) from None
        os.ftruncate(fd, 0)
        os.write(fd, json.dumps({"pid": os.getpid(), "label": self.label,
                                 "started": time.strftime("%Y-%m-%d %H:%M:%S")}).encode())
        os.fsync(fd)
        self._fd = fd
        return self

    @staticmethod
    def _read(fd: int) -> dict | None:
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            return json.loads(os.read(fd, 4096) or b"null")
        except (OSError, ValueError):
            return None

    def release(self) -> None:
        if self._fd is not None:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
            os.close(self._fd)
            self._fd = None

    def __enter__(self) -> "InstanceLock":
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()
