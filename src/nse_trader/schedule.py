"""Generate a macOS launchd job that starts the daily paper/dry run on weekdays.

  python -m nse_trader.schedule --mode paper --time 08:20

Writes deploy/com.nse-trader.daily.plist and prints the commands to install it. It does
NOT install anything itself. Live trading is deliberately not schedulable: a real-money
session must be started by a person who is looking at the screen.
Notes: the Mac must be awake (launchd runs a missed job when it wakes); Kite still needs a
human approval each morning, which the job requests by opening the login link.
"""
from __future__ import annotations

import argparse
import plistlib
import sys
from pathlib import Path

LABEL = "com.nse-trader.daily"


CAFFEINATE = "/usr/bin/caffeinate"


def launchd_plist(project: Path, python: Path, *, mode: str, hour: int, minute: int,
                  tagger: str = "keyword", log_dir: Path | None = None, keep_awake: bool = True) -> bytes:
    if mode == "live":
        raise ValueError("live trading cannot be scheduled; start it by hand")
    if mode not in ("paper", "dry"):
        raise ValueError("mode must be paper or dry")
    if not (0 <= hour < 24 and 0 <= minute < 60):
        raise ValueError("invalid start time")
    logs = log_dir or project / "runs" / "logs"
    return plistlib.dumps({
        "Label": LABEL,
        # caffeinate -i: do not let the Mac idle-sleep while the trader runs. A sleeping Mac stops the data
        # feed, which the stale-data watchdog would (correctly) treat as a dead feed and flatten.
        "ProgramArguments": ([CAFFEINATE, "-i"] if keep_awake else []) + [
            str(python), "-m", "nse_trader.run", "--mode", mode, "--symbols", "auto",
            "--unattended", "--tagger", tagger],
        "WorkingDirectory": str(project),
        "StartCalendarInterval": [{"Weekday": d, "Hour": hour, "Minute": minute} for d in range(1, 6)],
        "StandardOutPath": str(logs / "daily.out.log"),
        "StandardErrorPath": str(logs / "daily.err.log"),
        "RunAtLoad": False,
    })


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="nse_trader.schedule")
    ap.add_argument("--mode", default="paper", choices=["paper", "dry", "live"])
    ap.add_argument("--time", default="08:20", help="HH:MM IST on weekdays")
    ap.add_argument("--tagger", default="keyword", choices=["keyword", "claude"])
    ap.add_argument("--out", default="deploy/com.nse-trader.daily.plist")
    a = ap.parse_args(argv)
    try:
        hour, minute = (int(x) for x in a.time.split(":"))
        project = Path.cwd().resolve()
        # .absolute(), NOT .resolve(): resolving a venv's python symlink lands on the system
        # interpreter, which lacks this project's packages, and the job would fail every morning.
        data = launchd_plist(project, Path(sys.executable).absolute(), mode=a.mode, hour=hour,
                             minute=minute, tagger=a.tagger)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    (project / "runs" / "logs").mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    print(f"Wrote {out}\n\nTo install:\n  cp {out} ~/Library/LaunchAgents/\n"
          f"  launchctl load ~/Library/LaunchAgents/{out.name}\nTo remove:\n"
          f"  launchctl unload ~/Library/LaunchAgents/{out.name}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
