"""Unattended-friendly Kite login: open the approval link in the browser, alert the
user, then poll until the session is authenticated. Kite needs a human approval every
morning; this removes the copy-paste, not the approval."""
from __future__ import annotations

import re
import time as _time
import webbrowser
from typing import Callable

from .mcp_client import ToolClient, ToolError

URL = re.compile(r"https?://[^\s\"'<>)\]]+")


class LoginTimeout(RuntimeError):
    pass


def extract_url(result) -> str | None:
    m = URL.search(result if isinstance(result, str) else str(result))
    return m.group(0).rstrip(".,;") if m else None


def wait_for_login(tools: ToolClient, notifier, *, timeout_min: float = 30.0, poll_s: float = 5.0,
                   opener: Callable[[str], object] = webbrowser.open,
                   sleep: Callable[[float], None] = _time.sleep,
                   clock: Callable[[], float] = _time.monotonic) -> object:
    """Returns the get_profile result once logged in. Raises LoginTimeout otherwise."""
    link = extract_url(tools.call("login"))
    if link is None:
        raise ToolError("login tool returned no URL")
    try:
        opener(link)
    except Exception:  # noqa: BLE001 - no browser available: the alert below still has the link
        pass
    notifier.notify("Kite login needed", f"Approve the Kite login to start trading: {link}")
    deadline = clock() + timeout_min * 60
    while True:
        try:
            return tools.call("get_profile")
        except ToolError:
            if clock() >= deadline:
                notifier.notify("Kite login timed out",
                                f"No approval within {timeout_min:g} min; today's run was skipped.")
                raise LoginTimeout(f"no login approval within {timeout_min:g} minutes") from None
            sleep(poll_s)
