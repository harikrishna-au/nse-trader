"""Best-effort alerts. A failed notification must never break the trading day."""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import urllib.parse
import urllib.request
from typing import Callable

log = logging.getLogger("nse_trader.notify")


def macos_notify(title: str, message: str, run: Callable = subprocess.run) -> None:
    # Title and message go in as argv items, never spliced into the script text, so
    # quotes or backslashes in a message cannot break (or inject into) the AppleScript.
    run(["osascript", "-e", "on run argv", "-e",
         "display notification (item 2 of argv) with title (item 1 of argv)",
         "-e", "end run", title, message], check=False, timeout=10)


def telegram_notify(title: str, message: str, token: str, chat_id: str,
                    post: Callable | None = None) -> None:
    data = urllib.parse.urlencode({"chat_id": chat_id, "text": f"{title}\n{message}"}).encode()
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    if post is not None:
        post(url, data)
        return
    urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=10).read()


class Notifier:
    """Console always; macOS notification when available; Telegram when
    TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are set."""

    def __init__(self, environ=os.environ, platform: str = sys.platform,
                 mac: Callable = macos_notify, telegram: Callable = telegram_notify,
                 echo: Callable = print):
        self.env, self.platform, self._mac, self._tg, self._echo = environ, platform, mac, telegram, echo
        self.sent: list[tuple[str, str]] = []

    def notify(self, title: str, message: str) -> None:
        self.sent.append((title, message))
        self._echo(f"[{title}] {message}")
        if self.platform == "darwin":
            self._try(self._mac, title, message)
        tok, chat = self.env.get("TELEGRAM_BOT_TOKEN"), self.env.get("TELEGRAM_CHAT_ID")
        if tok and chat:
            self._try(self._tg, title, message, tok, chat)

    @staticmethod
    def _try(fn, *args) -> None:
        try:
            fn(*args)
        except Exception as e:  # noqa: BLE001 - alerts are best-effort by design
            log.warning("notification failed: %s", e)
