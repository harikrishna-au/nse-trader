"""Daily Kite Connect login for the direct (low-latency) path.

One-time setup at https://developers.kite.trade : create an app and set its redirect URL to
http://127.0.0.1:5010/ . Then export KITE_API_KEY and KITE_API_SECRET (never commit them).

Each morning: we open the Kite login page, you approve, Kite redirects to the local callback
below with a request_token, and we exchange it for the day's access_token. The token is cached
(owner-only file) so a restart the same day needs no new approval. The secret is never stored
or printed.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import webbrowser
from datetime import date
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlparse

from .connect import KiteConnectClient, KiteConnectError, KiteConnectTools
from .mcp_client import ToolError

LOGIN_URL = "https://kite.zerodha.com/connect/login?v=3&api_key={api_key}"
DEFAULT_PORT = 5010
TOKEN_FILE = "kite_token.json"


class LoginFailed(RuntimeError):
    pass


def checksum(api_key: str, request_token: str, api_secret: str) -> str:
    return hashlib.sha256((api_key + request_token + api_secret).encode()).hexdigest()


class _Callback(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802 - http.server API
        q = parse_qs(urlparse(self.path).query)
        if "request_token" in q or "status" in q:
            self.server.result = {k: v[0] for k, v in q.items()}
            body = b"<h3>Kite login received. You can close this tab.</h3>"
        else:
            body = b"<h3>Waiting for the Kite login redirect...</h3>"
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):  # never log URLs: they carry the request token
        pass


def capture_request_token(api_key: str, *, port: int = DEFAULT_PORT, timeout_s: float = 600.0,
                          opener: Callable[[str], object] = webbrowser.open,
                          on_url: Callable[[str], None] | None = None) -> str:
    server = HTTPServer(("127.0.0.1", port), _Callback)
    server.result, server.timeout = None, 0.5
    url = LOGIN_URL.format(api_key=api_key)
    if on_url:
        on_url(url)
    t = threading.Thread(target=lambda: opener(url), daemon=True)  # a failing browser must not block us
    t.start()
    deadline = time.monotonic() + timeout_s
    try:
        while server.result is None and time.monotonic() < deadline:
            server.handle_request()
    finally:
        server.server_close()
    res = server.result
    if res is None:
        raise LoginFailed(f"no Kite login within {timeout_s:g}s")
    if res.get("status") != "success" or not res.get("request_token"):
        raise LoginFailed(f"Kite login was not successful: status={res.get('status')!r}")
    return res["request_token"]


def exchange_token(session, api_key: str, api_secret: str, request_token: str,
                   base: str = "https://api.kite.trade") -> str:
    r = session.request("POST", base + "/session/token", data={
        "api_key": api_key, "request_token": request_token,
        "checksum": checksum(api_key, request_token, api_secret)},
        headers={"X-Kite-Version": "3"}, timeout=(3.0, 10.0))
    try:
        body = r.json()
    except ValueError:
        raise LoginFailed(f"token exchange: HTTP {r.status_code} non-JSON response") from None
    if r.status_code != 200 or body.get("status") != "success":
        raise LoginFailed(f"token exchange failed: {body.get('error_type', r.status_code)}: {body.get('message', '')}")
    return body["data"]["access_token"]


def load_cached_token(path: Path, api_key: str, today: date | None = None) -> str | None:
    try:
        d = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if d.get("date") == str(today or date.today()) and d.get("api_key") == api_key:
        return d.get("access_token")
    return None


def save_token(path: Path, api_key: str, access_token: str, today: date | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)  # owner-only from creation
    with os.fdopen(fd, "w") as f:
        json.dump({"date": str(today or date.today()), "api_key": api_key, "access_token": access_token}, f)


def connect_tools(environ=os.environ, notifier=None, *, state_dir: Path | None = None,
                  port: int = DEFAULT_PORT, session=None, opener=webbrowser.open,
                  timeout_s: float = 600.0) -> KiteConnectTools:
    """Return a logged-in KiteConnectTools, reusing today's cached token when it still works."""
    key, secret = environ.get("KITE_API_KEY"), environ.get("KITE_API_SECRET")
    if not key or not secret:
        raise LoginFailed("set KITE_API_KEY and KITE_API_SECRET (from developers.kite.trade)")
    state = state_dir or Path.home() / ".nse_trader"
    if session is None:
        import requests
        session = requests.Session()
    tok_path = state / TOKEN_FILE

    def build(token: str) -> KiteConnectTools:
        return KiteConnectTools(KiteConnectClient(key, token, session=session), cache_dir=state)

    cached = load_cached_token(tok_path, key)
    if cached:
        tools = build(cached)
        try:
            tools.call("get_profile")  # is the cached token still alive?
            return tools
        except ToolError:
            pass
    def announce(url):
        if notifier:
            notifier.notify("Kite login needed", f"Approve the Kite login: {url}")

    rt = capture_request_token(key, port=port, timeout_s=timeout_s, opener=opener, on_url=announce)
    token = exchange_token(session, key, secret, rt)
    save_token(tok_path, key, token)
    tools = build(token)
    tools.call("get_profile")
    return tools
