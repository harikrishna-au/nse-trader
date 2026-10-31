import hashlib
import json
import os
import socket
import stat
import threading
import urllib.request
from datetime import date, timedelta

import pytest

from nse_trader.kite.connect_login import (LoginFailed, capture_request_token, checksum, connect_tools,
                                           exchange_token, load_cached_token, save_token)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def redirect_to(port, query):
    """What the browser does after you approve: Kite redirects to our local callback."""
    def opener(url):
        urllib.request.urlopen(f"http://127.0.0.1:{port}/?{query}", timeout=5).read()
    return opener


def test_checksum_is_sha256_of_key_token_secret():
    assert checksum("KEY", "tok", "SEC") == hashlib.sha256(b"KEYtokSEC").hexdigest()


def test_callback_server_captures_the_request_token():
    port = free_port()
    seen = []
    tok = capture_request_token("KEY", port=port, timeout_s=10, on_url=seen.append,
                                opener=redirect_to(port, "status=success&request_token=abc123&action=login"))
    assert tok == "abc123" and "api_key=KEY" in seen[0] and "kite.zerodha.com" in seen[0]


def test_a_failed_login_is_reported_not_accepted():
    port = free_port()
    with pytest.raises(LoginFailed, match="not successful"):
        capture_request_token("KEY", port=port, timeout_s=10, opener=redirect_to(port, "status=error&request_token=x"))


def test_times_out_when_nobody_approves():
    with pytest.raises(LoginFailed, match="no Kite login"):
        capture_request_token("KEY", port=free_port(), timeout_s=0.6, opener=lambda u: None)


def test_favicon_style_requests_before_the_redirect_do_not_end_the_wait():
    port = free_port()

    def opener(url):
        urllib.request.urlopen(f"http://127.0.0.1:{port}/favicon.ico", timeout=5).read()  # noise first
        redirect_to(port, "status=success&request_token=real&action=login")(url)

    assert capture_request_token("KEY", port=port, timeout_s=10, opener=opener) == "real"


class Resp:
    def __init__(self, status, body):
        self.status_code, self._b = status, body

    def json(self):
        return self._b


class Sess:
    def __init__(self, reply):
        self.reply, self.calls, self.headers = reply, [], {}

    def request(self, method, url, params=None, data=None, headers=None, timeout=None):
        self.calls.append((method, url, data, headers))
        return self.reply(method, url, data)


def test_exchange_sends_the_checksum_and_never_the_secret():
    s = Sess(lambda *a: Resp(200, {"status": "success", "data": {"access_token": "AT"}}))
    assert exchange_token(s, "KEY", "SECRET", "rt") == "AT"
    method, url, data, headers = s.calls[0]
    assert (method, url.endswith("/session/token")) == ("POST", True)
    assert data == {"api_key": "KEY", "request_token": "rt", "checksum": checksum("KEY", "rt", "SECRET")}
    assert "SECRET" not in json.dumps(data) and headers["X-Kite-Version"] == "3"


def test_exchange_failure_surfaces_kites_reason():
    s = Sess(lambda *a: Resp(403, {"status": "error", "error_type": "TokenException", "message": "Token is invalid"}))
    with pytest.raises(LoginFailed, match="TokenException.*invalid"):
        exchange_token(s, "KEY", "SECRET", "bad")


def test_token_cache_is_owner_only_and_only_valid_for_today_and_this_key(tmp_path):
    p = tmp_path / "state" / "kite_token.json"
    save_token(p, "KEY", "AT")
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o600
    assert "SECRET" not in p.read_text()
    assert load_cached_token(p, "KEY") == "AT"
    assert load_cached_token(p, "OTHERKEY") is None
    assert load_cached_token(p, "KEY", today=date.today() + timedelta(days=1)) is None  # Kite tokens die daily
    assert load_cached_token(tmp_path / "missing.json", "KEY") is None


def test_connect_tools_requires_credentials():
    with pytest.raises(LoginFailed, match="KITE_API_KEY"):
        connect_tools({}, None)


def test_connect_tools_reuses_a_live_cached_token_without_any_login(tmp_path):
    save_token(tmp_path / "kite_token.json", "KEY", "AT")
    s = Sess(lambda m, u, d: Resp(200, {"status": "success", "data": {"user_id": "AB1"}}))
    t = connect_tools({"KITE_API_KEY": "KEY", "KITE_API_SECRET": "S"}, None, state_dir=tmp_path, session=s,
                      opener=lambda u: (_ for _ in ()).throw(AssertionError("must not open a browser")))
    assert t.call("get_profile") == {"user_id": "AB1"}
    assert s.headers["Authorization"] == "token KEY:AT"


def test_connect_tools_falls_back_to_a_fresh_login_when_the_cached_token_is_dead(tmp_path):
    save_token(tmp_path / "kite_token.json", "KEY", "DEAD")
    port = free_port()

    def reply(method, url, data):
        if url.endswith("/session/token"):
            return Resp(200, {"status": "success", "data": {"access_token": "FRESH"}})
        tok = Sess.current_token
        if tok == "DEAD":
            return Resp(403, {"status": "error", "error_type": "TokenException", "message": "expired"})
        return Resp(200, {"status": "success", "data": {"user_id": "AB1"}})

    s = Sess(reply)
    orig_request = s.request

    def request(method, url, params=None, data=None, headers=None, timeout=None):
        Sess.current_token = s.headers.get("Authorization", "").split(":")[-1]
        return orig_request(method, url, params, data, headers, timeout)

    s.request = request
    notes = []

    class N:
        def notify(self, t, m):
            notes.append((t, m))

    t = connect_tools({"KITE_API_KEY": "KEY", "KITE_API_SECRET": "S"}, N(), state_dir=tmp_path, session=s,
                      port=port, timeout_s=10, opener=redirect_to(port, "status=success&request_token=rt&action=login"))
    assert s.headers["Authorization"] == "token KEY:FRESH"
    assert load_cached_token(tmp_path / "kite_token.json", "KEY") == "FRESH"
    assert notes and "Approve the Kite login" in notes[0][1]
