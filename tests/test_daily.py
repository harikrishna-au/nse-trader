import json
import plistlib
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest
from fakes import FakeKite

from nse_trader.journal import (GENESIS, LedgerError, code_sha256, load_summaries, record_day,
                                verify_ledger)
from nse_trader.kite.feed import KiteCandleFeed
from nse_trader.kite.login import LoginTimeout, extract_url, wait_for_login
from nse_trader.kite.mcp_client import ToolError
from nse_trader.market_calendar import Calendar, load_calendar
from nse_trader.models import Candle, Side, Trade
from nse_trader.notify import Notifier, macos_notify
from nse_trader.report import build_report, trades_needed
from nse_trader.rules import load_rules
from nse_trader.run import RunOptions, run_day, should_run
from nse_trader.schedule import launchd_plist


# --- calendar ----------------------------------------------------------
CAL = Calendar(date(2026, 10, 26), date(2026, 12, 31), {date(2026, 11, 10): "Diwali"})


def test_calendar_status():
    assert CAL.status(date(2026, 10, 26))[0] == "open"
    assert CAL.status(date(2026, 10, 31)) == ("weekend", "Saturday")
    assert CAL.status(date(2026, 11, 10)) == ("holiday", "Diwali")
    assert CAL.status(date(2027, 1, 5))[0] == "unknown"  # beyond what the file covers
    assert CAL.status(date(2026, 10, 25))[0] == "weekend"  # Sunday wins over 'before valid_from'


def test_shipped_calendar_loads_and_lists_known_holidays():
    cal = load_calendar()
    assert cal.status(date(2026, 12, 25))[0] == "holiday"
    assert cal.status(date(2026, 11, 24))[0] == "holiday"


def test_should_run():
    assert should_run(date(2026, 11, 10), calendar=CAL)[0] is False
    assert should_run(date(2026, 11, 7), calendar=CAL)[0] is False
    ok, why = should_run(date(2027, 1, 5), calendar=CAL)
    assert ok and "WARNING" in why
    assert should_run(date(2026, 11, 10), ignore_calendar=True, calendar=CAL)[0] is True
    assert should_run(date(2026, 10, 27), calendar=CAL) == (True, "market day")


# --- notifier ----------------------------------------------------------
def test_notifier_channels_and_failure_isolation():
    calls = {"mac": [], "tg": []}

    def bad_mac(t, m):
        calls["mac"].append((t, m))
        raise OSError("no osascript")

    n = Notifier(environ={"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "42"}, platform="darwin",
                 mac=bad_mac, telegram=lambda t, m, tok, chat: calls["tg"].append((t, m, tok, chat)),
                 echo=lambda *_: None)
    n.notify("hello", "world")  # mac failed, telegram must still go out, nothing raised
    assert calls["mac"] == [("hello", "world")] and calls["tg"] == [("hello", "world", "tok", "42")]
    assert n.sent == [("hello", "world")]

    quiet = Notifier(environ={}, platform="linux", mac=bad_mac, telegram=None, echo=lambda *_: None)
    quiet.notify("a", "b")  # no mac on linux, no telegram without env
    assert len(calls["mac"]) == 1


def test_macos_notify_passes_text_as_arguments_not_script():
    seen = []
    nasty = 'He said "hi"; do shell script "rm -rf ~"'
    macos_notify("t", nasty, run=lambda cmd, **kw: seen.append(cmd))
    cmd = seen[0]
    assert cmd[0] == "osascript" and cmd[-2:] == ["t", nasty]  # message is a separate argv item
    assert nasty not in " ".join(cmd[:-2])  # and never part of the script text


# --- login -------------------------------------------------------------
def test_extract_url():
    assert extract_url("Open https://kite.zerodha.com/connect/login?api_key=x&v=3 to continue.") == \
        "https://kite.zerodha.com/connect/login?api_key=x&v=3"
    assert extract_url("no link here") is None


class LoginKite:
    def __init__(self, fail_times):
        self.fail, self.calls = fail_times, []

    def call(self, tool, args=None):
        self.calls.append(tool)
        if tool == "login":
            return "Please log in: https://kite.example/login?x=1"
        if self.fail > 0:
            self.fail -= 1
            raise ToolError("get_profile: Please log in first using the login tool")
        return {"user_id": "AB1234"}


def test_wait_for_login_opens_link_alerts_and_polls_until_approved():
    opened, slept = [], []
    n = Notifier(environ={}, platform="linux", echo=lambda *_: None)
    k = LoginKite(fail_times=3)
    prof = wait_for_login(k, n, opener=opened.append, sleep=slept.append, clock=lambda: 0.0)
    assert prof == {"user_id": "AB1234"} and opened == ["https://kite.example/login?x=1"]
    assert len(slept) == 3 and "https://kite.example/login?x=1" in n.sent[0][1]


def test_wait_for_login_times_out_with_alert():
    t = [0.0]
    n = Notifier(environ={}, platform="linux", echo=lambda *_: None)
    with pytest.raises(LoginTimeout):
        wait_for_login(LoginKite(10 ** 6), n, timeout_min=1, poll_s=20, opener=lambda u: None,
                       sleep=lambda s: t.__setitem__(0, t[0] + s), clock=lambda: t[0])
    assert any("timed out" in title for title, _ in n.sent)


def test_wait_for_login_survives_browser_failure():
    def boom(url):
        raise RuntimeError("no browser")

    n = Notifier(environ={}, platform="linux", echo=lambda *_: None)
    assert wait_for_login(LoginKite(0), n, opener=boom, sleep=lambda s: None)  # link is still in the alert


# --- journal -----------------------------------------------------------
def trade(net=50.0, d=date(2026, 10, 26)):
    t = datetime(d.year, d.month, d.day, 10, 0)
    return Trade("AAA", Side.BUY, 10, 100.0, 100.0 + (net + 5) / 10, t, t + timedelta(minutes=30),
                 net + 5, 5.0, "target", "ema_rsi")


def rec(runs, d, trades=(), rules="a: 1\n", **kw):
    return record_day(runs, d, mode="paper", symbols=["AAA"], trades=list(trades), rules_text=rules,
                      persona_text=None, events=[], **kw)


def test_ledger_chain_and_verification(tmp_path):
    e1 = rec(tmp_path, date(2026, 10, 26), [trade()])
    e2 = rec(tmp_path, date(2026, 10, 27), [trade(-20)])
    assert e1["prev_hash"] == GENESIS and e2["prev_hash"] == e1["entry_hash"]
    assert verify_ledger(tmp_path) == []
    s = load_summaries(tmp_path)
    assert [x["date"] for x in s] == ["2026-10-26", "2026-10-27"]
    assert s[0]["totals"]["net"] == 50.0 and s[0]["rules_text"] == "a: 1\n"
    assert s[0]["code_sha256"] == code_sha256()


def test_editing_a_past_day_is_detected(tmp_path):
    rec(tmp_path, date(2026, 10, 26), [trade(-100)])
    rec(tmp_path, date(2026, 10, 27), [trade()])
    f = tmp_path / "2026-10-26" / "summary.json"
    d = json.loads(f.read_text())
    d["trades"][0]["net_pnl"] = 999  # "improve" a losing day
    f.write_text(json.dumps(d, indent=2, sort_keys=True))
    problems = verify_ledger(tmp_path)
    assert problems and "modified after it was recorded" in problems[0] and "2026-10-26" in problems[0]


def test_deleting_or_reordering_entries_breaks_the_chain(tmp_path):
    for i in range(3):
        rec(tmp_path, date(2026, 10, 26) + timedelta(days=i), [trade()])
    lines = (tmp_path / "ledger.jsonl").read_text().splitlines()
    (tmp_path / "ledger.jsonl").write_text("\n".join([lines[0], lines[2]]) + "\n")  # drop the middle day
    assert any("chain broken" in p for p in verify_ledger(tmp_path))
    (tmp_path / "ledger.jsonl").write_text("\n".join([lines[1], lines[0], lines[2]]) + "\n")
    assert verify_ledger(tmp_path)


def test_forged_entry_hash_is_detected(tmp_path):
    rec(tmp_path, date(2026, 10, 26), [trade()])
    p = tmp_path / "ledger.jsonl"
    e = json.loads(p.read_text())
    e["summary_sha256"] = "f" * 64
    p.write_text(json.dumps(e) + "\n")
    assert any("does not match" in x for x in verify_ledger(tmp_path))


def test_append_only_rules(tmp_path):
    rec(tmp_path, date(2026, 10, 27), [trade()])
    with pytest.raises(LedgerError, match="already in the ledger"):
        rec(tmp_path, date(2026, 10, 27), [trade()])
    with pytest.raises(LedgerError, match="earlier than"):
        rec(tmp_path, date(2026, 10, 26), [trade()])
    (tmp_path / "2026-10-28").mkdir()
    (tmp_path / "2026-10-28" / "summary.json").write_text("{}")  # stray file, not in the ledger
    with pytest.raises(LedgerError, match="refusing to overwrite"):
        rec(tmp_path, date(2026, 10, 28), [trade()])
    assert verify_ledger(tmp_path) == []  # failed attempts left the ledger untouched


def test_code_hash_changes_when_code_changes(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    h1 = code_sha256(tmp_path)
    (tmp_path / "a.py").write_text("x = 2\n")
    assert code_sha256(tmp_path) != h1
    (tmp_path / "a.py").write_text("x = 1\n")
    assert code_sha256(tmp_path) == h1


# --- report ------------------------------------------------------------
def test_trades_needed():
    assert trades_needed([10, -10]) is None  # mean 0
    assert trades_needed([-5, -6, -7]) is None
    n = trades_needed([20, 0, 20, 0, 20, 0] * 5)  # mean 10, sd ~10.2 -> ~ (1.96*10.2/10)^2
    assert 3 < n < 6
    assert trades_needed([5]) is None


def test_report_summarises_and_refuses_tampered_ledger(tmp_path):
    rules = (Path(__file__).resolve().parents[1] / "config" / "rules.yaml").read_text()
    for i in range(3):
        rec(tmp_path, date(2026, 10, 26) + timedelta(days=i), [trade(30), trade(-10)], rules=rules)
    text, code = build_report(str(tmp_path), 100_000)
    assert code == 0 and "3 days recorded" in text and "Trades          6" in text
    assert "Ledger verified intact" in text and "far too few" in text
    f = tmp_path / "2026-10-26" / "summary.json"
    f.write_text(f.read_text().replace('"net": 20.0', '"net": 9999.0'))
    text, code = build_report(str(tmp_path), 100_000)
    assert code == 2 and "INTEGRITY" in text


def test_report_flags_strategy_changes_and_empty(tmp_path):
    assert build_report(str(tmp_path), 1e5)[0].startswith("No days recorded")
    rec(tmp_path, date(2026, 10, 26), [trade()], rules="v: 1\n")
    rec(tmp_path, date(2026, 10, 27), [trade()], rules="v: 2\n")
    assert "strategy changed" in build_report(str(tmp_path), 1e5)[0]


# --- scheduler ---------------------------------------------------------
def test_launchd_plist_contents():
    data = launchd_plist(Path("/p"), Path("/p/.venv/bin/python"), mode="paper", hour=8, minute=20)
    d = plistlib.loads(data)
    assert d["ProgramArguments"][:2] == ["/usr/bin/caffeinate", "-i"]  # keeps the Mac awake while it runs
    assert d["ProgramArguments"][2:5] == ["/p/.venv/bin/python", "-m", "nse_trader.run"]
    assert "--unattended" in d["ProgramArguments"] and "paper" in d["ProgramArguments"]
    assert [x["Weekday"] for x in d["StartCalendarInterval"]] == [1, 2, 3, 4, 5]
    assert all((x["Hour"], x["Minute"]) == (8, 20) for x in d["StartCalendarInterval"])
    assert d["WorkingDirectory"] == "/p" and d["RunAtLoad"] is False


def test_live_trading_cannot_be_scheduled_and_bad_times_rejected():
    with pytest.raises(ValueError, match="live"):
        launchd_plist(Path("/p"), Path("/py"), mode="live", hour=8, minute=20)
    with pytest.raises(ValueError):
        launchd_plist(Path("/p"), Path("/py"), mode="paper", hour=25, minute=0)
    with pytest.raises(ValueError):
        launchd_plist(Path("/p"), Path("/py"), mode="bogus", hour=8, minute=0)


# --- a whole day on a fake clock ---------------------------------------
class Clock:
    def __init__(self, t):
        self.t = t

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += timedelta(seconds=s)


def day_rows(d, px=100.0, bars=75):
    out = []
    t = datetime(d.year, d.month, d.day, 9, 15)
    for i in range(bars):
        c = px + (i % 5) * 0.2
        out.append({"date": (t + timedelta(minutes=5 * i)).strftime("%Y-%m-%dT%H:%M:%S+0530"),
                    "open": c, "high": c + 0.3, "low": c - 0.3, "close": c, "volume": 1000})
    return out


def test_run_day_end_to_end_with_fake_clock():
    d = date(2026, 10, 26)
    fake = FakeKite()
    fake.candles[5003] = day_rows(d)  # 'AAA' -> token 5003
    clk = Clock(datetime(2026, 10, 26, 9, 0))
    feed = KiteCandleFeed(fake, ["AAA"], now=clk.now, sleep=clk.sleep)
    n = Notifier(environ={}, platform="linux", echo=lambda *_: None)
    res = run_day(fake, load_rules(), RunOptions(symbols="AAA"), n, feed=feed,
                  now=clk.now, sleep=clk.sleep)
    assert res.symbols == ["AAA"] and res.candles_seen == 75
    assert all(t.net_pnl == t.gross_pnl - t.costs for t in res.trades)
    assert not any("No market data" == title for title, _ in n.sent)


def test_run_day_aborts_without_data_and_does_not_look_like_a_trading_day():
    fake = FakeKite()  # no candles at all, as on an unannounced holiday
    clk = Clock(datetime(2026, 10, 26, 9, 0))
    feed = KiteCandleFeed(fake, ["AAA"], now=clk.now, sleep=clk.sleep)
    n = Notifier(environ={}, platform="linux", echo=lambda *_: None)
    res = run_day(fake, load_rules(), RunOptions(symbols="AAA"), n, feed=feed, now=clk.now, sleep=clk.sleep)
    assert res.candles_seen == 0 and res.trades == []
    assert any(title == "No market data" for title, _ in n.sent)
    assert clk.t < datetime(2026, 10, 26, 10, 0)  # gave up at 09:50, did not idle until the close


def test_schedule_keeps_the_venv_python_not_the_system_one(tmp_path, monkeypatch):
    """Regression: resolving the venv symlink pointed the job at an interpreter without our packages."""
    import os
    import sys

    from nse_trader import schedule

    real = tmp_path / "system" / "python3"
    real.parent.mkdir()
    real.write_text("")
    venv_py = tmp_path / "venv" / "bin" / "python"
    venv_py.parent.mkdir(parents=True)
    os.symlink(real, venv_py)
    monkeypatch.setattr(sys, "executable", str(venv_py))
    monkeypatch.chdir(tmp_path)
    assert schedule.main(["--mode", "paper", "--out", str(tmp_path / "x.plist")]) == 0
    args = plistlib.loads((tmp_path / "x.plist").read_bytes())["ProgramArguments"]
    assert str(venv_py) in args and str(real) not in args


# --- regressions from the first real Kite probe (2026-10-26) --------------
class SpyBroker:
    """Stands in for a live broker: records whether square-off was requested."""
    positions: dict = {}
    trades: list = []
    halted = False

    def __init__(self):
        self.closed_at = []

    def on_candle(self, c): ...
    def close_all(self): self.closed_at.append("close_all")
    def pending_symbols(self): return set()
    def day_pnl(self): return 0.0
    def equity(self): return 100_000.0
    def reset_day(self): ...


def test_square_off_fires_from_the_clock_when_no_candle_arrives_near_the_close():
    """The broker may send no candle at or after the square-off time, so it cannot wait for one."""
    from nse_trader.engine import Engine
    spy = SpyBroker()
    eng = Engine(load_rules().config, [], broker=spy)
    last = Candle("AAA", datetime(2026, 10, 26, 15, 0), 100, 101, 99, 100, 1)
    eng._step(last)  # the last candle that will arrive before the square-off time
    assert spy.closed_at == []
    eng.tick(datetime(2026, 10, 26, 15, 4))
    assert spy.closed_at == []  # not yet 15:05
    eng.tick(datetime(2026, 10, 26, 15, 5, 5))
    eng.tick(datetime(2026, 10, 26, 15, 10))
    assert spy.closed_at == ["close_all"]  # exactly once
    eng.tick(datetime(2026, 10, 27, 15, 10))  # a different day than the one being traded: ignored
    assert spy.closed_at == ["close_all"]


def test_square_off_default_is_before_continuous_trading_ends_at_1515():
    from datetime import time
    from nse_trader.config import RiskConfig
    assert RiskConfig().square_off < time(15, 15) and load_rules().config.risk.square_off < time(15, 15)


def test_stream_calls_on_tick_every_wakeup_even_without_candles():
    fake = FakeKite()
    clk = Clock(datetime(2026, 10, 26, 15, 11))
    feed = KiteCandleFeed(fake, ["AAA"], now=clk.now, sleep=clk.sleep)
    ticks = []
    list(feed.stream(until=datetime(2026, 10, 26, 15, 31), on_tick=ticks.append))
    assert len(ticks) >= 3 and ticks[0] == datetime(2026, 10, 26, 15, 11)


def test_run_day_squares_off_by_clock_when_the_feed_ends_at_1510():
    d = date(2026, 10, 26)
    fake = FakeKite()
    fake.candles[5003] = day_rows(d, bars=72)  # bars 09:15 .. 15:10, like the real Kite data
    clk = Clock(datetime(2026, 10, 26, 9, 0))
    feed = KiteCandleFeed(fake, ["AAA"], now=clk.now, sleep=clk.sleep)
    res = run_day(fake, load_rules(), RunOptions(symbols="AAA"),
                  Notifier(environ={}, platform="linux", echo=lambda *_: None),
                  feed=feed, now=clk.now, sleep=clk.sleep)
    assert res.candles_seen == 72


def test_option_chain_uses_the_real_query_form_and_expiry_field():
    from nse_trader.optionchain.kite import fetch_chain
    f = FakeKite()
    rows = [{"tradingsymbol": "AAA26NOV100CE", "strike": 100, "expiry_date": "2026-11-23",
             "instrument_type": "CE"},
            {"tradingsymbol": "AAA26NOV100PE", "strike": 100, "expiry_date": "2026-11-23",
             "instrument_type": "PE"},
            {"tradingsymbol": "AAA26NOVFUT", "strike": 0, "expiry_date": "2026-11-23",
             "instrument_type": "FUT"}]  # the server also returns futures under the same query
    f.options["AAA"] = rows
    for r in rows:
        f.quotes[f"NFO:{r['tradingsymbol']}"] = {"oi": 10, "volume": 1, "last_price": 5}
    ch = fetch_chain(f, "AAA", 100.0, date(2026, 10, 26), now=datetime(2026, 10, 26, 9, 8))
    assert ch is not None and {r.right for r in ch.rows} == {"CE", "PE"}  # FUT ignored
    queries = [a["query"] for t, a in f.calls if t == "search_instruments"]
    assert queries == ["NFO:AAA"]  # NSE:AAA returns [] on the real server
    # the old assumption (field "expiry") must not silently produce a chain
    f2 = FakeKite()
    f2.options["AAA"] = [{**r, "expiry": r.pop("expiry_date")} for r in rows]
    assert fetch_chain(f2, "AAA", 100.0, date(2026, 10, 26)) is None


def test_search_instruments_with_limit_returns_a_data_wrapper_which_resolve_tokens_handles():
    class Wrapped(FakeKite):
        def _t_search_instruments(self, a):  # real shape when `limit` is passed
            return {"data": [{"tradingsymbol": "AAA", "exchange": "NSE", "instrument_token": 777}],
                    "pagination": {"total": 1}}

    f = Wrapped()
    feed = KiteCandleFeed(f, ["AAA"])
    feed.resolve_tokens()
    assert feed._tokens == {"AAA": 777}


# --- retries and pacing (real server returns -32603 in bursts) -------------
def make_session(script, **kw):
    """McpSession without a network connection; `script` yields results/exceptions per call."""
    from nse_trader.kite.mcp_client import McpSession
    s = object.__new__(McpSession)
    s._timeout, s._min_interval, s._last_call = 20.0, kw.get("min_interval", 0.0), -1e9  # long ago
    sleeps = []
    s._sleep = sleeps.append
    s._clock = kw.get("clock", lambda: 0.0)
    it = iter(script)

    def run(coro, timeout=None):
        item = next(it)
        if isinstance(item, Exception):
            raise item
        return item

    s._run = run
    s._session = type("S", (), {"call_tool": lambda self, name, args: None})()
    return s, sleeps


def ok(text):
    from types import SimpleNamespace as NS
    return NS(content=[NS(text=text)], is_error=False)


def test_read_only_calls_retry_transient_server_errors():
    from mcp.shared.exceptions import MCPError
    boom = MCPError(code=-32603, message="Server returned an error response")
    s, sleeps = make_session([boom, boom, ok('{"a": 1}')])
    assert s.call("search_instruments", {"query": "x"}) == {"a": 1}
    assert sleeps == [0.5, 1.5]  # backed off between attempts


def test_gives_up_after_the_retry_budget_and_raises_tool_error():
    from mcp.shared.exceptions import MCPError
    boom = MCPError(code=-32603, message="Server returned an error response")
    s, sleeps = make_session([boom] * 10)
    with pytest.raises(ToolError, match="-32603"):
        s.call("get_quotes", {})
    assert len(sleeps) == 3


def test_order_tools_are_never_retried():
    from mcp.shared.exceptions import MCPError
    boom = MCPError(code=-32603, message="Server returned an error response")
    for tool in ("place_order", "modify_order", "cancel_order", "place_gtt_order", "delete_gtt_order"):
        s, sleeps = make_session([boom, ok("{}")])  # a second attempt would succeed: it must not be made
        with pytest.raises(ToolError):
            s.call(tool, {})
        assert sleeps == [], tool


def test_non_transient_errors_are_not_retried():
    from mcp.shared.exceptions import MCPError
    s, sleeps = make_session([MCPError(code=-32602, message="Invalid params"), ok("{}")])
    with pytest.raises(ToolError):
        s.call("get_ltp", {})
    assert sleeps == []
    from types import SimpleNamespace as NS
    s, sleeps = make_session([NS(content=[NS(text="Please log in first")], is_error=True), ok("{}")])
    with pytest.raises(ToolError, match="log in"):
        s.call("get_profile")
    assert sleeps == []  # tool-level errors (e.g. not logged in) are the caller's business


def test_calls_are_paced():
    t = [0.0]
    s, sleeps = make_session([ok("1"), ok("2")], min_interval=0.2, clock=lambda: t[0])
    s.call("get_ltp", {})
    t[0] = 0.05  # only 50 ms later
    s.call("get_ltp", {})
    assert sleeps and sleeps[0] == pytest.approx(0.15)


def test_a_failing_symbol_is_skipped_not_fatal_in_poll():
    class Flaky(FakeKite):
        def _t_search_instruments(self, a):
            if "BAD" in a["query"]:
                raise ToolError("search_instruments: MCP error -32603")
            return super()._t_search_instruments(a)

    f = Flaky()
    f.candles[5003] = day_rows(date(2026, 10, 26), bars=10)  # AAA
    feed = KiteCandleFeed(f, ["BAD", "AAA"], now=lambda: datetime(2026, 10, 26, 12, 0))
    got = feed.poll()
    assert got and {c.symbol for c in got} == {"AAA"}


def test_ticks_flag_requires_the_direct_connection():
    from nse_trader.run import main
    with pytest.raises(SystemExit) as e:
        main(["--ticks", "--symbols", "AAA"])
    assert e.value.code == 2  # argparse error: --ticks needs --connect


def test_keep_awake_can_be_turned_off():
    d = plistlib.loads(launchd_plist(Path("/p"), Path("/py"), mode="paper", hour=8, minute=20, keep_awake=False))
    assert d["ProgramArguments"][0] == "/py"
