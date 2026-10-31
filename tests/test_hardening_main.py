import json

import pytest

import nse_trader.run as run_mod
from nse_trader.journal import load_summaries, record_day
from nse_trader.kite.connect_login import LoginFailed
from nse_trader.lock import InstanceLock
from test_hardening_guard import day


class Collect:
    """Stands in for Notifier so tests never pop real desktop notifications."""
    sent = []

    def __init__(self, *a, **k):
        Collect.sent = []

    def notify(self, title, msg):
        Collect.sent.append((title, msg))


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    monkeypatch.setattr(run_mod, "Notifier", Collect)


def argv(tmp, *extra):
    return ["--mode", "paper", "--symbols", "AAA", "--ignore-calendar", "--runs-dir", str(tmp / "runs"),
            "--lock-file", str(tmp / "lock"), "--state-dir", str(tmp / "state"), *extra]


class Opener:
    """Records whether anyone tried to log in, then fails the login so nothing real runs."""
    def __init__(self):
        self.called = 0

    def __call__(self, args, notifier):
        self.called += 1
        raise LoginFailed("test: stop here")


def losing_ledger(tmp, n=6):
    for i in range(n):
        day(tmp / "runs", i, -1500)  # 6 losing days in a row: the streak rule (and the 5-day rule) trips


def titles():
    return [t for t, _ in Collect.sent]


def test_a_tripped_guard_stops_everything_before_any_login(tmp_path):
    losing_ledger(tmp_path)
    op = Opener()
    assert run_mod.main(argv(tmp_path), opener=op) == 3
    assert op.called == 0  # it did not even try to log in
    assert "Trading guard tripped: not trading" in titles()
    msg = [m for t, m in Collect.sent if t.startswith("Trading guard tripped")][0]
    assert "--override-guard" in msg and "losing days in a row" in msg


def test_override_lets_the_run_proceed_and_says_so_loudly(tmp_path):
    losing_ledger(tmp_path)
    op = Opener()
    assert run_mod.main(argv(tmp_path, "--override-guard"), opener=op) == 1  # got as far as the (failing) login
    assert op.called == 1 and "Trading guard OVERRIDDEN" in titles()


def test_the_override_is_written_into_that_days_record(tmp_path):
    from nse_trader.config import RiskConfig
    from nse_trader.guard import evaluate
    losing_ledger(tmp_path)
    reasons = evaluate(str(tmp_path / "runs"), "paper", RiskConfig()).reasons
    record_day(tmp_path / "runs", __import__("datetime").date(2026, 2, 1), mode="paper", symbols=[], trades=[],
               rules_text="r", persona_text=None, events=[], extra={"guard_override": reasons})
    last = load_summaries(tmp_path / "runs")[-1]
    assert any("losing days" in r for r in last["guard_override"])  # auditable afterwards


def test_a_healthy_record_goes_straight_through_to_login(tmp_path):
    for i in range(6):
        day(tmp_path / "runs", i, 200)
    op = Opener()
    run_mod.main(argv(tmp_path), opener=op)
    assert op.called == 1 and not [t for t in titles() if "guard" in t.lower()]


def test_a_second_copy_is_refused_while_the_first_is_running(tmp_path):
    op = Opener()
    with InstanceLock(tmp_path / "lock", label="the first copy"):
        assert run_mod.main(argv(tmp_path), opener=op) == 4
    assert op.called == 0 and "Not started: already running" in titles()
    assert "the first copy" in [m for t, m in Collect.sent if t.startswith("Not started")][0]


def test_the_lock_is_released_even_when_the_run_fails(tmp_path):
    op = Opener()
    assert run_mod.main(argv(tmp_path), opener=op) == 1  # login fails
    assert run_mod.main(argv(tmp_path), opener=op) == 1  # ...and the next run is NOT blocked by a stale lock
    assert op.called == 2


def test_a_crash_inside_the_run_still_releases_the_lock(tmp_path):
    def boom(args, notifier):
        raise RuntimeError("unexpected")

    with pytest.raises(RuntimeError):
        run_mod.main(argv(tmp_path), opener=boom)
    with InstanceLock(tmp_path / "lock"):  # acquirable again
        pass


def test_paper_and_live_guards_are_independent_in_main(tmp_path):
    for i in range(6):
        day(tmp_path / "runs", i, -1500, mode="paper")
    op = Opener()
    assert run_mod.main(argv(tmp_path), opener=op) == 3  # paper is blocked
    # (live cannot be exercised here without --confirm-live and credentials, but its record is separate)
    from nse_trader.config import RiskConfig
    from nse_trader.guard import evaluate
    assert evaluate(str(tmp_path / "runs"), "live", RiskConfig()).ok
