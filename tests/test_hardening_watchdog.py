from datetime import date, datetime, timedelta

import pytest
from fakes import FakeKite

from nse_trader.kite.feed import KiteCandleFeed
from nse_trader.notify import Notifier
from nse_trader.rules import load_rules, parse_rules, RulesError
from nse_trader.run import RunOptions, run_day
from nse_trader.watchdog import FLATTEN, OK, STALE, FeedWatchdog
from test_rules import edited

D = datetime(2026, 10, 26)


def at(h, m, s=0):
    return D.replace(hour=h, minute=m, second=s)


def test_not_armed_until_the_first_data_arrives():
    w = FeedWatchdog()
    assert w.check(at(11, 0)).state == OK  # nothing ever arrived: that is the no-data abort's job, not ours


def test_normal_five_minute_cadence_never_trips_it():
    w = FeedWatchdog()
    w.candle(at(10, 0))
    for m in range(1, 300):  # a check every minute for 5 hours, a candle every 5 minutes
        now = at(10, 0) + timedelta(minutes=m)
        if m % 5 == 0:
            w.candle(now)
        assert w.check(now).state == OK


def test_goes_stale_then_flattens_and_reports_each_change_exactly_once():
    w = FeedWatchdog(stale_after_s=480, flatten_after_s=900)
    w.candle(at(11, 0))
    assert not w.check(at(11, 7)).changed
    s1 = w.check(at(11, 8, 1))
    assert (s1.state, s1.changed) == (STALE, True) and "8 min" in s1.reason
    assert not w.check(at(11, 12)).changed  # still stale: no alert spam
    s2 = w.check(at(11, 15, 1))
    assert (s2.state, s2.changed) == (FLATTEN, True)
    assert not w.check(at(11, 40)).changed and w.check(at(11, 40)).state == FLATTEN


def test_recovers_from_stale_but_never_from_flatten():
    w = FeedWatchdog()
    w.candle(at(11, 0))
    assert w.check(at(11, 9)).state == STALE
    back = w.candle(at(11, 10))
    assert (back.state, back.changed) == (OK, True)
    assert w.check(at(11, 11)).state == OK
    w2 = FeedWatchdog()
    w2.candle(at(11, 0))
    assert w2.check(at(11, 16)).state == FLATTEN
    assert w2.candle(at(11, 17)).state == FLATTEN  # data is back, but we already got out: we stay out


def test_silence_outside_the_session_is_normal():
    w = FeedWatchdog(session=(at(9, 20).time(), at(15, 5).time()))
    w.candle(at(15, 0))
    assert w.check(at(16, 30)).state == OK  # after the close nothing arrives, and that is fine


def test_a_silent_tick_socket_is_caught_long_before_a_silent_candle_stream():
    class T:
        connected = type("E", (), {"is_set": staticmethod(lambda: True)})()
        age = 0.0

        def feed_age(self):
            return self.age

    t = T()
    w = FeedWatchdog(ticker=t, tick_stale_s=20)
    w.candle(at(11, 0))
    assert w.check(at(11, 1)).state == OK
    t.age = 45.0  # candles are only 1 minute old, but the socket has been silent for 45 s
    st = w.check(at(11, 1, 30))
    assert st.state == STALE and "tick feed silent" in st.reason


def test_disconnected_ticker_is_not_double_counted():
    class T:
        connected = type("E", (), {"is_set": staticmethod(lambda: False)})()

        def feed_age(self):
            return 999.0

    w = FeedWatchdog(ticker=T())
    w.candle(at(11, 0))
    assert w.check(at(11, 1)).state == OK  # a socket that is down is handled by its own reconnect logic


def test_rejects_nonsense_thresholds():
    with pytest.raises(ValueError):
        FeedWatchdog(stale_after_s=600, flatten_after_s=300)


def test_thresholds_come_from_rules_and_are_validated():
    f = load_rules().feed
    assert (f.stale_after_s, f.flatten_after_s, f.tick_stale_s) == (480, 900, 20)
    with pytest.raises(RulesError, match="at least stale_after_s"):
        parse_rules(edited(**{"data.flatten_after_s": 100}))
    with pytest.raises(RulesError, match="outside allowed range"):
        parse_rules(edited(**{"data.stale_after_s": 5}))


# --- the whole day with a feed that dies --------------------------------------------------
class Clock:
    def __init__(self, t):
        self.t = t

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += timedelta(seconds=s)


def rows(until_h, until_m, px=100.0):
    out, t = [], datetime(2026, 10, 26, 9, 15)
    while t.hour * 60 + t.minute <= until_h * 60 + until_m:
        c = px + (t.minute % 5) * 0.1
        out.append({"date": t.strftime("%Y-%m-%dT%H:%M:%S+0530"), "open": c, "high": c + 0.2, "low": c - 0.2,
                    "close": c, "volume": 1000})
        t += timedelta(minutes=5)
    return out


def run_with_feed_ending_at(h, m):
    fake = FakeKite()
    fake.candles[5003] = rows(h, m)
    clk = Clock(datetime(2026, 10, 26, 9, 0))
    feed = KiteCandleFeed(fake, ["AAA"], now=clk.now, sleep=clk.sleep)
    n = Notifier(environ={}, platform="linux", echo=lambda *_: None)
    res = run_day(fake, load_rules(), RunOptions(symbols="AAA"), n, feed=feed, now=clk.now, sleep=clk.sleep)
    return res, n


def test_a_feed_that_dies_mid_day_is_flagged_stale_then_flattened():
    res, n = run_with_feed_ending_at(11, 0)
    titles = [t for t, _ in n.sent]
    assert "Data feed stale" in titles and "Data feed lost" in titles
    assert titles.index("Data feed stale") < titles.index("Data feed lost")
    assert titles.count("Data feed stale") == 1  # one alert, not one per 5-second wake-up
    assert any("flattened" in e for e in res.events)


def test_a_healthy_feed_raises_no_data_alerts():
    _, n = run_with_feed_ending_at(15, 25)
    assert not [t for t, _ in n.sent if t.startswith("Data feed")]
