from datetime import date, datetime, timedelta

import pytest
from fakes import FakeKite

from nse_trader.backtest.store import CandleStore
from nse_trader.kite.history import MAX_DAYS, download, quality, windows
from nse_trader.kite.mcp_client import ToolError
from nse_trader.models import Candle

D = date


def rows_for(start: D, end: D, bars=3):
    out, d = [], start
    while d <= end:
        if d.weekday() < 5:
            for i in range(bars):
                t = datetime(d.year, d.month, d.day, 9, 15) + timedelta(minutes=5 * i)
                out.append({"date": t.strftime("%Y-%m-%dT%H:%M:%S+0530"), "open": 100, "high": 101, "low": 99,
                            "close": 100.5, "volume": 10})
        d += timedelta(days=1)
    return out


class RangeKite(FakeKite):
    """History endpoint that behaves like Kite: honours from/to and rejects too-wide requests."""

    def __init__(self, listed_from: D | None = None, fail_windows=(), **kw):
        super().__init__(**kw)
        self.listed_from, self.fail_windows, self.requests = listed_from or D(2000, 1, 1), set(fail_windows), []

    def _t_get_historical_data(self, a):
        f = datetime.strptime(a["from_date"], "%Y-%m-%d %H:%M:%S").date()
        t = datetime.strptime(a["to_date"], "%Y-%m-%d %H:%M:%S").date()
        self.requests.append((f, t))
        span = (t - f).days + 1
        if span > MAX_DAYS[a["interval"]]:
            raise ToolError(f"get_historical_data: interval exceeds max limit: {MAX_DAYS[a['interval']]} days (asked {span})")
        if (f, t) in self.fail_windows:
            raise ToolError("get_historical_data: MCP error -32603: Server returned an error response")
        return rows_for(max(f, self.listed_from), t)


# --- windows -----------------------------------------------------------------
def test_windows_cover_the_range_newest_first_within_the_cap():
    w = windows(D(2026, 1, 1), D(2026, 10, 26), 100)
    assert w[0][1] == D(2026, 10, 26) and w[-1][0] == D(2026, 1, 1)
    assert all((e - s).days + 1 <= 100 for s, e in w)
    for (s1, e1), (s2, e2) in zip(w, w[1:]):
        assert e2 == s1 - timedelta(days=1)  # contiguous, no gaps, no overlap
    covered = sum((e - s).days + 1 for s, e in w)
    assert covered == (D(2026, 10, 26) - D(2026, 1, 1)).days + 1


def test_windows_edge_cases():
    assert windows(D(2026, 10, 26), D(2026, 10, 26), 100) == [(D(2026, 10, 26), D(2026, 10, 26))]
    assert windows(D(2026, 10, 27), D(2026, 10, 26), 100) == []
    w = windows(D(2026, 1, 1), D(2026, 4, 10), 100)  # a 100-day range may straddle two grid cells
    assert 1 <= len(w) <= 2 and w[0][1] == D(2026, 4, 10) and w[-1][0] == D(2026, 1, 1)


def test_windows_are_stable_across_days_so_reruns_recognise_finished_work():
    a = windows(D(2026, 1, 1), D(2026, 10, 26), 100)
    b = windows(D(2026, 1, 1), D(2026, 10, 27), 100)  # a day later
    assert a[1:] == b[1:]  # only the newest (still-growing) window differs


# --- download ------------------------------------------------------------------
def run(fake, store, **kw):
    sleeps = []
    until = kw.pop("until", D(2026, 10, 26))
    rep = download(fake, kw.pop("symbols", {"AAA": ("NSE", "AAA")}), kw.pop("interval", "5minute"),
                   kw.pop("since", D(2026, 5, 1)), until, store, sleep=sleeps.append,
                   progress=lambda m: None, today=kw.pop("today", until + timedelta(days=1)), **kw)
    return rep, sleeps


def test_download_stores_bars_never_exceeds_the_cap_and_paces_requests():
    fake, store = RangeKite(), CandleStore(":memory:")
    rep, sleeps = run(fake, store)
    assert rep.requests == len(fake.requests) and 2 <= rep.requests <= 3 and not rep.failures  # 179 days
    assert all((t - f).days + 1 <= 100 for f, t in fake.requests)
    assert rep.bars == len(store.load("5minute", ["AAA"])) > 0
    assert sleeps == [0.4] * rep.requests  # paced for Kite's historical-API limit
    cov = store.coverage("5minute")["AAA"]
    assert cov[0].date() >= D(2026, 5, 1) and cov[1].date() <= D(2026, 10, 26)


def test_second_run_downloads_nothing_new():
    fake, store = RangeKite(), CandleStore(":memory:")
    run(fake, store)
    before = store.coverage("5minute")["AAA"][2]
    fake.requests.clear()
    rep, _ = run(fake, store)
    assert rep.requests == 0 and rep.skipped_chunks >= 2 and not fake.requests
    assert store.coverage("5minute")["AAA"][2] == before


def test_extending_the_range_never_refetches_finished_windows():
    fake, store = RangeKite(), CandleStore(":memory:")
    run(fake, store, since=D(2026, 8, 1))
    first = set(fake.requests)
    fake.requests.clear()
    rep, _ = run(fake, store, since=D(2026, 3, 1))
    assert rep.requests >= 1
    # nothing that was already fetched in full is fetched again (only a boundary window may overlap)
    assert not (set(fake.requests) & first - {w for w in first if w[0] <= D(2026, 8, 1)})
    assert store.coverage("5minute")["AAA"][0].date() <= D(2026, 3, 5)


def test_a_chunk_that_failed_in_the_MIDDLE_of_the_range_is_retried_not_forgotten():
    grid = windows(D(2026, 1, 1), D(2026, 10, 26), 100)
    middle = grid[1]
    fake, store = RangeKite(fail_windows=[middle]), CandleStore(":memory:")
    rep, _ = run(fake, store, since=D(2026, 1, 1))
    assert len(rep.failures) == 1  # newer AND older windows succeeded around it
    fake.fail_windows.clear()
    fake.requests.clear()
    rep2, _ = run(fake, store, since=D(2026, 1, 1))
    assert fake.requests == [middle] and not rep2.failures  # exactly the hole, nothing else
    rep3, _ = run(fake, store, since=D(2026, 1, 1))
    assert rep3.requests == 0


def test_the_window_containing_today_is_always_fetched_again():
    fake, store = RangeKite(), CandleStore(":memory:")
    run(fake, store, today=D(2026, 10, 26))  # "today" is the last day: its session is still forming
    fake.requests.clear()
    rep, _ = run(fake, store, today=D(2026, 10, 26))
    assert rep.requests == 1 and fake.requests[0][1] == D(2026, 10, 26)


def test_stops_going_back_once_the_instrument_did_not_exist():
    fake, store = RangeKite(listed_from=D(2026, 9, 1)), CandleStore(":memory:")
    rep, _ = run(fake, store, since=D(2020, 1, 1))  # asks for 6 years of a stock listed in September
    assert rep.requests <= 5 and rep.bars > 0  # gave up after two empty windows, not 22
    fake.requests.clear()
    rep2, _ = run(fake, store, since=D(2020, 1, 1))  # and the empty windows are remembered
    assert rep2.requests == 0


def test_a_failed_chunk_is_reported_and_the_rest_continue():
    newest = windows(D(2026, 5, 1), D(2026, 10, 26), 100)[0]
    fake, store = RangeKite(fail_windows=[newest]), CandleStore(":memory:")
    rep, _ = run(fake, store)
    assert len(rep.failures) == 1 and "-32603" in rep.failures[0] and "AAA" in rep.failures[0]
    assert rep.bars > 0  # the older windows still arrived
    fake.fail_windows.clear()
    fake.requests.clear()
    rep2, _ = run(fake, store)
    assert not rep2.failures and fake.requests == [newest]


def test_unresolvable_symbol_is_skipped_not_fatal():
    class NoToken(RangeKite):
        def _t_search_instruments(self, a):
            return [] if "BAD" in a["query"] else super()._t_search_instruments(a)

    fake, store = NoToken(), CandleStore(":memory:")
    rep, _ = run(fake, store, symbols={"BAD": ("NSE", "BAD"), "AAA": ("NSE", "AAA")})
    assert any("BAD" in f for f in rep.failures) and rep.per_symbol["AAA"] > 0 and "BAD" not in rep.per_symbol


def test_index_and_other_exchanges_use_their_own_query():
    fake, store = RangeKite(), CandleStore(":memory:")
    download(fake, {"NIFTY": ("NSE", "NIFTY 50")}, "5minute", D(2026, 10, 1), D(2026, 10, 26), store,
             sleep=lambda s: None, progress=lambda m: None)
    queries = [a["query"] for t, a in fake.calls if t == "search_instruments"]
    assert queries == ["NSE:NIFTY 50"]
    assert "NIFTY" in store.coverage("5minute")


def test_rejects_unknown_interval():
    with pytest.raises(ValueError):
        run(RangeKite(), CandleStore(":memory:"), interval="7minute")


def test_quality_report_flags_short_days_and_gaps():
    st = CandleStore(":memory:")
    bars = [Candle("AAA", datetime(2026, 9, 1, 9, 15) + timedelta(minutes=5 * i), 1, 1, 1, 1, 1) for i in range(75)]
    bars += [Candle("AAA", datetime(2026, 9, 2, 9, 15) + timedelta(minutes=5 * i), 1, 1, 1, 1, 1) for i in range(20)]
    bars += [Candle("AAA", datetime(2026, 9, 20, 9, 15), 1, 1, 1, 1, 1)]  # after a 18-day hole
    st.upsert("5minute", bars)
    (line,) = quality(st, "5minute")
    assert "3 days" in line and "short days   2" in line and "gaps>5d 1" in line


def test_coverage_summary():
    st = CandleStore(":memory:")
    st.upsert("5minute", [Candle("A", datetime(2026, 9, 1, 9, 15), 1, 1, 1, 1, 1),
                          Candle("A", datetime(2026, 9, 3, 9, 20), 1, 1, 1, 1, 1)])
    assert st.coverage("5minute")["A"] == (datetime(2026, 9, 1, 9, 15), datetime(2026, 9, 3, 9, 20), 2)
    assert st.coverage("day") == {}
