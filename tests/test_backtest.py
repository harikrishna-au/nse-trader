import math
from datetime import date, datetime, timedelta

import pandas as pd
import pytest

from nse_trader.backtest.metrics import bootstrap_ci, max_drawdown, summarize
from nse_trader.backtest.runner import AtrGapSelector, daily_bars, run_backtest
from nse_trader.backtest.store import CandleStore
from nse_trader.backtest.walkforward import grid, walk_forward
from nse_trader.backtest.yahoo import df_to_candles, quality_report
from nse_trader.config import Config, CostModel
from nse_trader.models import Candle, Side, Trade
from nse_trader.premarket.ranker import Weights
from nse_trader.strategies.controls import RandomEntry
from nse_trader.strategies.orb import ORB

FREE = Config(costs=CostModel(slippage_pct=0.0, brokerage_pct=0, brokerage_cap=0, stt_sell_pct=0,
                              exchange_txn_pct=0, sebi_pct=0, stamp_buy_pct=0, gst_pct=0))


def session(day, sym, o, path):
    """75 five-minute bars; `path(i)` gives the close of bar i; high/low +-0.3 around it."""
    out, prev = [], o
    t = datetime(day.year, day.month, day.day, 9, 15)
    for i in range(75):
        c = path(i)
        out.append(Candle(sym, t + timedelta(minutes=5 * i), prev, max(prev, c) + 0.3,
                          min(prev, c) - 0.3, c, 1000))
        prev = c
    return out


def trend_up(i):  # breaks out of the opening range at bar 3 and keeps rising
    return 100.0 if i < 3 else 100.0 + 0.4 * (i - 2)


def flat(i):
    return 100.0


def days(n, start=date(2026, 9, 1)):
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


# --- store -------------------------------------------------------------
def test_store_roundtrip_filters_and_upsert():
    st = CandleStore(":memory:")
    a = session(date(2026, 9, 1), "AAA", 100, flat)
    b = session(date(2026, 9, 1), "BBB", 50, flat)
    st.upsert("5minute", a + b)
    st.upsert("5minute", a)  # idempotent
    assert len(st.load("5minute")) == 150
    assert {c.symbol for c in st.load("5minute", ["AAA"])} == {"AAA"}
    assert st.symbols("5minute") == ["AAA", "BBB"]
    cut = datetime(2026, 9, 1, 10, 0)
    assert all(c.ts >= cut for c in st.load("5minute", start=cut))
    assert st.load("1minute") == []
    assert st.load("5minute")[0].ts <= st.load("5minute")[-1].ts


# --- yahoo conversion --------------------------------------------------
def test_df_to_candles_converts_tz_filters_session_drops_bad_rows():
    idx = pd.DatetimeIndex(["2026-10-26 09:15", "2026-10-26 09:20", "2026-10-26 15:30",
                            "2026-10-26 03:00", "2026-10-26 09:25"], tz="Asia/Kolkata")
    df = pd.DataFrame({"Open": [100, 101, 102, 103, float("nan")], "High": [101] * 5,
                       "Low": [99] * 5, "Close": [100.5] * 5, "Volume": [0, 5, 5, 5, 5]}, index=idx)
    cs = df_to_candles("AAA", df)
    assert [c.ts.strftime("%H:%M") for c in cs] == ["09:15", "09:20"]  # 15:30, 03:00, NaN dropped
    assert cs[0].ts.tzinfo is None and cs[0].volume == 0


def test_df_to_candles_converts_from_utc():
    idx = pd.DatetimeIndex(["2026-10-26 03:45"], tz="UTC")  # 09:15 IST
    df = pd.DataFrame({"Open": [1.0], "High": [2.0], "Low": [0.5], "Close": [1.5], "Volume": [3]}, index=idx)
    assert df_to_candles("A", df)[0].ts == datetime(2026, 10, 26, 9, 15)


def test_quality_report_flags_short_days_and_zero_first_bar():
    good = session(date(2026, 9, 1), "AAA", 100, flat)
    short = session(date(2026, 9, 2), "AAA", 100, flat)[:40]
    short[0] = Candle("AAA", short[0].ts, 100, 101, 99, 100, 0)
    q = quality_report(good + short)
    assert q["short_days"] == 1 and q["zero_volume_first_bar"] == 1 and q["symbol_days"] == 2


# --- metrics -----------------------------------------------------------
def trade(net, d=date(2026, 9, 1), hour=11):
    t = datetime(d.year, d.month, d.day, hour)
    return Trade("A", Side.BUY, 1, 100, 100 + net, t, t, net, 0.0, "target", "x")


def test_max_drawdown():
    assert max_drawdown([10, -5, -5, 20, -30]) == 30
    assert max_drawdown([1, 2, 3]) == 0


def test_bootstrap_ci_brackets_mean_and_widens_with_noise():
    lo, hi = bootstrap_ci([1.0] * 50)
    assert lo == hi == 1.0
    vals = [10, -8, 12, -9, 11, -10, 9, -7] * 5
    lo, hi = bootstrap_ci(vals)
    assert lo < sum(vals) / len(vals) < hi and lo < 0 < hi  # noisy zero-mean data: CI spans 0
    assert bootstrap_ci([]) == (0.0, 0.0)


def test_summarize_known_numbers():
    ds = days(3)
    ts = [trade(100, ds[0]), trade(-50, ds[0]), trade(30, ds[1])]
    s = summarize(ts, ds, 100_000)
    assert (s.trades, s.net, s.win_rate) == (3, 80, pytest.approx(2 / 3))
    assert s.profit_factor == pytest.approx(130 / 50) and s.max_drawdown == 50
    assert s.ret_pct == pytest.approx(0.0008) and s.days == 3
    assert not s.edge_distinguishable  # 3 trades can't prove anything


def test_summarize_empty():
    s = summarize([], days(2), 1000)
    assert s.trades == 0 and s.net == 0 and not s.edge_distinguishable


def test_clear_edge_is_flagged_distinguishable():
    s = summarize([trade(5 + (i % 3)) for i in range(60)], days(5), 1000)
    assert s.edge_distinguishable and s.ci_low > 0


# --- runner, selector --------------------------------------------------
def test_daily_bars_aggregate():
    d = daily_bars(session(date(2026, 9, 1), "AAA", 100, trend_up))["AAA"]
    assert len(d) == 1 and d[0].open == 100 and d[0].close == trend_up(74)
    assert d[0].high >= d[0].close and d[0].low <= 100


def test_run_backtest_trending_stock_makes_money_each_day():
    cs = [c for d in days(3) for c in session(d, "AAA", 100, trend_up)]
    r = run_backtest(cs, FREE, [ORB(range_candles=3, rr=2.0)])
    assert len(r.days) == 3 and r.summary.trades == 3 and r.summary.net > 0
    assert all(t.side is Side.BUY for t in r.trades)


def test_costs_reduce_net():
    cs = [c for d in days(3) for c in session(d, "AAA", 100, trend_up)]
    free = run_backtest(cs, FREE, [ORB()]).summary
    paid = run_backtest(cs, Config(), [ORB()]).summary
    assert paid.net < free.net and paid.costs > 0 and paid.gross == pytest.approx(free.gross, rel=0.05)


def volatile(i):  # alternating moves -> large ATR
    return 100.0 + (3.0 if i % 2 else -3.0) * (1 if i < 3 else 1)


def test_selector_prefers_volatile_gapping_stock_and_needs_history():
    ds = days(8)
    cs = []
    for d in ds:
        cs += session(d, "QUIET", 100, flat)
        cs += session(d, "WILD", 100, volatile)
    sel = AtrGapSelector(daily_bars(cs), top_n=1, stage1_n=2, atr_period=3,
                         weights=Weights(min_price=10))
    assert sel.pick(ds[0]) is None  # no prior history
    assert sel.pick(ds[5]) == ["WILD"]


def test_selector_restricts_traded_symbols_and_only_days():
    ds = days(8)
    cs = []
    for d in ds:
        cs += session(d, "TREND", 100, trend_up)
        cs += session(d, "WILD", 100, volatile)
    sel = AtrGapSelector(daily_bars(cs), top_n=1, stage1_n=2, atr_period=3,
                         weights=Weights(min_price=10))
    r = run_backtest(cs, FREE, [ORB()], sel)
    assert ds[0] in r.skipped_days  # no history yet
    assert len({t.symbol for t in r.trades}) <= 1
    sub = run_backtest(cs, FREE, [ORB()], sel, only_days={ds[6], ds[7]})
    assert set(sub.days) <= {ds[6], ds[7]}


# --- control strategy --------------------------------------------------
def test_random_entry_deterministic_and_seed_sensitive():
    cs = [c for d in days(10) for c in session(d, "AAA", 100, flat)]
    a = run_backtest(cs, FREE, [RandomEntry(seed=1)]).trades
    b = run_backtest(cs, FREE, [RandomEntry(seed=1)]).trades
    c = run_backtest(cs, FREE, [RandomEntry(seed=2)]).trades
    assert [(t.opened_at, t.side) for t in a] == [(t.opened_at, t.side) for t in b]
    assert [(t.opened_at, t.side) for t in a] != [(t.opened_at, t.side) for t in c]


def test_random_entry_has_orb_like_risk_geometry():
    cs = session(date(2026, 9, 1), "AAA", 100, flat)
    st = RandomEntry(range_candles=3, rr=2.0, seed=0)
    sigs = [s for i, c in enumerate(cs) if (s := st.on_candle(c, cs[: i + 1]))]
    assert len(sigs) == 1  # once per symbol per day
    s = sigs[0]
    height = 0.6 + 0.0  # flat bars span 99.7..100.3
    assert abs(abs(s.target - 100) - 2 * abs(s.stop - 100)) < 1e-9


# --- walk-forward ------------------------------------------------------
def test_grid():
    assert len(grid({"a": [1, 2], "b": [3, 4, 5]})) == 6


def test_walk_forward_picks_on_train_and_scores_only_on_test():
    ds = days(30)
    cs = [c for d in ds for c in session(d, "AAA", 100, trend_up)]
    spec = {"rr": [0.5, 2.0]}
    build = lambda p: [ORB(range_candles=3, rr=p["rr"])]
    res = walk_forward(cs, FREE, spec, build, None, train_days=10, test_days=5, min_train_trades=3)
    assert len(res.folds) == 4  # 30 days: windows of 15, rolled by 5
    for f in res.folds:
        assert set(f.train_days).isdisjoint(f.test_days)
        assert max(f.train_days) < min(f.test_days)  # never trains on the future
    assert len(res.oos_days) == 20 and res.oos.trades == len(res.oos_trades)
    assert {t.closed_at.date() for t in res.oos_trades} <= set(res.oos_days)
    assert all(not math.isnan(v) for v in (res.is_avg_per_day, res.oos_avg_per_day))


def test_walk_forward_skips_folds_with_too_few_training_trades():
    cs = [c for d in days(15) for c in session(d, "AAA", 100, flat)]  # never breaks out
    res = walk_forward(cs, FREE, {"rr": [1.0]}, lambda p: [ORB(rr=p["rr"])], None, 10, 5,
                       min_train_trades=1)
    assert res.folds == [] and res.oos.trades == 0


# --- data gaps ---------------------------------------------------------
def gappy_day(day):
    """A trending day whose series stops at 15:00: no candle at or after the 15:05 square-off ever arrives,
    so the position cannot be closed by the normal path."""
    return [c for c in session(day, "AAA", 100, trend_up) if c.ts.time() <= datetime(2000, 1, 1, 15, 0).time()]


def test_missing_closing_bars_force_close_instead_of_crashing():
    d1, d2 = days(2)
    # high rr so the target is never hit and the position is still open when the data ends
    r = run_backtest(gappy_day(d1) + session(d2, "AAA", 100, trend_up), FREE, [ORB(rr=50.0)])
    assert r.forced_closes >= 1
    assert r.trades[0].exit_reason == "eod_forced" and r.trades[0].closed_at.date() == d1


def test_final_day_position_is_settled():
    (d1,) = days(1)
    r = run_backtest(gappy_day(d1), FREE, [ORB(rr=50.0)])
    assert r.forced_closes == 1 and len(r.trades) == 1


def test_live_style_broker_still_fails_loudly_on_overnight_position():
    from nse_trader.engine import Engine

    class NoForce:  # a broker without force_close_all, like KiteMcpBroker
        positions = {"X": object()}
        halted = False
        trades = []

        def reset_day(self): ...

    eng = Engine(FREE, [], broker=NoForce())
    with pytest.raises(AssertionError, match="carried overnight"):
        eng._close_leftovers()


def test_quality_report_counts_missing_closing_bars():
    q = quality_report(gappy_day(date(2026, 9, 1)) + session(date(2026, 9, 2), "AAA", 100, flat))
    assert q["missing_closing_bars"] == 1
