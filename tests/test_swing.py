import random
from datetime import date, datetime, timedelta

import pandas as pd
import pytest

from nse_trader.models import Candle
from nse_trader.swing.data import df_to_daily
from nse_trader.swing.signals import (donchian, momentum_picks, rsi2_pullback, rsi_series, sma,
                                      trend_sma200, walk)
from nse_trader.swing.study import (DeliveryCosts, SwingTrade, Universe, build_trades, month_t,
                                    run_study, split_date, summarize)


def bars_from(closes, sym="AAA", start=date(2018, 1, 1), spread=0.005):
    out, d, prev = [], start, closes[0]
    for c in closes:
        while d.weekday() >= 5:
            d += timedelta(days=1)
        out.append(Candle(sym, datetime(d.year, d.month, d.day), prev, max(prev, c) * (1 + spread),
                          min(prev, c) * (1 - spread), c, 1000))
        prev, d = c, d + timedelta(days=1)
    return out


def universe(n_syms=20, days=1500, drift_spread=0.0, seed=1, noise=0.01):
    rng = random.Random(seed)
    out = {}
    for k in range(n_syms):
        mu = rng.uniform(-drift_spread, 2 * drift_spread) if drift_spread else 0.0
        px, closes = 100.0, []
        for _ in range(days):
            px *= 1 + mu + rng.gauss(0, noise)
            closes.append(px)
        out[f"S{k:02d}"] = bars_from(closes, f"S{k:02d}")
    return out


# --- indicators / state machine ---------------------------------------
def test_sma():
    assert sma([1, 2, 3, 4, 5], 3) == [None, None, 2.0, 3.0, 4.0]
    assert sma([1, 2], 5) == [None, None]


def test_rsi_series_is_ready_after_period_changes():
    r = rsi_series([1, 2, 3, 2, 3, 4], 2)
    assert r[:2] == [None, None] and r[2] == 100.0


def test_walk_entry_exit_fill_on_the_next_bar_and_drops_open_trades():
    c = [0, 0, 1, 1, 1, 0, 0, 1, 1, 1]  # decide at close of i, fill at open of i+1
    trades = walk(len(c), 0, enter=lambda i: c[i] == 1 and c[i - 1] == 0 if i else False,
                  leave=lambda j, e: c[j] == 0, max_hold=100)
    # enter signalled at close of 2 -> fill 3; exit signalled at close of 5 -> fill 6.
    # second entry signalled at 7 -> fill 8; no exit before data ends -> dropped, not marked to market
    assert trades == [(3, 6)]


def test_walk_max_hold_and_no_overlap():
    t = walk(30, 0, enter=lambda i: True, leave=lambda j, e: False, max_hold=5)
    assert all(b - a == 5 for a, b in t) and all(t[i][1] <= t[i + 1][0] for i in range(len(t) - 1))


def test_trend_sma200_buys_the_cross_and_sells_the_break():
    closes = [100.0] * 210 + [100 + i * 0.5 for i in range(1, 60)] + [130 - i for i in range(1, 60)]
    bars = bars_from(closes)
    (e, x), *_ = trend_sma200(bars)
    assert 210 <= e <= 215  # right after the up-cross
    assert closes[x - 1] < sma(closes, 200)[x - 1]  # decided on a close below the average


def test_rsi2_pullback_requires_uptrend_and_a_dip():
    up = [100 + i * 0.3 for i in range(300)]
    dip = up[:250] + [up[249] - 3, up[249] - 6, up[249] - 9] + up[253:]
    assert rsi2_pullback(bars_from(dip))  # dip inside an uptrend -> trade
    down = [200 - i * 0.3 for i in range(300)]
    dipd = down[:250] + [down[249] - 3, down[249] - 6] + down[252:]
    assert rsi2_pullback(bars_from(dipd)) == []  # below the 200-day -> no trade


def test_donchian_breakout_and_exit():
    closes = [100.0 + (i % 3) for i in range(80)] + [110 + i for i in range(20)] + [90.0] * 30
    trades = donchian(bars_from(closes))
    assert trades and trades[0][0] >= 80


def test_momentum_picks():
    closes = {"UP": [1.0] * 100 + [2.0], "FLAT": [1.0] * 101, "DOWN": [2.0] * 100 + [1.0]}
    idx = {s: 100 for s in closes}
    assert momentum_picks(closes, idx, lookback=50, top_n=2) == ["UP", "FLAT"]
    assert momentum_picks(closes, {"UP": 10}, lookback=50) == []  # not enough history


# --- costs, stats -------------------------------------------------------
def test_delivery_cost_is_about_a_third_of_a_percent():
    c = DeliveryCosts().round_trip()
    assert 0.0030 < c < 0.0036  # STT 0.2% + stamp 0.015% + fees + 0.1% slippage
    assert DeliveryCosts(slippage_each_side=0).round_trip() < 0.0025


def trade(m, excess=0.01, cost=0.003, day=1, strat="x"):
    d0 = date(2020, m, day)
    return SwingTrade(strat, "A", d0, d0 + timedelta(days=10), 0.02 + excess, 0.02, cost)


def test_trade_math():
    t = trade(1, excess=0.01)
    assert t.net == pytest.approx(0.03 - 0.003) and t.excess_net == pytest.approx(0.01 - 0.003)
    assert t.days == 10


def test_month_t_clusters_trades_within_a_month():
    one_month = [trade(1, 0.05) for _ in range(500)]  # 500 identical trades, one month
    assert month_t(one_month)[0] == 0.0 and month_t(one_month)[1] == 1  # one independent observation
    spread = [trade(m, 0.01 + 0.002 * (m % 3)) for m in range(1, 13) for _ in range(3)]
    t, n = month_t(spread)
    assert n == 12 and t > 3


def test_summarize_and_pass_logic():
    good = [trade(m, 0.02 + 0.003 * (m % 3)) for m in range(1, 13)]
    r = summarize("g", good)
    assert r.n == 12 and r.months == 12 and r.excess_net > 0 and r.net > 0 and r.passes
    assert not summarize("few", good[:5]).passes  # needs >= 12 months
    bad = [trade(m, -0.01 + 0.001 * (m % 3)) for m in range(1, 13)]
    assert not summarize("b", bad).passes
    assert summarize("empty", []).n == 0


def test_benchmark_excludes_own_symbol_and_needs_peers():
    uni = Universe(universe(8, days=300))
    s = "S00"
    d0, d1 = uni.bars[s][50].ts.date(), uni.bars[s][60].ts.date()
    others = [uni.open[o][d1] / uni.open[o][d0] - 1 for o in uni.open if o != s]
    assert uni.bench(d0, d1, s) == pytest.approx(sum(others) / len(others))
    assert Universe(universe(3, days=300)).bench(d0, d1, "S00") is None  # too few peers to benchmark


def test_df_to_daily_drops_bad_rows():
    idx = pd.DatetimeIndex(["2026-10-22", "2026-10-23", "2026-10-26"], tz="Asia/Kolkata")
    df = pd.DataFrame({"Open": [1.0, float("nan"), 3.0], "High": [2.0] * 3, "Low": [0.5] * 3,
                       "Close": [1.5] * 3, "Volume": [1, 2, 3]}, index=idx)
    out = df_to_daily("A", df)
    assert [c.ts.date() for c in out] == [date(2026, 10, 22), date(2026, 10, 26)]


# --- the whole study on synthetic markets --------------------------------
def test_study_detects_persistent_momentum_when_it_exists():
    rows, cut, cost, n = run_study(universe(20, days=1500, drift_spread=0.0008, seed=3))
    dev, hold = rows["S4 monthly momentum: top 10 by 126d return"]
    assert hold.excess_net > 0 and hold.t >= 2.5 and hold.passes
    assert n == 20 and cost > 0.003 and dev.n > hold.n * 0.8


def test_study_does_not_invent_edges_in_a_random_walk():
    for seed in (1, 2, 3, 4):
        rows, _, _, _ = run_study(universe(20, days=1500, drift_spread=0.0, seed=seed))
        assert not any(hold.passes for _, hold in rows.values()), seed


def test_holdout_is_strictly_after_development():
    uni = Universe(universe(12, days=900))
    trades = build_trades(uni, 0.003)
    cut = split_date(trades)
    for name, ts in trades.items():
        dev, hold = [t for t in ts if t.entry < cut], [t for t in ts if t.entry >= cut]
        assert len(dev) + len(hold) == len(ts)
        if dev and hold:
            assert max(t.entry for t in dev) < min(t.entry for t in hold)
