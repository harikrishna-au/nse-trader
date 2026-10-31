import random
from datetime import date, datetime, timedelta

import pytest

from nse_trader.backtest.study import (EOD_EXIT, Bar, build_bars, clustered_t, forward_returns,
                                       round_trip_cost_frac, run_study)
from nse_trader.config import CostModel
from nse_trader.models import Candle
from nse_trader.strategies.features import FeatureTracker, bar_index

D0 = date(2026, 9, 1)


def at(d, i):  # i-th 5-minute bar of the day
    return datetime(d.year, d.month, d.day, 9, 15) + timedelta(minutes=5 * i)


def cndl(d, i, o, h, l, c, v, sym="AAA"):
    return Candle(sym, at(d, i), o, h, l, c, v)


# --- features ----------------------------------------------------------
def test_bar_index():
    assert bar_index(cndl(D0, 0, 1, 1, 1, 1, 1)) == 0 and bar_index(cndl(D0, 74, 1, 1, 1, 1, 1)) == 74


def test_vwap_is_volume_weighted_and_resets_daily():
    t = FeatureTracker()
    f1 = t.update(cndl(D0, 1, 100, 100, 100, 100, 100))
    f2 = t.update(cndl(D0, 2, 110, 110, 110, 110, 300))
    assert f1.vwap == 100 and f2.vwap == pytest.approx((100 * 100 + 110 * 300) / 400)
    assert f2.dev == pytest.approx((110 - f2.vwap) / f2.vwap)
    d2 = D0 + timedelta(days=1)
    f3 = t.update(cndl(d2, 1, 50, 50, 50, 50, 10))
    assert f3.vwap == 50  # yesterday's volume is gone


def test_vwap_with_zero_volume_falls_back_to_close():
    assert FeatureTracker().update(cndl(D0, 0, 100, 101, 99, 100.5, 0)).vwap == 100.5


def test_rvol_uses_same_bar_of_prior_days():
    t = FeatureTracker(rvol_days=10, rvol_min_days=5)
    days = [D0 + timedelta(days=i) for i in range(7)]
    for d in days[:6]:
        for i in (0, 5, 6):
            f = t.update(cndl(d, i, 100, 100, 100, 100, 1000 if i == 5 else 50))
        assert f is not None
    # day 7: bar 5 has 3x its usual volume; bar 6 is normal
    f5 = t.update(cndl(days[6], 5, 100, 100, 100, 100, 3000))
    f6 = t.update(cndl(days[6], 6, 100, 100, 100, 100, 50))
    assert f5.rvol == pytest.approx(3.0) and f6.rvol == pytest.approx(1.0)
    assert t.update(cndl(days[6], 0, 100, 100, 100, 100, 999)).rvol is None  # bar 0 never gets RVOL


def test_rvol_needs_enough_history():
    t = FeatureTracker(rvol_min_days=5)
    for d in [D0 + timedelta(days=i) for i in range(4)]:
        t.update(cndl(d, 5, 100, 100, 100, 100, 1000))
    assert t.update(cndl(D0 + timedelta(days=4), 5, 100, 100, 100, 100, 5000)).rvol is None


def test_surge_vs_recent_bars():
    t = FeatureTracker(surge_bars=20)
    last = None
    for i in range(1, 21):
        last = t.update(cndl(D0, i, 100, 100, 100, 100, 100))
    assert last.surge is None  # only 19 prior bars at the 20th
    assert t.update(cndl(D0, 21, 100, 100, 100, 100, 250)).surge == pytest.approx(2.5)


# --- cost + forward return math ---------------------------------------
def test_round_trip_cost_fraction():
    zero = CostModel(brokerage_pct=0, brokerage_cap=0, stt_sell_pct=0, exchange_txn_pct=0,
                     sebi_pct=0, stamp_buy_pct=0, gst_pct=0, slippage_pct=0)
    assert round_trip_cost_frac(zero) == 0
    assert round_trip_cost_frac(CostModel(**{**zero.__dict__, "slippage_pct": 0.0005})) == pytest.approx(0.001)
    assert 0.0015 < round_trip_cost_frac(CostModel()) < 0.0030  # ~0.2% all-in with slippage


def mk_bar(d, i, o, c, **kw):
    cn = cndl(d, i, o, max(o, c), min(o, c), c, 1000)
    return Bar(cn, FeatureTracker().update(cn), kw.get("rsi"), kw.get("cross", 0), None, o, 0)


def test_forward_returns_entry_next_open_exit_horizon_and_costs():
    bars = [mk_bar(D0, 0, 100, 100), mk_bar(D0, 1, 101, 102), mk_bar(D0, 2, 102, 103),
            mk_bar(D0, 3, 103, 104), mk_bar(D0, 4, 104, 105)]
    fr = forward_returns(bars, 0, +1, cost=0.001)  # signal bar 0 -> enter bar 1 open = 101
    assert fr[1] == pytest.approx(102 / 101 - 1 - 0.001)  # exit = close of entry bar
    assert fr[2] == pytest.approx(103 / 101 - 1 - 0.001)
    assert fr[4] == pytest.approx(105 / 101 - 1 - 0.001)
    assert 8 not in fr  # not enough bars: omitted, not guessed
    short = forward_returns(bars, 0, -1, cost=0.0)
    assert short[2] == pytest.approx(-(103 / 101 - 1))
    assert forward_returns(bars, 4, +1, 0.0) == {}  # no next bar to enter on


def test_eod_exit_uses_last_bar_at_or_before_1515():
    bars = [mk_bar(D0, i, 100, 100 + i) for i in range(75)]  # 09:15..15:25
    fr = forward_returns(bars, 10, +1, 0.0)
    last = max(i for i, b in enumerate(bars) if b.c.ts.time() <= EOD_EXIT)
    assert fr["EOD"] == pytest.approx(bars[last].c.close / bars[11].c.open - 1)
    assert bars[last].c.ts.strftime("%H:%M") == "15:15"


# --- statistics --------------------------------------------------------
def test_clustered_t_treats_a_day_as_one_observation():
    spread = {D0 + timedelta(days=i): [0.01] * 50 for i in range(5)}  # 250 events, 5 days
    noisy = {D0 + timedelta(days=i): [0.01 + 0.002 * (-1) ** i] * 50 for i in range(5)}
    assert clustered_t(spread) == 0.0  # zero variance across days -> refuses to claim significance
    assert clustered_t({D0: [1.0]}) == 0.0  # < 3 days
    assert clustered_t(noisy) > 0


def planted(drift, n_days=24, noise=0.002, seed=1, fire_at=5, syms=("AAA", "BBB", "CCC")):
    """Bars where every day a signal fires at bar `fire_at`, then price drifts by `drift`."""
    rng = random.Random(seed)
    out = {}
    for s in syms:
        days = []
        for k in range(n_days):
            d = date(2026, 8, 3) + timedelta(days=k * 2)  # spans several months
            px, bars = 100.0, []
            for i in range(30):
                step = (drift / 10 if i > fire_at else 0) + rng.gauss(0, noise)
                o, px = px, px * (1 + step)
                cn = cndl(d, i, o, max(o, px), min(o, px), px, 1000, s)
                bars.append(Bar(cn, FeatureTracker().update(cn), None, 0, None, 100.0, 0))
            days.append(bars)
        out[s] = days
    return out


fire = lambda b: 1 if b.f.bar == 5 else 0
TREAT = [("HX", "planted", fire)]


def test_study_detects_a_planted_edge():
    r = {x.horizon: x for x in run_study(planted(+0.004), cost=0.001, hypotheses=TREAT)}
    assert r[8].net > 0 and r[8].t >= 3 and r[8].passes


def test_study_rejects_noise_and_costs_kill_a_small_edge():
    noise = {x.horizon: x for x in run_study(planted(0.0), cost=0.001, hypotheses=TREAT)}
    assert not noise[8].passes and noise[8].net < 0  # pure noise loses the cost
    small = {x.horizon: x for x in run_study(planted(+0.0004), cost=0.002, hypotheses=TREAT)}
    assert not small[8].passes  # edge smaller than cost


def test_study_requires_every_month_positive():
    # winning drift in every month except September, which loses
    rng = random.Random(2)
    mixed = {}
    for s in ("AAA", "BBB", "CCC"):
        days = []
        for k in range(36):
            d = date(2026, 8, 3) + timedelta(days=k * 2)
            drift = +0.006 if d.month != 9 else -0.006
            px, bars_ = 100.0, []
            for i in range(30):
                step = (drift / 10 if i > 5 else 0) + rng.gauss(0, 0.002)
                o, px = px, px * (1 + step)
                cn = cndl(d, i, o, max(o, px), min(o, px), px, 1000, s)
                bars_.append(Bar(cn, FeatureTracker().update(cn), None, 0, None, 100.0, 0))
            days.append(bars_)
        mixed[s] = days
    r = {x.horizon: x for x in run_study(mixed, cost=0.001, hypotheses=TREAT)}
    assert r[8].net > 0 and not r[8].months_all_positive and not r[8].passes


def test_first_event_per_symbol_day_only():
    always = lambda b: 1
    res = {x.horizon: x for x in run_study(planted(0.0, n_days=4), 0.0, [("HA", "always", always)])}
    assert res[1].n == 3 * 4  # 3 symbols x 4 days, not every qualifying bar
    base = {x.horizon: x for x in run_study(planted(0.0, n_days=4), 0.0, [("H0", "base", always)])}
    assert base[1].n > res[1].n  # the baseline intentionally uses every bar


# --- build_bars --------------------------------------------------------
def test_build_bars_gap_orb_and_cross():
    cs = []
    d1, d2 = D0, D0 + timedelta(days=1)
    for i in range(30):
        cs.append(cndl(d1, i, 100, 100.5, 99.5, 100, 1000))
    px = 100.0
    for i in range(30):  # day 2: gaps up 2%, breaks the opening range upward at bar 3, keeps rising
        o = 102.0 if i == 0 else px
        px = 102.0 + (0 if i < 3 else 0.5 * (i - 2))
        cs.append(cndl(d2, i, o, max(o, px) + 0.1, min(o, px) - 0.1, px, 1000))
    days = build_bars(cs)["AAA"]
    assert len(days) == 2 and days[0][0].gap is None
    assert days[1][0].gap == pytest.approx(0.02)
    orbs = [(b.f.bar, b.orb) for b in days[1] if b.orb]
    assert len(orbs) == 1 and orbs[0][1] == 1  # first breakout only, upward
