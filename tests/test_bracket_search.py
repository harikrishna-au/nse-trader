import random
from datetime import date, datetime, timedelta

import pytest

from nse_trader.backtest.study import Bar, build_bars
from nse_trader.models import Candle
from nse_trader.research.bracket_search import (Cell, EXIT_TIME, GEOMETRIES, N_TESTS, T_BAR, Trade, events,
                                                random_events, run_grid, simulate)
from nse_trader.strategies.features import FeatureTracker

D = datetime(2026, 3, 2)


def mkbars(spec, start_h=9, start_m=15):
    """spec: list of (open, high, low, close) five-minute bars."""
    out, tr = [], FeatureTracker()
    for i, (o, h, l, c) in enumerate(spec):
        t = D.replace(hour=start_h, minute=start_m) + timedelta(minutes=5 * i)
        cn = Candle("AAA", t, o, h, l, c, 1000)
        out.append(Bar(cn, tr.update(cn), None, 0, None, o, 0))
    return out


FLAT = (100, 100.1, 99.9, 100)


# --- simulator --------------------------------------------------------------
def test_long_hits_target_at_the_target_price():
    bars = mkbars([FLAT, FLAT, (100, 100.7, 99.9, 100.6), FLAT])
    t = simulate(bars, 0, +1, 0.005, 0.01)  # signal on bar 0 -> enter at bar 1's open (100)
    assert t.reason == "target" and t.exit == pytest.approx(100.5) and t.gross() == pytest.approx(0.005)


def test_long_stop_and_short_mirror():
    t = simulate(mkbars([FLAT, FLAT, (100, 100.1, 98.9, 99.0)]), 0, +1, 0.005, 0.01)
    assert t.reason == "stop" and t.exit == pytest.approx(99.0) and t.gross() == pytest.approx(-0.01)
    s = simulate(mkbars([FLAT, FLAT, (100, 100.1, 99.3, 99.4)]), 0, -1, 0.005, 0.01)
    assert s.reason == "target" and s.exit == pytest.approx(99.5) and s.gross() == pytest.approx(0.005)
    s2 = simulate(mkbars([FLAT, FLAT, (100, 101.2, 99.9, 101.0)]), 0, -1, 0.005, 0.01)
    assert s2.reason == "stop" and s2.exit == pytest.approx(101.0)


def test_a_bar_touching_both_levels_counts_as_a_stop():
    both = (100, 101.5, 98.0, 100)  # tags the target AND the stop inside one bar
    t = simulate(mkbars([FLAT, FLAT, both]), 0, +1, 0.005, 0.01)
    assert t.reason == "stop"  # we cannot know the order, so assume the worse one


def test_a_gap_through_the_stop_fills_at_the_worse_open_price():
    t = simulate(mkbars([FLAT, FLAT, (97.0, 97.5, 96.5, 97.0)]), 0, +1, 0.005, 0.01)
    assert t.reason == "stop" and t.exit == pytest.approx(97.0) and t.gross() == pytest.approx(-0.03)
    g = simulate(mkbars([FLAT, FLAT, (103.0, 103.5, 102.5, 103.0)]), 0, +1, 0.005, 0.01)
    assert g.reason == "target" and g.exit == pytest.approx(103.0)  # gaps the other way: you get the better price


def test_time_exit_at_the_1505_close_and_nothing_later():
    spec = [FLAT] * 72  # 09:15 .. 15:10
    bars = mkbars(spec)
    t = simulate(bars, 5, +1, 0.01, 0.01)
    assert t.reason == "time" and t.exit == 100 and t.gross() == 0
    # a move after 15:05 must not be used
    late = [FLAT] * 71 + [(100, 105, 100, 105)]  # only the 15:10 bar moves; the 15:05 bar is still inside
    t2 = simulate(mkbars(late), 5, +1, 0.01, 0.01)
    assert t2.reason == "time"
    assert bars[-1].c.ts.time() > EXIT_TIME


def test_no_next_bar_means_no_trade():
    assert simulate(mkbars([FLAT]), 0, +1, 0.005, 0.01) is None


# --- events ---------------------------------------------------------------------
def test_events_take_the_first_firing_per_symbol_day_inside_the_entry_window():
    bars = {"AAA": [mkbars([FLAT] * 40)]}
    fn = lambda b: 1 if b.c.ts.time() >= datetime(2000, 1, 1, 9, 45).time() else 0
    (day_bars, i, side), = events(bars, fn)
    assert day_bars[i].c.ts.strftime("%H:%M") == "09:45" and side == 1  # first firing only
    assert events(bars, lambda b: 1 if b.c.ts.strftime("%H:%M") == "09:20" else 0) == []  # before the window


def test_random_events_are_reproducible_and_one_per_symbol_day():
    bars = {"AAA": [mkbars([FLAT] * 70)], "BBB": [mkbars([FLAT] * 70)]}
    a, b = random_events(bars, 3), random_events(bars, 3)
    assert [(i, s) for _, i, s in a] == [(i, s) for _, i, s in b] and len(a) == 2


# --- THE TRAP: a high win rate is manufactured by geometry, not skill ---------------
def random_walk_days(n_days=160, seed=1, sd=0.0015):
    rng = random.Random(seed)
    days, d = [], date(2025, 1, 1)
    for _ in range(n_days):
        while d.weekday() >= 5:
            d += timedelta(days=1)
        px, spec = 100.0, []
        for _ in range(72):
            o = px
            px = o * (1 + rng.gauss(0, sd))
            spec.append((o, max(o, px) * 1.0003, min(o, px) * 0.9997, px))
        bars = []
        tr = FeatureTracker()
        for i, (o, h, l, c) in enumerate(spec):
            t = datetime(d.year, d.month, d.day, 9, 15) + timedelta(minutes=5 * i)
            cn = Candle("AAA", t, o, h, l, c, 1000)
            bars.append(Bar(cn, tr.update(cn), None, 0, None, o, 0))
        days.append(bars)
        d += timedelta(days=1)
    return {"AAA": days}


def test_a_tiny_target_with_a_wide_stop_wins_most_trades_yet_loses_money_on_a_random_market():
    cells = run_grid(random_events(random_walk_days(), seed=4), "RANDOM")
    trap = cells[(0.003, 0.015)].stats(0.002)  # +0.3% target, -1.5% stop
    assert trap["win"] > 0.55 and trap["net"] < 0  # looks great on win rate, loses after costs
    reverse = cells[(0.008, 0.005)].stats(0.002)  # big target, tight stop: low win rate
    assert reverse["win"] < trap["win"]
    # and no geometry makes a random market profitable
    assert all(c.stats(0.002)["net"] < 0.0005 for c in cells.values())


def test_a_high_win_rate_alone_never_qualifies():
    c = Cell("X", 0.003, 0.015)
    c.trades = [Trade(date(2026, 1, 1) + timedelta(days=i % 250), 1, 100, 100.3, "target") for i in range(400)]
    st = c.stats(0.0035)  # every trade hits the target, but costs exceed the target
    assert st["win"] == 0.0 and not c.qualifies(st)
    c2 = Cell("X", 0.003, 0.015)
    c2.trades = ([Trade(date(2026, 1, 1) + timedelta(days=i % 250), 1, 100, 100.3, "target") for i in range(380)]
                 + [Trade(date(2026, 1, 1) + timedelta(days=i % 250), 1, 100, 98.5, "stop") for i in range(20)])
    st2 = c2.stats(0.0025)  # gross per trade is +0.21%: the 95% wins are paid for by the 5% big losers
    assert st2["win"] > 0.9 and st2["net"] < 0 and not c2.qualifies(st2)  # 95% wins, still a losing strategy


def test_qualification_needs_win_rate_profit_significance_and_enough_trades():
    rng = random.Random(7)
    c = Cell("X", 0.005, 0.005)
    c.trades = [Trade(date(2025, 1, 1) + timedelta(days=i // 2), 1, 100, 100.5 if rng.random() < 0.8 else 99.5,
                      "x") for i in range(1200)]
    st = c.stats(0.001)
    assert st["win"] > 0.7 and st["net"] > 0 and st["t"] > T_BAR and c.qualifies(st)
    assert not Cell("X", 0.005, 0.005).qualifies({**st, "n": 50})  # too few trades
    assert not c.qualifies({**st, "t": 2.0}) and not c.qualifies({**st, "win": 0.6})


def test_multiplicity_bar_matches_the_number_of_tests():
    assert N_TESTS == 63 and len(GEOMETRIES) == 9 and 3.0 < T_BAR < 3.3
