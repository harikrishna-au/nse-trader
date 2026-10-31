import random
from datetime import date, datetime, timedelta

import pytest

from nse_trader.models import Candle
from nse_trader.research.gapfade import (MIN_STOCKS, Quote, build_panel, by_year, entry_timing, judge, pick,
                                         random_control, run_strategy, tstat)


def synth(fade=0.0, n_days=700, n_stocks=30, seed=1, gap_sd=0.01, noise=0.01, start=date(2019, 1, 1)):
    """Panel where intraday = fade * gap + noise. fade<0: gaps reverse; fade>0: gaps continue."""
    rng = random.Random(seed)
    panel, d = {}, start
    for _ in range(n_days):
        while d.weekday() >= 5:
            d += timedelta(days=1)
        day = {}
        for k in range(n_stocks):
            gap = rng.gauss(0, gap_sd)
            intra = fade * gap + rng.gauss(0, noise)
            day[f"S{k:02d}"] = Quote(100.0, 100.0 * (1 + gap), 100.0 * (1 + gap) * (1 + intra))
        panel[d] = day
        d += timedelta(days=1)
    return panel


COST = 0.002


# --- panel and selection ------------------------------------------------------
def bars(sym, closes_opens):
    return [Candle(sym, datetime(2026, 10, 1 + i), o, max(o, c), min(o, c), c, 1) for i, (o, c) in enumerate(closes_opens)]


def test_build_panel_uses_each_symbols_own_previous_close():
    p = build_panel({"A": bars("A", [(100, 100), (103, 101), (101, 105)])})
    d1, d2 = date(2026, 10, 2), date(2026, 10, 3)
    assert p[d1]["A"] == Quote(100, 103, 101) and p[d2]["A"] == Quote(101, 101, 105)
    assert p[d1]["A"].gap == pytest.approx(0.03) and p[d1]["A"].intraday == pytest.approx(101 / 103 - 1)


def test_build_panel_skips_a_gap_in_the_data_instead_of_trusting_it():
    cs = bars("A", [(100, 100), (100, 100)])
    cs.append(Candle("A", datetime(2026, 10, 20), 150, 150, 150, 150, 1))  # 18 days later: a hole
    p = build_panel({"A": cs})
    assert date(2026, 10, 20) not in p  # a "gap" of 50% that is really missing data would poison the study


def test_pick_largest_gap_ups_and_downs_and_threshold():
    day = {"A": Quote(100, 103, 100), "B": Quote(100, 105, 100), "C": Quote(100, 99, 100),
           "D": Quote(100, 94, 100), "E": Quote(100, 100, 100)}
    assert pick(day, 2, "up") == ["B", "A"] and pick(day, 2, "down") == ["D", "C"]
    assert pick(day, 5, "up") == ["B", "A"]  # only positive gaps qualify, never zero or negative ones
    assert pick(day, 5, "up", min_gap=0.04) == ["B"] and pick({}, 3, "up") == []


# --- strategy maths ---------------------------------------------------------------
def test_short_profit_is_the_negative_of_the_stocks_move_minus_costs():
    day = {f"S{i:02d}": Quote(100, 100, 100) for i in range(MIN_STOCKS)}
    day["S00"] = Quote(100, 105, 100)  # gaps up 5%, then falls back to 100: -4.76% intraday
    st = run_strategy({date(2026, 1, 5): day}, 1, "up", COST)
    (r,) = st.days
    assert r.gross == pytest.approx(-(100 / 105 - 1)) and r.net == pytest.approx(r.gross - COST)
    assert r.n == 1 and r.market == pytest.approx(-(1 - 100 / 105) / MIN_STOCKS)


def test_buying_gap_downs_profits_when_they_bounce():
    day = {f"S{i:02d}": Quote(100, 100, 100) for i in range(MIN_STOCKS)}
    day["S00"] = Quote(100, 95, 100)
    (r,) = run_strategy({date(2026, 1, 5): day}, 1, "down", COST).days
    assert r.gross == pytest.approx(100 / 95 - 1)


def test_days_with_too_few_stocks_are_skipped():
    day = {f"S{i}": Quote(100, 102, 100) for i in range(MIN_STOCKS - 1)}
    assert run_strategy({date(2026, 1, 5): day}, 5, "up", COST).days == []


def test_tstat_and_by_year():
    assert tstat([1, 1, 1]) == 0.0 and tstat([1]) == 0.0  # no spread: refuses to claim significance
    assert tstat([1, 2, 3, 2, 3, 2]) > 3
    st = run_strategy(synth(n_days=520, seed=3), 5, "up", COST)
    ys = by_year(st)
    assert set(ys) == {2019, 2020} and sum(n for n, _ in ys.values()) == len(st.days)


# --- does the judge find real effects and ignore noise? -----------------------------
def verdict(panel, k=5, direction="up"):
    st = run_strategy(panel, k, direction, COST)
    return judge(st, panel, k, direction, COST, draws=60)


def test_a_real_gap_fade_is_detected_and_passes():
    v = verdict(synth(fade=-0.6, seed=2))
    assert v.net > 0 and v.t > 10 and v.year_share == 1.0 and v.passes
    assert v.ctrl_pctile > 0.95 and v.excess_vs_market > 0.003  # beats random AND the average stock


def test_pure_noise_does_not_pass_and_loses_the_cost():
    for seed in (1, 2, 3, 4):
        v = verdict(synth(fade=0.0, seed=seed))
        assert not v.passes and v.net < 0  # no edge: you simply pay the round trip


def test_continuation_makes_the_fade_trade_lose():
    v = verdict(synth(fade=+0.6, seed=2))
    assert v.net < 0 and not v.passes
    down = verdict(synth(fade=+0.6, seed=2), direction="down")  # ...but BUYING those losers would be wrong too
    assert not down.passes  # continuation means gap-downs keep falling


def test_an_effect_present_in_only_a_few_years_fails_the_consistency_rule():
    good = synth(fade=-0.8, n_days=260, seed=5, start=date(2018, 1, 1))
    bad = {}
    for yr in range(2019, 2024):  # five more years of pure noise
        bad.update(synth(fade=0.0, n_days=260, seed=yr, start=date(yr, 1, 1)))
    panel = {**good, **bad}
    st = run_strategy(panel, 5, "up", 0.0)  # even with zero costs, the rule must notice
    v = judge(st, panel, 5, "up", 0.0, draws=40)
    assert v.year_share < 0.7 and not v.passes


def test_random_control_is_centred_on_minus_cost_when_there_is_no_edge():
    c = random_control(synth(fade=0.0, n_days=400, seed=7), 5, "up", COST, draws=80)
    assert len(c) == 80 and abs(sum(c) / 80 + COST) < 0.0006  # unselected shorts just pay costs


# --- entry timing --------------------------------------------------------------------
def test_entry_timing_shows_how_much_of_the_fade_is_lost_by_entering_late():
    def day_bars(sym, d, opens, last_close):
        out = []
        for i, o in enumerate(opens):
            c = opens[i + 1] if i + 1 < len(opens) else last_close
            out.append(Candle(sym, datetime(d.year, d.month, d.day, 9, 15) + timedelta(minutes=5 * i), o, max(o, c), min(o, c), c, 1))
        return out

    d0, d1 = date(2026, 10, 1), date(2026, 10, 2)
    data = {}
    for i in range(MIN_STOCKS):  # quiet stocks, prev close 100
        data[f"Q{i:02d}"] = day_bars(f"Q{i:02d}", d0, [100] * 8, 100) + day_bars(f"Q{i:02d}", d1, [100] * 8, 100)
    # the gapper: opens 105 on day 2 and fades 105 -> 104 -> 103 -> ... -> 100 by the close
    data["G"] = day_bars("G", d0, [100] * 8, 100) + day_bars("G", d1, [105, 104, 103, 102.5, 102, 101, 100.5, 100], 100)
    res = entry_timing(data, 1, "up", 0.002, delays=(0, 1, 2))
    n0, g0, net0 = res[0]
    assert n0 == 1 and g0 == pytest.approx(-(100 / 105 - 1))  # entering at the open captures the whole fade
    assert res[1][1] == pytest.approx(-(100 / 104 - 1)) and res[2][1] == pytest.approx(-(100 / 103 - 1))
    assert res[0][1] > res[1][1] > res[2][1]  # every bar of delay gives away part of the move
    assert net0 == pytest.approx(g0 - 0.002)


# --- robustness helpers ------------------------------------------------------------------
from nse_trader.research.gapfade import (Study, DayResult, autocorr1, month_block_bootstrap, slice_study,
                                         suspicious_gaps, trimmed_mean)


def study_of(values, start=date(2020, 1, 1)):
    days, d = [], start
    for v in values:
        while d.weekday() >= 5:
            d += timedelta(days=1)
        days.append(DayResult(d, 5, v + 0.002, v, 0.0))
        d += timedelta(days=1)
    return Study("t", days)


def test_trimmed_mean_removes_both_tails():
    xs = [0.0] * 98 + [100.0, -100.0]
    assert trimmed_mean(xs, 0.01) == 0.0
    assert trimmed_mean([1, 2, 3], 0.0) == 2.0 and trimmed_mean([], 0.01) == 0.0


def test_autocorrelation_signs():
    assert autocorr1([1, -1] * 20) < -0.9 and autocorr1(list(range(40))) > 0.9 and autocorr1([1, 2]) == 0.0


def test_bootstrap_interval_brackets_the_mean_and_is_tight_for_a_consistent_edge():
    rng = random.Random(3)
    good = study_of([0.001 + rng.gauss(0, 0.001) for _ in range(900)])
    lo, hi = month_block_bootstrap(good)
    assert 0 < lo < 0.001 < hi
    noise = study_of([rng.gauss(0, 0.01) for _ in range(900)])
    lo2, hi2 = month_block_bootstrap(noise)
    assert lo2 < 0 < hi2  # pure noise: the interval spans zero
    assert month_block_bootstrap(study_of([0.01] * 20)) == (0.0, 0.0)  # too few months to say anything


def test_slice_study_and_suspicious_gap_detection():
    st = study_of([0.001] * 100)
    first = st.days[0].day
    assert len(slice_study(st, first, first + timedelta(days=6)).days) == 5
    panel = {date(2026, 1, 5): {"A": Quote(100, 140, 140), "B": Quote(100, 101, 101), "C": Quote(100, 60, 60)}}
    assert [(s, round(g, 2)) for _, s, g in suspicious_gaps(panel)] == [("C", -0.4), ("A", 0.4)]


# --- intraday (5-minute) study ----------------------------------------------------------------------
from nse_trader.research.gapfade import fade_profile, intraday_study


def make_days(n_days=130, n_stocks=24, front_fade=0.0, drift=0.0, seed=1, gap_sd=0.01, noise=0.0015,
              bars=72, start=date(2025, 1, 1)):
    """5-minute bars. A stock's day: gaps by `gap`, then reverses by `front_fade * gap` mostly within the
    first 6 bars (front-loaded), plus a gentle `drift` and noise. Last bar is 15:10, like Kite."""
    rng = random.Random(seed)
    out = {f"S{k:02d}": [] for k in range(n_stocks)}
    prev = {s: 100.0 for s in out}
    d = start
    for _ in range(n_days):
        while d.weekday() >= 5:
            d += timedelta(days=1)
        for s in out:
            gap = rng.gauss(0, gap_sd)
            px = prev[s] * (1 + gap)
            for i in range(bars):
                o = px
                move = noise * rng.gauss(0, 1) + drift / bars
                if i < 6:
                    move += front_fade * gap / 6
                px = o * (1 + move)
                t = datetime(d.year, d.month, d.day, 9, 15) + timedelta(minutes=5 * i)
                out[s].append(Candle(s, t, o, max(o, px), min(o, px), px, 1000))
            prev[s] = px
        d += timedelta(days=1)
    return out


def cell_stats(data, entry=0, exit_="15:05", direction="up", cost=0.002):
    return intraday_study(data, 5, direction, entries=(entry,), exits=(exit_,))[(entry, exit_)].stats(cost)


def test_a_front_loaded_fade_is_found_and_passes_the_primary_cell():
    s = cell_stats(make_days(front_fade=-0.9, seed=2))
    assert s["gross"] > 0.004 and s["net"] > 0 and s["t"] > 5 and s["q_share"] == 1.0
    assert s["vs_market"] > 0.003  # it is the selection, not just market drift


def test_noise_shows_no_edge_and_pays_the_cost():
    for seed in (1, 2, 3):
        s = cell_stats(make_days(front_fade=0.0, seed=seed))
        assert s["net"] < 0 and not (s["t"] >= 2.24)


def test_entering_later_forfeits_the_part_of_the_fade_that_already_happened():
    data = make_days(front_fade=-0.9, seed=4)
    cells = intraday_study(data, 5, "up", entries=(0, 1, 6), exits=("15:05",))
    g = {e: c.stats(0.002)["gross"] for (e, _), c in cells.items()}
    assert g[0] > g[1] > g[6] and g[6] < g[0] * 0.3  # by 09:45 the front-loaded move is mostly gone
    assert all(c.stats(0.002)["n"] > 100 for c in cells.values())


def test_gap_is_measured_against_the_previous_days_last_close_and_exits_use_the_labelled_bar():
    def day_of(sym, d, opens_closes):
        out = []
        for i, (o, c) in enumerate(opens_closes):
            t = datetime(d.year, d.month, d.day, 9, 15) + timedelta(minutes=5 * i)
            out.append(Candle(sym, t, o, max(o, c), min(o, c), c, 1))
        return out

    d1, d2 = date(2026, 3, 2), date(2026, 3, 3)
    flat = [(100.0, 100.0)] * 72
    data = {f"Q{i:02d}": day_of(f"Q{i:02d}", d1, flat) + day_of(f"Q{i:02d}", d2, flat) for i in range(24)}
    # G: day 1 rallies to a last close of 110 (first bar opens at 100!), then on day 2 opens at 115
    day1 = [(100.0, 100.0)] * 71 + [(100.0, 110.0)]
    path2 = [(115.0, 114.0)] + [(114.0, 113.0)] * 70 + [(113.0, 101.0)]  # ..., bar 70 (15:05)... bar 71 (15:10)
    data["G"] = day_of("G", d1, day1) + day_of("G", d2, path2)
    cells = intraday_study(data, 1, "up", entries=(0,), exits=("15:05", "15:10"))
    (day, gross_1505, _) = cells[(0, "15:05")].days[0]
    # gap = 115/110 - 1 (vs LAST close of day 1, not 100): the only stock gapping up, so it is picked
    assert day == d2 and gross_1505 == pytest.approx(-(113.0 / 115.0 - 1))  # 15:05 bar closes at 113
    assert cells[(0, "15:10")].days[0][1] == pytest.approx(-(101.0 / 115.0 - 1))


def test_days_and_stocks_with_missing_bars_are_skipped_not_fatal():
    data = make_days(n_days=40, seed=5)
    broken = next(iter(data))
    data[broken] = data[broken][:30]  # a stock whose data stops early: fewer than 60 bars on every day it appears
    cells = intraday_study(data, 5, "up", entries=(0,), exits=("15:05",))
    assert cells[(0, "15:05")].stats(0.002)["n"] > 20


def test_quarters_share_counts_calendar_quarters_with_positive_net():
    from nse_trader.research.gapfade import IntradayCell
    c = IntradayCell(0, "15:05")
    c.days = [(date(2025, 1, 10), 0.01, 0.0), (date(2025, 1, 11), 0.01, 0.0),  # Q1 net +0.8%
              (date(2025, 4, 10), 0.0, 0.0), (date(2025, 4, 11), 0.0, 0.0),  # Q2 net -0.2%
              (date(2025, 7, 10), 0.004, 0.0), (date(2025, 7, 11), 0.004, 0.0)]  # Q3 net +0.2%
    assert c.stats(0.002)["q_share"] == pytest.approx(2 / 3)


def test_fade_profile_traces_the_cumulative_move_through_the_day():
    prof = fade_profile(make_days(front_fade=-1.0, seed=6), 5, "up", labels=("09:20", "09:45", "15:05"))
    n20, g20 = prof["09:20"]
    n45, g45 = prof["09:45"]
    assert n20 > 100 and g45 > g20 > 0  # the planted move builds over the first six bars...
    assert abs(prof["15:05"][1] - g45) < 0.004  # ...and then stays put for the rest of the day
