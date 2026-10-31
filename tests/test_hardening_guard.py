from datetime import date, datetime, timedelta

import pytest

from nse_trader.config import RiskConfig
from nse_trader.guard import evaluate
from nse_trader.journal import record_day
from nse_trader.models import Side, Trade
from nse_trader.rules import RulesError, parse_rules, load_rules
from test_rules import edited  # shared helper: shipped rules with dotted-path overrides

RISK = RiskConfig(starting_capital=100_000.0)  # drawdown 10% = 10k, 5-day 5% = 5k, streak 5


def day(runs, i, net, mode="paper"):
    d = date(2026, 1, 5) + timedelta(days=i)
    t = datetime(d.year, d.month, d.day, 10, 0)
    tr = Trade("AAA", Side.BUY, 1, 100, 100 + net, t, t + timedelta(minutes=5), net, 0.0, "x", "s")
    record_day(runs, d, mode=mode, symbols=["AAA"], trades=[tr], rules_text="r", persona_text=None, events=[])


def run(tmp, nets, mode="paper", risk=RISK):
    for i, n in enumerate(nets):
        day(tmp, i, n, mode)
    return evaluate(str(tmp), mode, risk)


def test_no_history_means_no_block(tmp_path):
    assert evaluate(str(tmp_path), "paper", RISK).ok


def test_healthy_record_passes(tmp_path):
    r = run(tmp_path, [300, -100, 200, 150, -50, 400])
    assert r.ok and r.stats["days"] == 6 and r.stats["streak"] == 0


def test_drawdown_from_the_peak_trips_it(tmp_path):
    r = run(tmp_path, [5000, 3000] + [-2500] * 5 + [100] * 3, risk=RISK)
    # peak 8000; then -12500 -> dd 12000+ minus the small recovery: > 10k
    assert not r.ok and any("drawdown" in x for x in r.reasons)


def test_drawdown_is_measured_from_the_peak_not_from_zero(tmp_path):
    slow_fall = [-1500, 200] * 6  # alternating, so neither the 5-day nor the streak rule can fire
    r = run(tmp_path, [30000] + slow_fall)  # equity stays far above zero; fell 7,800 from the peak: under 10k
    assert r.ok and r.stats["drawdown"] == pytest.approx(7800) and r.stats["equity"] > 20_000
    r2 = run(tmp_path / "b", [30000] + [-1500, 200] * 8)  # fell 10,400 from the peak while still +19,600 overall
    assert not r2.ok and [x for x in r2.reasons if "drawdown" in x] and len(r2.reasons) == 1


def test_five_day_loss_trips_even_when_overall_equity_is_fine(tmp_path):
    r = run(tmp_path, [20000, 500, -1500, -1400, -1300, -900, -1200])  # last 5 = -6300 < -5000
    assert not r.ok and any("last 5 days" in x for x in r.reasons) and r.stats["equity"] > 10_000


def test_five_day_rule_needs_five_days_of_history(tmp_path):
    assert run(tmp_path, [-3000, -3000]).ok  # two bad days: the daily limit's job, not this guard's


def test_losing_streak_trips(tmp_path):
    r = run(tmp_path, [500, -10, -20, -5, -30, -15])
    assert not r.ok and any("5 losing days" in x for x in r.reasons) and r.stats["streak"] == 5
    r2 = run(tmp_path / "b", [500, -10, -20, -5, -30, 10])  # a winning day breaks the streak
    assert r2.ok


def test_modes_are_judged_separately(tmp_path):
    for i in range(6):
        day(tmp_path, i, -3000, "paper")  # paper is a disaster...
    day(tmp_path, 6, 100, "live")  # ...but live has one good day
    assert not evaluate(str(tmp_path), "paper", RISK).ok
    assert evaluate(str(tmp_path), "live", RISK).ok


def test_a_tampered_ledger_blocks_trading(tmp_path):
    run(tmp_path, [100, 100, 100])
    f = tmp_path / "2026-01-06" / "summary.json"
    f.write_text(f.read_text().replace('"net": 100.0', '"net": 99999.0'))
    r = evaluate(str(tmp_path), "paper", RISK)
    assert not r.ok and "integrity" in r.reasons[0]


def test_it_stays_tripped_because_nothing_new_is_recorded_while_blocked(tmp_path):
    first = run(tmp_path, [-1500] * 6)
    assert not first.ok
    assert evaluate(str(tmp_path), "paper", RISK).reasons == first.reasons  # re-checking changes nothing


# --- the thresholds live in rules.yaml, validated -----------------------------------
def test_shipped_rules_carry_the_guard_limits_matching_the_code_defaults():
    r = load_rules().config.risk
    assert (r.max_drawdown_pct, r.max_5day_loss_pct, r.max_losing_streak_days) == (0.10, 0.05, 5)
    assert r == RiskConfig()


@pytest.mark.parametrize("overrides,fragment", [
    ({"risk.max_drawdown_pct": 0.9}, "outside allowed range"),
    ({"risk.max_5day_loss_pct": 0.0}, "outside allowed range"),
    ({"risk.max_losing_streak_days": 1}, "outside allowed range"),
    ({"risk.max_losing_streak_days": 3.5}, "integer"),
    ({"risk.max_5day_loss_pct": 0.02}, "at least max_daily_loss_pct"),
    ({"risk.max_drawdown_pct": 0.04}, "at least max_5day_loss_pct"),
    ({"risk.max_drawdown_pct": KeyError}, "missing key"),
])
def test_guard_limits_are_validated(overrides, fragment):
    with pytest.raises(RulesError, match=fragment):
        parse_rules(edited(**overrides))
