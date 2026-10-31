from datetime import datetime, time, timedelta

import pytest

from nse_trader.config import Config, CostModel, RiskConfig
from nse_trader.costs import leg_costs, slipped_price
from nse_trader.engine import Engine
from nse_trader.models import Candle, Instrument, Position, Side, Signal
from nse_trader.brokers.paper import PaperBroker
from nse_trader.risk import RiskManager
from nse_trader.strategies.orb import ORB

NO_SLIP = CostModel(slippage_pct=0.0)
D = datetime(2026, 10, 26)


def at(h, m, day=D):
    return day.replace(hour=h, minute=m)


def candle(h, m, o, hi, lo, c, sym="AAA", day=D):
    return Candle(sym, at(h, m, day), o, hi, lo, c, 1000)


# --- costs -------------------------------------------------------------
def test_buy_vs_sell_costs():
    m = CostModel()
    buy = leg_costs(m, Side.BUY, 100, 1000)  # turnover 1,00,000
    sell = leg_costs(m, Side.SELL, 100, 1000)
    assert sell > buy  # STT on sell side outweighs stamp duty on buy side
    # brokerage = min(20, 30) = 20; sell STT = 25
    assert sell == pytest.approx(20 + 25 + 2.97 + 0.1 + 0.18 * (20 + 2.97 + 0.1))


def test_slippage_is_adverse():
    m = CostModel(slippage_pct=0.001)
    assert slipped_price(m, Side.BUY, 100) == pytest.approx(100.1)
    assert slipped_price(m, Side.SELL, 100) == pytest.approx(99.9)


# --- risk --------------------------------------------------------------
def long_signal(stop=99.0, target=102.0, sym="AAA"):
    return Signal(sym, Side.BUY, stop, target, "t")


def test_sizing_risks_one_percent():
    rm = RiskManager(RiskConfig())
    qty, why = rm.size(long_signal(stop=98.0, target=104.0), 100.0, at(10, 0), {}, 100_000)
    # 1% of 1L = 1000 risk / 2 per share = 500 qty, but 30% notional cap = 300 shares
    assert (qty, why) == (300, "ok")


def test_sizing_uncapped_case():
    rm = RiskManager(RiskConfig())
    qty, _ = rm.size(long_signal(stop=90.0, target=120.0), 100.0, at(10, 0), {}, 100_000)
    assert qty == 100  # 1000 / 10


@pytest.mark.parametrize("sig,price,now,why", [
    (long_signal(stop=99.95, target=102), 100.0, at(10, 0), "stop too tight"),
    (long_signal(), 100.0, at(14, 30), "past entry cutoff"),
    (long_signal(stop=101, target=105), 100.0, at(10, 0), "invalid long levels"),
])
def test_rejections(sig, price, now, why):
    qty, reason = RiskManager(RiskConfig()).size(sig, price, now, {}, 100_000)
    assert qty == 0 and reason == why


def test_max_positions_and_duplicate():
    rm = RiskManager(RiskConfig(max_open_positions=1))
    pos = Position(Instrument("BBB"), Side.BUY, 10, 100, 99, 102, "t", at(9, 30))
    assert rm.size(long_signal(), 100.0, at(10, 0), {"BBB": pos}, 1e5)[1] == "max open positions"
    rm2 = RiskManager(RiskConfig())
    pos_a = Position(Instrument("AAA"), Side.BUY, 10, 100, 99, 102, "t", at(9, 30))
    assert rm2.size(long_signal(), 100.0, at(10, 0), {"AAA": pos_a}, 1e5)[1] == "already in position"


def test_daily_loss_halts():
    rm = RiskManager(RiskConfig())
    assert not rm.check_daily_loss(-2_999)
    assert rm.check_daily_loss(-3_000)
    assert rm.check_daily_loss(0)  # stays halted
    rm.reset_day()
    assert not rm.halted


# --- paper broker ------------------------------------------------------
def broker(slip=False):
    cfg = Config(costs=CostModel() if slip else NO_SLIP)
    return PaperBroker(cfg)


def test_long_target_fill():
    b = broker()
    b.place_entry(Instrument("AAA"), Side.BUY, 10, 98.0, 104.0, "t")
    b.on_candle(candle(9, 20, 100, 105, 99, 104))  # fills at open 100, target hit same bar
    (t,) = b.trades
    assert (t.entry_price, t.exit_price, t.exit_reason) == (100, 104, "target")
    assert t.gross_pnl == 40


def test_both_hit_same_candle_stop_wins():
    b = broker()
    b.place_entry(Instrument("AAA"), Side.BUY, 10, 98.0, 104.0, "t")
    b.on_candle(candle(9, 20, 100, 105, 97, 100))
    assert b.trades[0].exit_reason == "stop"


def test_gap_through_stop_fills_at_open():
    b = broker()
    b.place_entry(Instrument("AAA"), Side.BUY, 10, 98.0, 104.0, "t")
    b.on_candle(candle(9, 20, 100, 100.5, 99.5, 100))  # entered, nothing hit
    b.on_candle(candle(9, 25, 95, 96, 94, 95))  # gaps below stop
    assert b.trades[0].exit_price == 95


def test_short_side_pnl_and_costs():
    b = broker()
    b.place_entry(Instrument("AAA"), Side.SELL, 10, 102.0, 96.0, "t")
    b.on_candle(candle(9, 20, 100, 100.5, 95, 96))
    t = b.trades[0]
    assert t.exit_reason == "target" and t.gross_pnl == 40
    assert t.costs > 0 and t.net_pnl < t.gross_pnl


def test_day_pnl_includes_entry_costs_while_open():
    b = broker()
    b.place_entry(Instrument("AAA"), Side.BUY, 10, 90.0, 120.0, "t")
    b.on_candle(candle(9, 20, 100, 101, 99, 100))
    assert b.day_pnl() < 0  # entry charges paid, no price move yet
    # closing must not double count the entry cost
    cost_open = -b.day_pnl()
    b.close_all()
    b.on_candle(candle(9, 25, 100, 101, 99, 100))
    assert b.trades[0].costs > cost_open
    assert b.day_pnl() == pytest.approx(-b.trades[0].costs)


# --- engine ------------------------------------------------------------
def day_candles(day, closes_after_range):
    """9:15-9:25 opening range 99-101, then supplied (o,h,l,c) bars every 5 min."""
    out = [candle(9, 15 + 5 * i, 100, 101, 99, 100, day=day) for i in range(3)]
    t = at(9, 30, day)
    for o, h, l, c in closes_after_range:
        out.append(Candle("AAA", t, o, h, l, c, 1000))
        t += timedelta(minutes=5)
    return out


def test_engine_orb_long_wins():
    cfg = Config(costs=NO_SLIP)
    eng = Engine(cfg, [ORB()])
    bars = day_candles(D, [
        (100, 102.5, 100, 102),    # close>101 -> signal; stop 99, target 102+2*3=108
        (102, 109, 101.5, 108.5),  # fills at 102 open, target 108 hit
    ])
    trades = eng.run(bars)
    assert len(trades) == 1
    t = trades[0]
    assert t.side is Side.BUY and t.exit_reason == "target"
    assert t.entry_price == 102 and t.exit_price == 108


def test_engine_squares_off_and_no_overnight():
    cfg = Config(costs=NO_SLIP)
    eng = Engine(cfg, [ORB()])
    bars = day_candles(D, [(100, 102.5, 100, 102)])
    t = at(9, 35)
    while t < at(15, 30):  # drift sideways, never hits stop or target
        bars.append(Candle("AAA", t, 102, 102.5, 101.5, 102, 1000))
        t += timedelta(minutes=5)
    # next day candles would trip the overnight assertion if a position leaked
    nxt = D + timedelta(days=1)
    bars += day_candles(nxt, [])
    trades = eng.run(bars)
    assert len(trades) == 1 and trades[0].exit_reason == "square_off"
    assert trades[0].closed_at.time() <= time(15, 20)


def test_engine_one_trade_per_symbol_per_day():
    cfg = Config(costs=NO_SLIP)
    eng = Engine(cfg, [ORB()])
    bars = day_candles(D, [
        (100, 102.5, 100, 102),
        (102, 109, 101.5, 108.5),  # target
        (108, 110, 107, 109),      # still above range: must not re-enter
        (109, 111, 108, 110),
    ])
    assert len(eng.run(bars)) == 1


def test_engine_daily_loss_halt_stops_new_entries():
    cfg = Config(costs=NO_SLIP, risk=RiskConfig(max_daily_loss_pct=0.001))  # Rs 100
    eng = Engine(cfg, [ORB()])
    bars = day_candles(D, [
        (100, 102.5, 100, 102),
        (102, 102.2, 98, 99),  # stop (99) hit -> loss > Rs 100
    ])
    eng.run(bars)
    assert eng.risk.halted
    assert len(eng.broker.trades) == 1


def test_warmup_consumes_stale_signals_without_trading():
    eng = Engine(Config(costs=NO_SLIP), [ORB()])
    eng.warmup(day_candles(D, [(100, 102.5, 100, 102)]))  # breakout happened before we started
    assert not eng.broker.pending and not eng.broker.positions
    # the ORB signal was consumed, so a later candle above the range must not re-fire
    eng.run([Candle("AAA", at(9, 35), 102, 103, 101.5, 102.5, 1000)])
    assert not eng.broker.pending and not eng.broker.trades
