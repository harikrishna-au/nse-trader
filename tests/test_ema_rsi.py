import random
from datetime import date, datetime, time, timedelta

import pandas as pd
import pytest

from nse_trader.backtest.runner import AtrGapSelector, daily_bars, run_backtest
from nse_trader.config import Config, CostModel
from nse_trader.engine import Engine
from nse_trader.models import Candle, Side, Signal
from nse_trader.premarket.ranker import Weights
from nse_trader.strategies.base import Strategy
from nse_trader.strategies.controls import RandomEntry
from nse_trader.strategies.ema_rsi import EmaRsi
from nse_trader.strategies.indicators import ATR, EMA, RSI

FREE = Config(costs=CostModel(slippage_pct=0.0, brokerage_pct=0, brokerage_cap=0, stt_sell_pct=0,
                              exchange_txn_pct=0, sebi_pct=0, stamp_buy_pct=0, gst_pct=0))
D0 = datetime(2026, 9, 1, 9, 15)


def candles(closes, sym="AAA", start=D0, spread=0.3):
    out, prev = [], closes[0]
    for i, c in enumerate(closes):
        out.append(Candle(sym, start + timedelta(minutes=5 * i), prev, max(prev, c) + spread,
                          min(prev, c) - spread, c, 1000))
        prev = c
    return out


def walk(n=250, seed=3):
    rng = random.Random(seed)
    px, out = 100.0, []
    for _ in range(n):
        px *= 1 + rng.gauss(0, 0.004)
        out.append(px)
    return out


# --- indicators vs an independent implementation ----------------------
def test_ema_matches_pandas():
    closes = walk()
    e = EMA(9)
    ours = [e.update(c) for c in closes]
    ref = pd.Series(closes).ewm(span=9, adjust=False).mean()
    assert ours[:8] == [None] * 8 and ours[8] is not None
    assert ours[-1] == pytest.approx(ref.iloc[-1], rel=1e-9)  # seed difference has decayed away


def test_ema_seed_is_sma_and_constant_series_is_constant():
    e = EMA(4)
    for x in (1, 2, 3):
        assert e.update(x) is None
    assert e.update(4) == 2.5
    c = EMA(5)
    for _ in range(20):
        c.update(7.0)
    assert c.value == pytest.approx(7.0)


def test_rsi_matches_wilder_reference():
    closes = walk()
    r = RSI(14)
    last = None
    for c in closes:
        last = r.update(c)
    s = pd.Series(closes).diff()
    up = s.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-s.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    ref = 100 - 100 / (1 + up / dn)
    assert last == pytest.approx(ref.iloc[-1], abs=1e-3)


def test_rsi_extremes_and_readiness():
    up, dn, flat = RSI(5), RSI(5), RSI(5)
    for i in range(30):
        up.update(100 + i)
        dn.update(100 - i)
        flat.update(100.0)
    assert up.value == 100.0 and dn.value == 0.0 and flat.value == 50.0
    r = RSI(5)
    vals = [r.update(100 + i) for i in range(6)]
    assert vals[:5] == [None] * 5 and vals[5] is not None  # needs period+1 closes


def test_atr_matches_wilder_reference_and_constant_range():
    cs = candles(walk(), spread=0.4)
    a = ATR(14)
    for c in cs:
        last = a.update(c)
    highs, lows, closes = (pd.Series([getattr(c, k) for c in cs]) for k in ("high", "low", "close"))
    tr = pd.concat([highs - lows, (highs - closes.shift()).abs(), (lows - closes.shift()).abs()],
                   axis=1).max(axis=1)
    tr.iloc[0] = highs.iloc[0] - lows.iloc[0]
    ref = tr.ewm(alpha=1 / 14, adjust=False).mean()
    assert last == pytest.approx(ref.iloc[-1], rel=1e-3)
    flat = ATR(5)
    for c in [Candle("X", D0 + timedelta(minutes=5 * i), 10, 11, 9, 10, 1) for i in range(20)]:
        flat.update(c)
    assert flat.value == pytest.approx(2.0)


# --- strategy logic ----------------------------------------------------
WIDE = dict(rsi_long=(0, 100), rsi_short=(0, 100), fast=3, slow=8, atr_period=5, atr_mult=2.0, rr=2.0)


def v_shape(down=20, up=40):
    return [110 - 0.5 * i for i in range(down)] + [110 - 0.5 * down + 0.6 * i for i in range(1, up + 1)]


def signals(strategy, cs):
    out = []
    for i, c in enumerate(cs):
        s = strategy.on_candle(c, cs[: i + 1])
        if s:
            out.append((c, s))
    return out


def test_long_signal_on_bullish_cross_with_atr_geometry():
    st = EmaRsi(**WIDE, max_trades=5)
    sigs = signals(st, candles(v_shape()))
    assert sigs and all(s.side is Side.BUY for _, s in sigs)
    c, s = sigs[0]
    atr = st._st["AAA"].atr.value
    dist = s.target - c.close
    assert c.close - s.stop == pytest.approx(2.0 * atr, rel=0.5)  # ATR drifts by one bar
    assert dist == pytest.approx(2.0 * (c.close - s.stop))  # rr = 2


def test_short_signal_on_bearish_cross():
    mirror = [220 - x for x in v_shape()]  # up then down
    sigs = signals(EmaRsi(**WIDE, max_trades=5), candles(mirror))
    assert sigs and all(s.side is Side.SELL for _, s in sigs)
    c, s = sigs[0]
    assert s.stop > c.close > s.target


def test_rsi_band_blocks_entry():
    st = EmaRsi(**{**WIDE, "rsi_long": (99.5, 100.0), "rsi_short": (99.5, 100.0)}, max_trades=5)
    assert signals(st, candles(v_shape())) == []


def test_signals_fire_on_the_right_side_of_the_slow_ema():
    """Checked at the moment each signal fires, not against the end-of-series EMA."""
    for series, side in ((v_shape(), Side.BUY), ([220 - x for x in v_shape()], Side.SELL)):
        st, cs = EmaRsi(**WIDE, max_trades=5), candles(series)
        fired = 0
        for i, c in enumerate(cs):
            sig = st.on_candle(c, cs[: i + 1])
            if sig:
                fired += 1
                slow = st._st["AAA"].slow.value  # state as of THIS candle
                assert sig.side is side
                assert (c.close > slow) if side is Side.BUY else (c.close < slow)
        assert fired


def test_max_trades_and_reset_day_keeps_indicators():
    cs = candles(v_shape(10, 10) + v_shape(10, 10)[::-1] + v_shape(10, 10))
    one = signals(EmaRsi(**WIDE, max_trades=1), cs)
    assert len(one) <= 1
    st = EmaRsi(**WIDE, max_trades=1)
    signals(st, cs[:30])
    ema_before = st._st["AAA"].slow.value
    st.reset_day()
    assert st._count == {} and st._st["AAA"].slow.value == ema_before


def test_entry_window_respected():
    late = candles(v_shape(), start=datetime(2026, 9, 1, 14, 0))  # crosses happen after 13:30
    assert signals(EmaRsi(**WIDE, max_trades=5), late) == []
    early = candles(v_shape(), start=datetime(2026, 9, 1, 9, 15))
    assert signals(EmaRsi(**WIDE, first_entry=time(9, 15), max_trades=5), early)


def test_on_candle_works_without_explicit_update_and_is_idempotent():
    cs = candles(v_shape())
    a, b = EmaRsi(**WIDE, max_trades=5), EmaRsi(**WIDE, max_trades=5)
    for i, c in enumerate(cs):
        b.update(c, cs[: i + 1])  # engine-style: update first, then on_candle
    ra = signals(a, cs)
    rb = []
    b2 = EmaRsi(**WIDE, max_trades=5)
    for i, c in enumerate(cs):
        b2.update(c, cs[: i + 1])
        s = b2.on_candle(c, cs[: i + 1])
        if s:
            rb.append((c, s))
    assert [(c.ts, s.side) for c, s in ra] == [(c.ts, s.side) for c, s in rb]


def test_invalid_periods_rejected():
    with pytest.raises(ValueError):
        EmaRsi(fast=21, slow=9)


# --- engine / backtest plumbing ---------------------------------------
class Spy(Strategy):
    name = "spy"

    def __init__(self):
        self.updates, self.asked = [], []

    def update(self, candle, history):
        self.updates.append((candle.symbol, candle.ts))

    def on_candle(self, candle, history):
        self.asked.append(candle.symbol)
        return Signal(candle.symbol, Side.BUY, candle.close - 2, candle.close + 4, "spy")


def day(sym, d, px=100.0):
    return candles([px] * 75, sym, start=datetime(d.year, d.month, d.day, 9, 15))


def test_engine_updates_every_candle_but_only_trades_tradable_symbols():
    spy = Spy()
    eng = Engine(FREE, [spy])
    eng.tradable = {"B"}
    stream = sorted(day("A", date(2026, 9, 1)) + day("B", date(2026, 9, 1)), key=lambda c: (c.ts, c.symbol))
    eng.run(stream)
    assert len(spy.updates) == len(stream)  # indicators saw A as well
    assert set(spy.asked) == {"B"}  # but A was never offered a trade


def test_backtest_keeps_indicators_warm_on_unselected_days():
    spy = Spy()
    ds = [date(2026, 9, 1) + timedelta(days=i) for i in range(8)]
    cs = []
    for d in ds:
        cs += day("A", d, 100.0) + day("B", d, 100.0)
    sel = AtrGapSelector(daily_bars(cs), top_n=1, stage1_n=2, atr_period=3, weights=Weights(min_price=10))
    run_backtest(cs, FREE, [spy], sel)
    assert len(spy.updates) == len(cs)  # every candle, selected or not, skipped days included


def test_backtest_restricted_days_still_warm_up_on_excluded_days():
    spy = Spy()
    ds = [date(2026, 9, 1) + timedelta(days=i) for i in range(4)]
    cs = [c for d in ds for c in day("A", d)]
    r = run_backtest(cs, FREE, [spy], only_days={ds[3]})
    assert len(spy.updates) == len(cs) and r.days == [ds[3]]


def test_random_control_with_atr_geometry():
    cs = []
    for i in range(6):
        d = date(2026, 9, 1) + timedelta(days=i)
        cs += candles([100 + (j % 7) * 0.4 for j in range(75)], "AAA", datetime(d.year, d.month, d.day, 9, 15))
    r = run_backtest(cs, FREE, [RandomEntry(rr=2.0, seed=4, atr_mult=2.0, atr_period=5)])
    assert r.trades
    for t in r.trades[:3]:
        assert t.exit_reason in ("stop", "target", "square_off", "eod_forced")
    a = run_backtest(cs, FREE, [RandomEntry(rr=2.0, seed=4, atr_mult=2.0, atr_period=5)]).trades
    assert [(t.opened_at, t.side) for t in a] == [(t.opened_at, t.side) for t in r.trades]


def test_end_to_end_ema_rsi_trades_a_trending_series():
    cs = []
    for i in range(3):
        d = date(2026, 9, 1) + timedelta(days=i)
        cs += candles(v_shape(15, 55), "AAA", datetime(d.year, d.month, d.day, 9, 15))
    r = run_backtest(cs, FREE, [EmaRsi(**WIDE, max_trades=2)])
    assert r.summary.trades > 0 and all(t.strategy == "ema_rsi" for t in r.trades)
