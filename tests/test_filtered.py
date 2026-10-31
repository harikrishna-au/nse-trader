from datetime import date, datetime, timedelta

import pytest

from nse_trader.models import Candle, Side, Signal
from nse_trader.strategies.base import Strategy
from nse_trader.strategies.ema_rsi import EmaRsi
from nse_trader.strategies.filtered import FilteredStrategy, FilterSpec
from nse_trader.strategies.orb import ORB


class Always(Strategy):
    """Proposes a long on every candle so the gate is the only thing under test."""

    name = "always"

    def __init__(self, side=Side.BUY):
        self.side, self.rejected = side, 0

    def on_candle(self, candle, history):
        px = candle.close
        stop, target = (px - 1, px + 2) if self.side is Side.BUY else (px + 1, px - 2)
        return Signal(candle.symbol, self.side, stop, target, self.name)

    def reject(self, signal):
        self.rejected += 1


def c(d, i, px, vol, o=None):
    ts = datetime(d.year, d.month, d.day, 9, 15) + timedelta(minutes=5 * i)
    o = px if o is None else o
    return Candle("AAA", ts, o, max(o, px), min(o, px), px, vol)


def warm(fs, days=6, bars=12, vol=1000):
    """Prior days with steady volume so RVOL exists. Returns the next date."""
    d = date(2026, 9, 1)
    for k in range(days):
        day = d + timedelta(days=k)
        for i in range(bars):
            cn = c(day, i, 100.0, vol)
            fs.update(cn, [cn])
    return d + timedelta(days=days)


def feed(fs, candle):
    fs.update(candle, [candle])
    return fs.on_candle(candle, [candle])


def test_passes_with_volume_and_vwap_confirmation():
    inner = Always()
    fs = FilteredStrategy(inner, FilterSpec(rvol_min=1.5, vwap_side=True))
    d = warm(fs)
    for i in range(5):
        feed(fs, c(d, i, 100.0, 1000))
    # price up through VWAP on 2x the usual volume for that bar
    sig = feed(fs, c(d, 5, 101.0, 2000, o=100.0))
    assert sig is not None and sig.side is Side.BUY


def test_vetoes_low_relative_volume_and_returns_the_slot():
    inner = Always()
    fs = FilteredStrategy(inner, FilterSpec(rvol_min=1.5, vwap_side=False))
    d = warm(fs)
    for i in range(1, 5):
        feed(fs, c(d, i, 101.0, 1000))  # normal volume
    n = inner.rejected
    assert feed(fs, c(d, 5, 101.0, 1100)) is None  # rvol 1.1 < 1.5
    assert inner.rejected == n + 1 and fs.vetoed > 0


def test_vetoes_long_below_vwap_and_short_above_vwap():
    d_long = FilteredStrategy(Always(Side.BUY), FilterSpec(rvol_min=None, vwap_side=True))
    d = warm(d_long)
    for i in range(1, 4):
        feed(d_long, c(d, i, 105.0, 1000))  # VWAP ~105
    assert feed(d_long, c(d, 4, 100.0, 1000)) is None  # long, but close 100 < VWAP

    short = FilteredStrategy(Always(Side.SELL), FilterSpec(rvol_min=None, vwap_side=True))
    d = warm(short)
    for i in range(1, 4):
        feed(short, c(d, i, 95.0, 1000))
    assert feed(short, c(d, 4, 100.0, 1000)) is None  # short, but close 100 > VWAP 95
    assert feed(short, c(d, 5, 90.0, 1000)).side is Side.SELL  # below VWAP -> allowed


def test_missing_rvol_history_vetoes_rather_than_guesses():
    fs = FilteredStrategy(Always(), FilterSpec(rvol_min=1.5, vwap_side=False))
    d = date(2026, 9, 1)
    assert feed(fs, c(d, 3, 100.0, 5000)) is None  # no prior days -> cannot confirm


def test_surge_filter():
    fs = FilteredStrategy(Always(), FilterSpec(rvol_min=None, surge_min=2.0, vwap_side=False, surge_bars=5))
    d = date(2026, 9, 1)
    for i in range(1, 7):
        feed(fs, c(d, i, 100.0, 1000))
    assert feed(fs, c(d, 7, 100.0, 1500)) is None  # 1.5x < 2x
    assert feed(fs, c(d, 8, 100.0, 2600)) is not None


def test_name_is_inherited_and_no_filters_is_transparent():
    fs = FilteredStrategy(Always(), FilterSpec(rvol_min=None, surge_min=None, vwap_side=False))
    assert fs.name == "always"
    d = date(2026, 9, 1)
    assert feed(fs, c(d, 1, 100.0, 1)) is not None


def test_update_and_on_candle_do_not_double_count_features():
    fs = FilteredStrategy(Always(), FilterSpec(rvol_min=None, vwap_side=True))
    d = date(2026, 9, 1)
    cn = c(d, 1, 100.0, 1000)
    fs.update(cn, [cn])
    fs.on_candle(cn, [cn])
    fs.update(cn, [cn])
    assert fs.tracker._s["AAA"].v == 1000  # volume counted once


def test_vetoed_signal_does_not_burn_orb_or_ema_budget():
    orb = ORB()
    fs = FilteredStrategy(orb, FilterSpec(rvol_min=99.0, vwap_side=False))  # nothing can pass
    d = date(2026, 9, 1)
    hist = [c(d, i, 100.0, 1000) for i in range(3)]
    for h in hist:
        fs.update(h, hist)
    brk = c(d, 3, 110.0, 5000, o=100.0)
    fs.update(brk, hist + [brk])
    assert fs.on_candle(brk, hist + [brk]) is None
    assert "AAA" not in orb._traded  # slot given back: a later breakout can still fire
    ema = EmaRsi()
    ema._count["AAA"] = 1
    ema.reject(Signal("AAA", Side.BUY, 1, 3, "ema_rsi"))
    assert ema._count["AAA"] == 0
    ema.reject(Signal("AAA", Side.BUY, 1, 3, "ema_rsi"))
    assert ema._count["AAA"] == 0  # never negative
