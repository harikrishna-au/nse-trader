from datetime import date, datetime

import pytest
from fakes import FakeKite

from nse_trader.models import Side, Signal
from nse_trader.optionchain.analytics import max_pain, oi_walls, pcr_oi, pcr_volume, read_chain
from nse_trader.optionchain.kite import fetch_chain
from nse_trader.optionchain.models import Chain, OptionRow
from nse_trader.optionchain.recorder import load, record
from nse_trader.optionchain.service import attach_views
from nse_trader.premarket.models import Candidate
from nse_trader.rules import load_rules
from nse_trader.strategies.base import Strategy
from nse_trader.strategies.filtered import FilteredStrategy, FilterSpec

TODAY = date(2026, 10, 26)
NOW = datetime(2026, 10, 26, 9, 8)


def chain(spot=102.0, calls=((90, 10), (100, 20), (110, 5)), puts=((90, 5), (100, 20), (110, 10)),
          vol_c=0, vol_p=0):
    rows = [OptionRow(k, "CE", oi, vol_c, 1.0) for k, oi in calls] + \
           [OptionRow(k, "PE", oi, vol_p, 1.0) for k, oi in puts]
    return Chain("AAA", spot, date(2026, 10, 27), NOW, rows)


# --- analytics (hand-computed) ----------------------------------------
def test_pcr():
    assert pcr_oi(chain()) == pytest.approx(35 / 35)
    assert pcr_oi(chain(puts=((100, 70),))) == pytest.approx(2.0)
    assert pcr_oi(chain(calls=())) is None
    assert pcr_volume(chain(vol_c=10, vol_p=15)) == pytest.approx(1.5)


def test_max_pain_by_hand():
    # strike 90: puts pay (10*20 + 20*10) = 400; 100: calls 10*10 + puts 10*10 = 200; 110: 400
    assert max_pain(chain()) == 100
    assert max_pain(Chain("A", 1, TODAY, NOW, [])) is None


def test_oi_walls_split_around_spot():
    w = oi_walls(chain(spot=102.0))
    assert (w.support, w.resistance) == (100, 110)  # largest put OI <= spot, call OI >= spot
    assert oi_walls(chain(spot=95.0)).support == 90
    assert oi_walls(chain(spot=200.0)).resistance is None


def test_bias_thresholds_and_thin_chains():
    bull = read_chain(chain(puts=((100, 80),)), 1.2, 0.7, min_total_oi=10)
    bear = read_chain(chain(puts=((100, 5),)), 1.2, 0.7, min_total_oi=10)
    mid = read_chain(chain(), 1.2, 0.7, min_total_oi=10)
    assert (bull.bias, bear.bias, mid.bias) == ("bullish", "bearish", "neutral")
    assert read_chain(chain(), min_total_oi=1_000_000).bias == "insufficient"
    assert read_chain(chain(calls=()), min_total_oi=0).bias == "insufficient"
    assert any("PCR" in r for r in bull.reasons)


# --- fetcher -----------------------------------------------------------
def instruments(expiries=("2026-10-27", "2026-11-24"), strikes=(80, 90, 100, 110, 120, 200)):
    out = []
    for e in expiries:
        for k in strikes:
            for kind in ("CE", "PE"):
                out.append({"tradingsymbol": f"AAA{e[5:7]}{e[8:]}{k}{kind}", "strike": k,
                            "expiry_date": e, "instrument_type": kind})
    return out


def kite_with_chain():
    f = FakeKite()
    f.options["AAA"] = instruments()
    for ins in f.options["AAA"]:
        oi = 100 if ins["instrument_type"] == "PE" else 50
        f.quotes[f"NFO:{ins['tradingsymbol']}"] = {"oi": oi, "volume": 7, "last_price": 2.5}
    return f


def test_fetch_picks_nearest_expiry_and_strike_window():
    f = kite_with_chain()
    ch = fetch_chain(f, "AAA", 100.0, TODAY, window_pct=0.15, now=NOW)
    assert ch.expiry == date(2026, 10, 27)
    assert sorted({r.strike for r in ch.rows}) == [90, 100, 110]  # 80/120/200 outside +-15%
    assert len(ch.rows) == 6 and all(r.ltp == 2.5 for r in ch.rows)


def test_fetch_skips_past_expiries_and_missing_quotes():
    f = kite_with_chain()
    ch = fetch_chain(f, "AAA", 100.0, date(2026, 10, 28), window_pct=0.15, now=NOW)
    assert ch.expiry == date(2026, 11, 24)  # the 27th has expired
    f.quotes.pop(f"NFO:AAA1124100CE")
    ch = fetch_chain(f, "AAA", 100.0, date(2026, 10, 28), window_pct=0.15, now=NOW)
    assert (100, "CE") not in {(r.strike, r.right) for r in ch.rows}


def test_fetch_non_fno_stock_returns_none():
    assert fetch_chain(FakeKite(), "ZZZ", 100.0, TODAY) is None


def test_fetch_chunks_large_chains():
    f = FakeKite()
    f.options["AAA"] = instruments(expiries=("2026-10-27",), strikes=tuple(range(60, 140)))
    for ins in f.options["AAA"]:
        f.quotes[f"NFO:{ins['tradingsymbol']}"] = {"oi": 1, "volume": 1, "last_price": 1}
    import nse_trader.optionchain.kite as k
    old, k.CHUNK = k.CHUNK, 50
    try:
        ch = fetch_chain(f, "AAA", 100.0, TODAY, window_pct=0.5, now=NOW)
    finally:
        k.CHUNK = old
    calls = [a for t, a in f.calls if t == "get_quotes"]
    assert len(calls) > 1 and all(len(a["instruments"]) <= 50 for a in calls)
    assert len(ch.rows) == len(f.options["AAA"]) - sum(1 for i in f.options["AAA"] if not 50 <= i["strike"] <= 150)


# --- recorder, service --------------------------------------------------
def test_recorder_roundtrip(tmp_path):
    c = chain()
    path = record(c, tmp_path)
    assert path.parent.name == "chains" and path.name == "AAA_0908.json"
    back = load(path)
    assert back.rows == c.rows and back.expiry == c.expiry and back.spot == c.spot


def oc_rules():
    return load_rules().option_chain


def test_attach_views_tags_candidates_records_and_survives_failures(tmp_path):
    f = kite_with_chain()
    good, nofno, nopx = Candidate("AAA", 0.02, preopen_price=100.0), Candidate("ZZZ", 0.02, preopen_price=50.0), Candidate("QQQ", 0.02)
    oc = oc_rules().__class__(**{**oc_rules().__dict__, "min_total_oi": 10, "strike_window_pct": 0.15})
    biases = attach_views(f, [good, nofno, nopx], oc, TODAY, tmp_path, now=NOW)
    assert biases == {"AAA": "bullish"} and good.chain_bias == "bullish"  # PCR 2.0
    assert any("no option chain" in r for r in nofno.reasons) and nofno.chain_bias is None
    assert nopx.chain_bias is None and not nopx.reasons
    assert list(tmp_path.rglob("AAA_0908.json"))

    class Boom(FakeKite):
        def call(self, tool, args=None):
            raise RuntimeError("network")

    assert attach_views(Boom(), [Candidate("AAA", 0.02, preopen_price=100.0)], oc, TODAY, tmp_path) == {}


def test_recording_can_be_switched_off(tmp_path):
    f = kite_with_chain()
    oc = oc_rules().__class__(**{**oc_rules().__dict__, "record_snapshots": False, "strike_window_pct": 0.15})
    attach_views(f, [Candidate("AAA", 0.02, preopen_price=100.0)], oc, TODAY, tmp_path, now=NOW)
    assert not list(tmp_path.rglob("*.json"))


# --- veto gate ----------------------------------------------------------
class Always(Strategy):
    name = "always"

    def __init__(self, side):
        self.side = side

    def on_candle(self, candle, history):
        px = candle.close
        stop, tgt = (px - 1, px + 2) if self.side is Side.BUY else (px + 1, px - 2)
        return Signal(candle.symbol, self.side, stop, tgt, "always")


def gated(side, veto=True):
    from nse_trader.models import Candle
    fs = FilteredStrategy(Always(side), FilterSpec(rvol_min=None, vwap_side=False, chain_veto=veto))
    cn = Candle("AAA", datetime(2026, 10, 26, 10, 0), 100, 101, 99, 100, 1000)
    return fs, cn


def test_chain_veto_blocks_only_trades_against_the_lean():
    for bias, side, blocked in (("bullish", Side.SELL, True), ("bullish", Side.BUY, False),
                                ("bearish", Side.BUY, True), ("bearish", Side.SELL, False),
                                ("neutral", Side.BUY, False), ("neutral", Side.SELL, False)):
        fs, cn = gated(side)
        fs.chain_bias = {"AAA": bias}
        assert (fs.on_candle(cn, [cn]) is None) == blocked, (bias, side)
    fs, cn = gated(Side.SELL)  # no view for the symbol -> never blocks
    assert fs.on_candle(cn, [cn]) is not None
    fs, cn = gated(Side.SELL, veto=False)
    fs.chain_bias = {"AAA": "bullish"}
    assert fs.on_candle(cn, [cn]) is not None  # veto switched off


def test_shipped_rules_record_chains_but_never_veto():
    oc = load_rules().option_chain
    assert oc.enabled and oc.record_snapshots and not oc.veto_against_bias
    assert load_rules().filters.spec.chain_veto is False
