import copy
import re
from datetime import time

import pytest
import yaml
from fakes import FakeKite

from nse_trader.config import Config
from nse_trader.kite.broker import KiteMcpBroker, LiveNotEnabled
from nse_trader.models import Instrument, Side
from nse_trader.premarket.models import NewsItem
from nse_trader.premarket.ranker import Weights
from nse_trader.premarket.tagger import ClaudeTagger
from nse_trader.rules import (DEFAULT_PERSONA, DEFAULT_RULES, RulesError, load_persona,
                              load_rules, parse_rules)
from nse_trader.strategies.ema_rsi import EmaRsi
from nse_trader.strategies.orb import ORB

RAW = yaml.safe_load(DEFAULT_RULES.read_text())


def edited(**paths):
    """Copy of the shipped rules with dotted-path overrides, e.g. {"risk.per_trade_pct": 0.5}."""
    raw = copy.deepcopy(RAW)
    for path, value in paths.items():
        *parents, leaf = path.split(".")
        node = raw
        for p in parents:
            node = node[p]
        if value is KeyError:
            del node[leaf]
        else:
            node[leaf] = value
    return raw


# --- shipped file ------------------------------------------------------
def test_shipped_rules_load_and_match_code_defaults():
    """rules.yaml and the dataclass defaults must not drift apart silently."""
    rules = load_rules()
    default = Config()
    assert rules.config.risk == default.risk
    assert rules.config.costs == default.costs
    assert rules.premarket.weights == Weights()
    assert rules.candle_interval == "5minute"
    ref = ORB()
    o = rules.orb  # disabled in the shipped file but still parsed and validated
    assert not o.enabled and (o.range_candles, o.rr, o.last_entry) == (ref.range_candles, ref.rr, ref.last_entry)
    (wrapped,) = rules.strategies()
    assert type(wrapped).__name__ == "FilteredStrategy" and wrapped.name == "ema_rsi"
    active = wrapped.inner
    assert type(active).__name__ == "EmaRsi"
    ref_e = EmaRsi()
    assert (active.fast_p, active.slow_p, active.rsi_p, active.rsi_long, active.rsi_short,
            active.atr_p, active.atr_mult, active.rr, active.first_entry, active.last_entry,
            active.max_trades) == (ref_e.fast_p, ref_e.slow_p, ref_e.rsi_p, ref_e.rsi_long,
                                   ref_e.rsi_short, ref_e.atr_p, ref_e.atr_mult, ref_e.rr,
                                   ref_e.first_entry, ref_e.last_entry, ref_e.max_trades)


def test_schedule_and_times_parsed():
    r = load_rules()
    assert r.schedule.premarket_stage1 == time(8, 30) and r.schedule.premarket_stage2 == time(9, 8)
    assert r.config.risk.square_off == time(15, 5) and r.config.risk.entry_cutoff == time(14, 30)


def test_disabled_strategies_are_not_instantiated():
    r = parse_rules(edited(**{"strategies.orb.enabled": False, "strategies.ema_rsi.enabled": False}))
    assert r.strategies() == []
    both = parse_rules(edited(**{"strategies.orb.enabled": True}))
    assert [type(x.inner).__name__ for x in both.strategies()] == ["ORB", "EmaRsi"]
    plain = parse_rules(edited(**{"filters.volume.enabled": False, "filters.vwap.side_filter": False}))
    assert plain.filters.spec is None
    assert [type(x).__name__ for x in plain.strategies()] == ["EmaRsi"]  # no gate -> no wrapper


# --- strictness --------------------------------------------------------
@pytest.mark.parametrize("overrides,fragment", [
    ({"risk.per_trade_pct": 0.1}, "outside allowed range"),            # 10% per trade
    ({"risk.max_daily_loss_pct": 0.5}, "outside allowed range"),
    ({"risk.per_trade_pct": 0.0}, "outside allowed range"),
    ({"risk.per_trade_pct": 0.04}, "cannot exceed max_daily_loss_pct"),
    ({"risk.max_open_positions": 0}, "outside allowed range"),
    ({"risk.max_open_positions": 2.5}, "integer"),
    ({"risk.per_trade_pct": True}, "number"),
    ({"risk.per_trade_pct": "1%"}, "number"),
    ({"risk.max_position_notional_pct": 1.5}, "cannot exceed max_total_notional_pct"),
    ({"risk.bogus_limit": 1}, "unknown key"),
    ({"risk.min_stop_pct": KeyError}, "missing key"),
    ({"schedule.entry_cutoff": 870}, "quoted"),                         # unquoted 14:30 -> int
    ({"schedule.entry_cutoff": "25:00"}, "invalid time"),
    ({"schedule.square_off": "14:00"}, "strictly increasing"),
    ({"schedule.premarket_stage2": "08:00"}, "strictly increasing"),
    ({"data.candle_interval": "7minute"}, "candle_interval"),
    ({"strategies.orb.last_entry": "14:45"}, "after schedule.entry_cutoff"),
    ({"strategies.ema_rsi.fast": 30}, "fast must be smaller"),
    ({"strategies.ema_rsi.rsi_long_min": 80}, "min < max"),
    ({"strategies.ema_rsi.rsi_short_max": 120}, "outside allowed range"),
    ({"strategies.ema_rsi.atr_mult": 0}, "outside allowed range"),
    ({"strategies.ema_rsi.last_entry": "15:00"}, "first_entry < last_entry"),
    ({"strategies.ema_rsi.first_entry": "13:45"}, "first_entry < last_entry"),
    ({"strategies.ema_rsi.max_trades_per_symbol": 0}, "outside allowed range"),
    ({"strategies.ema_rsi.nonsense": 1}, "unknown key"),
    ({"filters.volume.rvol_min": 50}, "outside allowed range"),
    ({"filters.volume.rvol_min_days": 30}, "cannot exceed rvol_lookback_days"),
    ({"filters.volume.enabled": "yes"}, "true/false"),
    ({"filters.vwap.side_filter": 1}, "true/false"),
    ({"filters.macd": {}}, "unknown key"),
    ({"option_chain.expiry": "weekly"}, "only 'nearest'"),
    ({"option_chain.pcr_bearish": 1.5}, "must be below pcr_bullish"),
    ({"option_chain.strike_window_pct": 0}, "outside allowed range"),
    ({"option_chain.enabled": 1}, "true/false"),
    ({"option_chain.surprise": 1}, "unknown key"),
    ({"premarket.weights_stage1.atr": 0.9}, "sum to 1.0"),
    ({"premarket.weights_stage2.gap": 0.5}, "sum to 1.0"),
    ({"premarket.final_candidates": 30}, "cannot exceed stage1_candidates"),
    ({"live_safety.require_env": ""}, "environment variable"),
    ({"live_safety.halt_on_position_mismatch": "yes"}, "true/false"),
    ({"capital.starting": -5}, "outside allowed range"),
])
def test_bad_rules_are_rejected(overrides, fragment):
    with pytest.raises(RulesError, match=fragment):
        parse_rules(edited(**overrides))


def test_unknown_top_level_section_rejected():
    raw = edited()
    raw["leverage"] = {"x": 1}
    with pytest.raises(RulesError, match="unknown key"):
        parse_rules(raw)


def test_invalid_yaml_and_non_mapping(tmp_path):
    bad = tmp_path / "r.yaml"
    bad.write_text("risk: [unclosed")
    with pytest.raises(RulesError, match="invalid YAML"):
        load_rules(bad)
    with pytest.raises(RulesError, match="expected a mapping"):
        parse_rules(["a", "b"])


# --- persona is separate -----------------------------------------------
def test_persona_loads_and_holds_no_numbers():
    text = load_persona()
    assert "untrusted" in text.lower()  # prompt-injection guard present
    # Limits belong in rules.yaml; the persona must not duplicate or contradict them.
    assert not re.search(r"\d", text) and "%" not in text and "Rs" not in text


def test_rules_file_holds_no_persona_prose():
    text = DEFAULT_RULES.read_text().lower()
    assert "you are" not in text and "you never" not in text


def test_empty_persona_rejected(tmp_path):
    p = tmp_path / "p.md"
    p.write_text("  \n")
    with pytest.raises(RulesError, match="empty"):
        load_persona(p)


class Stub:
    def __init__(self):
        self.messages = self
        self.kw = None

    def create(self, **kw):
        self.kw = kw
        return type("R", (), {"content": [type("C", (), {"text": "[]"})()]})()


def test_persona_is_sent_as_system_prompt():
    stub = Stub()
    ClaudeTagger(stub, model="m", persona=load_persona()).tag([NewsItem("h", "s")], {"AAA": "A"})
    assert stub.kw["system"] == load_persona() and stub.kw["model"] == "m"
    assert "system" not in _kw_without_persona()


def _kw_without_persona():
    stub = Stub()
    ClaudeTagger(stub).tag([NewsItem("h", "s")], {"AAA": "A"})
    return stub.kw


# --- live safety wiring ------------------------------------------------
def test_live_gate_uses_configured_env_var():
    with pytest.raises(LiveNotEnabled, match="MY_FLAG"):
        KiteMcpBroker(FakeKite(), Config(), live=True, environ={"NSE_TRADER_LIVE": "1"},
                      require_env="MY_FLAG")
    KiteMcpBroker(FakeKite(), Config(), live=True, environ={"MY_FLAG": "1"}, require_env="MY_FLAG")


def test_mismatch_policy_can_be_log_only():
    fake = FakeKite({"AAA": 100.0})
    b = KiteMcpBroker(fake, Config(), live=True, environ={"NSE_TRADER_LIVE": "1"},
                      halt_on_mismatch=False)
    from nse_trader.models import Candle
    from datetime import datetime
    ts = datetime(2026, 10, 26, 9, 30)
    b.on_candle(Candle("AAA", ts, 100, 101, 99, 100, 1))
    b.place_entry(Instrument("AAA"), Side.BUY, 10, 98.0, 104.0, "orb")
    b.on_candle(Candle("AAA", ts.replace(minute=35), 100, 101, 99, 100, 1))
    fake.net["AAA"] += 5
    assert b.reconcile() and not b.halted  # reported, but no emergency flatten
