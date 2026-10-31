"""Load and validate config/rules.yaml (limits and parameters) and
config/persona.md (the agent's character). The two are deliberately separate files
and are loaded by separate functions."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import time
from pathlib import Path
from typing import Any

import yaml

from .config import Config, CostModel, RiskConfig
from .kite.feed import INTERVAL_MIN
from .premarket.ranker import Weights
from .strategies.base import Strategy
from .strategies.ema_rsi import EmaRsi
from .strategies.filtered import FilteredStrategy, FilterSpec
from .strategies.orb import ORB

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"
DEFAULT_RULES = CONFIG_DIR / "rules.yaml"
DEFAULT_PERSONA = CONFIG_DIR / "persona.md"


class RulesError(ValueError):
    """rules.yaml is malformed or unsafe."""


@dataclass(frozen=True)
class FeedRules:
    stale_after_s: float
    flatten_after_s: float
    tick_stale_s: float


@dataclass(frozen=True)
class Schedule:
    premarket_stage1: time
    premarket_stage2: time
    entry_cutoff: time
    square_off: time
    market_close: time


@dataclass(frozen=True)
class OrbRules:
    enabled: bool
    range_candles: int
    rr: float
    last_entry: time

    def build(self) -> ORB:
        return ORB(self.range_candles, self.rr, self.last_entry)


@dataclass(frozen=True)
class EmaRsiRules:
    enabled: bool
    fast: int
    slow: int
    rsi_period: int
    rsi_long: tuple[float, float]
    rsi_short: tuple[float, float]
    atr_period: int
    atr_mult: float
    rr: float
    first_entry: time
    last_entry: time
    max_trades: int

    def build(self) -> EmaRsi:
        return EmaRsi(self.fast, self.slow, self.rsi_period, self.rsi_long, self.rsi_short,
                      self.atr_period, self.atr_mult, self.rr, self.first_entry,
                      self.last_entry, self.max_trades)


@dataclass(frozen=True)
class FilterRules:
    spec: FilterSpec | None  # None = no gates at all

    def wrap(self, strategy: Strategy) -> Strategy:
        return FilteredStrategy(strategy, self.spec) if self.spec else strategy


@dataclass(frozen=True)
class OptionChainRules:
    enabled: bool
    underlying_for_stocks: bool
    expiry: str
    strike_window_pct: float
    pcr_bullish: float
    pcr_bearish: float
    min_total_oi: int
    record_snapshots: bool
    veto_against_bias: bool


@dataclass(frozen=True)
class PremarketRules:
    stage1_n: int
    final_n: int
    atr_period: int
    news_lookback_hours: float
    weights: Weights
    llm_model: str
    llm_max_headlines: int


@dataclass(frozen=True)
class LiveSafety:
    require_env: str
    halt_on_position_mismatch: bool


@dataclass(frozen=True)
class Rules:
    config: Config
    schedule: Schedule
    candle_interval: str
    feed: FeedRules
    universe_file: Path | None
    filters: FilterRules
    option_chain: OptionChainRules
    orb: OrbRules  # parsed and validated even when disabled (the backtester compares them)
    ema_rsi: EmaRsiRules
    premarket: PremarketRules
    live_safety: LiveSafety

    def strategies(self) -> list[Strategy]:
        out: list[Strategy] = []
        if self.orb.enabled:
            out.append(self.filters.wrap(self.orb.build()))
        if self.ema_rsi.enabled:
            out.append(self.filters.wrap(self.ema_rsi.build()))
        return out


# --- helpers -----------------------------------------------------------
def _map(raw: Any, where: str, keys: set[str]) -> dict:
    if not isinstance(raw, dict):
        raise RulesError(f"{where}: expected a mapping")
    unknown, missing = set(raw) - keys, keys - set(raw)
    if unknown:
        raise RulesError(f"{where}: unknown key(s) {sorted(unknown)}")
    if missing:
        raise RulesError(f"{where}: missing key(s) {sorted(missing)}")
    return raw


def _num(d: dict, key: str, where: str, lo: float, hi: float, *, integer=False,
         lo_open=False) -> float | int:
    v = d[key]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (integer and not isinstance(v, int)):
        raise RulesError(f"{where}.{key}: expected {'an integer' if integer else 'a number'}, got {v!r}")
    if (v <= lo if lo_open else v < lo) or v > hi:
        raise RulesError(f"{where}.{key}: {v} outside allowed range "
                         f"{'(' if lo_open else '['}{lo}, {hi}]")
    return v


def _time(d: dict, key: str, where: str) -> time:
    v = d[key]
    if not isinstance(v, str) or not re.fullmatch(r"\d{2}:\d{2}", v):
        raise RulesError(f"{where}.{key}: expected a quoted \"HH:MM\" string, got {v!r} "
                         "(unquoted 14:30 is read by YAML as a number)")
    h, m = int(v[:2]), int(v[3:])
    if h > 23 or m > 59:
        raise RulesError(f"{where}.{key}: invalid time {v!r}")
    return time(h, m)


def _bool(d: dict, key: str, where: str) -> bool:
    if not isinstance(d[key], bool):
        raise RulesError(f"{where}.{key}: expected true/false, got {d[key]!r}")
    return d[key]


# --- rules.yaml --------------------------------------------------------
def parse_rules(raw: Any) -> Rules:
    top = _map(raw, "rules", {"capital", "risk", "schedule", "costs", "data", "strategies",
                              "filters", "option_chain", "premarket", "live_safety"})

    cap = _map(top["capital"], "capital", {"starting"})
    starting = float(_num(cap, "starting", "capital", 0, 1e9, lo_open=True))

    r = _map(top["risk"], "risk", {"per_trade_pct", "max_daily_loss_pct", "max_open_positions",
                                    "max_position_notional_pct", "max_total_notional_pct",
                                    "min_stop_pct", "max_drawdown_pct", "max_5day_loss_pct",
                                    "max_losing_streak_days"})
    # Hard ceilings: a mistyped 0.1 instead of 0.01 must not be accepted.
    per_trade = float(_num(r, "per_trade_pct", "risk", 0, 0.05, lo_open=True))
    daily = float(_num(r, "max_daily_loss_pct", "risk", 0, 0.10, lo_open=True))
    if per_trade > daily:
        raise RulesError("risk: per_trade_pct cannot exceed max_daily_loss_pct")
    pos_n = int(_num(r, "max_open_positions", "risk", 1, 20, integer=True))
    pos_cap = float(_num(r, "max_position_notional_pct", "risk", 0, 5.0, lo_open=True))
    total_cap = float(_num(r, "max_total_notional_pct", "risk", 0, 5.0, lo_open=True))
    if pos_cap > total_cap:
        raise RulesError("risk: max_position_notional_pct cannot exceed max_total_notional_pct")
    min_stop = float(_num(r, "min_stop_pct", "risk", 0, 0.05, lo_open=True))
    dd_pct = float(_num(r, "max_drawdown_pct", "risk", 0, 0.5, lo_open=True))
    loss5 = float(_num(r, "max_5day_loss_pct", "risk", 0, 0.3, lo_open=True))
    streak = int(_num(r, "max_losing_streak_days", "risk", 2, 30, integer=True))
    if loss5 < daily:
        raise RulesError("risk: max_5day_loss_pct must be at least max_daily_loss_pct (one bad day alone must not trip it)")
    if dd_pct < loss5:
        raise RulesError("risk: max_drawdown_pct must be at least max_5day_loss_pct")

    s = _map(top["schedule"], "schedule", {"premarket_stage1", "premarket_stage2", "entry_cutoff",
                                            "square_off", "market_close"})
    sched = Schedule(*(_time(s, k, "schedule") for k in (
        "premarket_stage1", "premarket_stage2", "entry_cutoff", "square_off", "market_close")))
    order = [sched.premarket_stage1, sched.premarket_stage2, sched.entry_cutoff,
             sched.square_off, sched.market_close]
    if order != sorted(order) or len(set(order)) != len(order):
        raise RulesError("schedule: times must be strictly increasing in the order "
                         "stage1 < stage2 < entry_cutoff < square_off < market_close")

    c = _map(top["costs"], "costs", {"brokerage_pct", "brokerage_cap", "stt_sell_pct",
                                      "exchange_txn_pct", "sebi_pct", "stamp_buy_pct",
                                      "gst_pct", "slippage_pct"})
    costs = CostModel(**{k: float(_num(c, k, "costs", 0, 1.0 if k != "brokerage_cap" else 1e5))
                         for k in c})

    d = _map(top["data"], "data", {"candle_interval", "universe_file", "stale_after_s", "flatten_after_s",
                                   "tick_stale_s"})
    stale = float(_num(d, "stale_after_s", "data", 60, 3600))
    flat = float(_num(d, "flatten_after_s", "data", 60, 7200))
    tick_s = float(_num(d, "tick_stale_s", "data", 5, 300))
    if flat < stale:
        raise RulesError("data: flatten_after_s must be at least stale_after_s")
    if d["candle_interval"] not in INTERVAL_MIN:
        raise RulesError(f"data.candle_interval: must be one of {sorted(INTERVAL_MIN)}")
    uni = d["universe_file"]
    if uni is not None and not isinstance(uni, str):
        raise RulesError("data.universe_file: expected a path string or null")

    st = _map(top["strategies"], "strategies", {"orb", "ema_rsi"})
    o = _map(st["orb"], "strategies.orb", {"enabled", "range_candles", "rr", "last_entry"})
    orb = OrbRules(_bool(o, "enabled", "strategies.orb"),
                   int(_num(o, "range_candles", "strategies.orb", 1, 12, integer=True)),
                   float(_num(o, "rr", "strategies.orb", 0, 10, lo_open=True)),
                   _time(o, "last_entry", "strategies.orb"))
    if orb.last_entry > sched.entry_cutoff:
        raise RulesError("strategies.orb.last_entry is after schedule.entry_cutoff")

    e = _map(st["ema_rsi"], "strategies.ema_rsi", {
        "enabled", "fast", "slow", "rsi_period", "rsi_long_min", "rsi_long_max", "rsi_short_min",
        "rsi_short_max", "atr_period", "atr_mult", "rr", "first_entry", "last_entry",
        "max_trades_per_symbol"})
    w = "strategies.ema_rsi"
    fast = int(_num(e, "fast", w, 2, 200, integer=True))
    slow = int(_num(e, "slow", w, 3, 400, integer=True))
    if fast >= slow:
        raise RulesError(f"{w}: fast must be smaller than slow")
    lmin, lmax = float(_num(e, "rsi_long_min", w, 0, 100)), float(_num(e, "rsi_long_max", w, 0, 100))
    smin, smax = float(_num(e, "rsi_short_min", w, 0, 100)), float(_num(e, "rsi_short_max", w, 0, 100))
    if lmin >= lmax or smin >= smax:
        raise RulesError(f"{w}: each RSI band needs min < max")
    ema = EmaRsiRules(
        _bool(e, "enabled", w), fast, slow, int(_num(e, "rsi_period", w, 2, 100, integer=True)), (lmin, lmax), (smin, smax),
        int(_num(e, "atr_period", w, 2, 100, integer=True)),
        float(_num(e, "atr_mult", w, 0, 10, lo_open=True)), float(_num(e, "rr", w, 0, 10, lo_open=True)),
        _time(e, "first_entry", w), _time(e, "last_entry", w),
        int(_num(e, "max_trades_per_symbol", w, 1, 10, integer=True)))
    if not ema.first_entry < ema.last_entry <= sched.entry_cutoff:
        raise RulesError(f"{w}: need first_entry < last_entry <= schedule.entry_cutoff")

    fl = _map(top["filters"], "filters", {"volume", "vwap"})
    vol = _map(fl["volume"], "filters.volume", {"enabled", "rvol_min", "rvol_lookback_days",
                                                 "rvol_min_days", "surge_min", "surge_bars"})
    vw = _map(fl["vwap"], "filters.vwap", {"side_filter"})
    vol_on = _bool(vol, "enabled", "filters.volume")
    rvol_min = float(_num(vol, "rvol_min", "filters.volume", 0, 20))
    surge_min = float(_num(vol, "surge_min", "filters.volume", 0, 20))
    lookback = int(_num(vol, "rvol_lookback_days", "filters.volume", 2, 60, integer=True))
    min_days = int(_num(vol, "rvol_min_days", "filters.volume", 1, 60, integer=True))
    if min_days > lookback:
        raise RulesError("filters.volume: rvol_min_days cannot exceed rvol_lookback_days")
    side_on = _bool(vw, "side_filter", "filters.vwap")
    spec = FilterSpec(rvol_min=rvol_min if vol_on and rvol_min > 0 else None,
                      surge_min=surge_min if vol_on and surge_min > 0 else None,
                      vwap_side=side_on, rvol_days=lookback, rvol_min_days=min_days,
                      surge_bars=int(_num(vol, "surge_bars", "filters.volume", 2, 200, integer=True)))
    filters_spec = spec if (spec.rvol_min or spec.surge_min or spec.vwap_side) else None

    oc = _map(top["option_chain"], "option_chain", {
        "enabled", "underlying_for_stocks", "expiry", "strike_window_pct", "pcr_bullish",
        "pcr_bearish", "min_total_oi", "record_snapshots", "veto_against_bias"})
    if oc["expiry"] != "nearest":
        raise RulesError("option_chain.expiry: only 'nearest' is supported")
    bull = float(_num(oc, "pcr_bullish", "option_chain", 0.1, 10, lo_open=False))
    bear = float(_num(oc, "pcr_bearish", "option_chain", 0.1, 10))
    if not bear < bull:
        raise RulesError("option_chain: pcr_bearish must be below pcr_bullish")
    chain = OptionChainRules(
        _bool(oc, "enabled", "option_chain"), _bool(oc, "underlying_for_stocks", "option_chain"),
        oc["expiry"], float(_num(oc, "strike_window_pct", "option_chain", 0, 0.5, lo_open=True)),
        bull, bear, int(_num(oc, "min_total_oi", "option_chain", 0, 10**9, integer=True)),
        _bool(oc, "record_snapshots", "option_chain"), _bool(oc, "veto_against_bias", "option_chain"))
    if chain.veto_against_bias and not chain.enabled:
        raise RulesError("option_chain: veto_against_bias needs option_chain.enabled")
    if chain.enabled and chain.veto_against_bias:
        from dataclasses import replace as _replace
        filters_spec = _replace(filters_spec or FilterSpec(rvol_min=None, vwap_side=False),
                                chain_veto=True)
    filters = FilterRules(filters_spec)

    p = _map(top["premarket"], "premarket", {
        "stage1_candidates", "final_candidates", "min_price", "atr_period",
        "news_lookback_hours", "weights_stage1", "weights_stage2", "gap_saturation",
        "bias_gap_min", "llm"})
    w1 = _map(p["weights_stage1"], "premarket.weights_stage1", {"atr", "news"})
    w2 = _map(p["weights_stage2"], "premarket.weights_stage2", {"atr", "news", "gap"})
    llm = _map(p["llm"], "premarket.llm", {"model", "max_headlines"})
    if not isinstance(llm["model"], str) or not llm["model"]:
        raise RulesError("premarket.llm.model: expected a model id string")
    weights = Weights(
        s1_atr=float(_num(w1, "atr", "premarket.weights_stage1", 0, 1)),
        s1_news=float(_num(w1, "news", "premarket.weights_stage1", 0, 1)),
        s2_atr=float(_num(w2, "atr", "premarket.weights_stage2", 0, 1)),
        s2_news=float(_num(w2, "news", "premarket.weights_stage2", 0, 1)),
        s2_gap=float(_num(w2, "gap", "premarket.weights_stage2", 0, 1)),
        gap_saturation=float(_num(p, "gap_saturation", "premarket", 0, 0.2, lo_open=True)),
        bias_gap_min=float(_num(p, "bias_gap_min", "premarket", 0, 0.1)),
        min_price=float(_num(p, "min_price", "premarket", 0, 1e6)),
    )
    for name, total in (("weights_stage1", w1["atr"] + w1["news"]),
                        ("weights_stage2", w2["atr"] + w2["news"] + w2["gap"])):
        if abs(total - 1.0) > 1e-6:
            raise RulesError(f"premarket.{name}: weights must sum to 1.0 (got {total})")
    pre = PremarketRules(
        int(_num(p, "stage1_candidates", "premarket", 1, 200, integer=True)),
        int(_num(p, "final_candidates", "premarket", 1, 50, integer=True)),
        int(_num(p, "atr_period", "premarket", 2, 60, integer=True)),
        float(_num(p, "news_lookback_hours", "premarket", 1, 72)),
        weights, llm["model"], int(_num(llm, "max_headlines", "premarket.llm", 1, 500, integer=True)))
    if pre.final_n > pre.stage1_n:
        raise RulesError("premarket: final_candidates cannot exceed stage1_candidates")
    if pre.final_n > pos_n * 4:
        raise RulesError("premarket: final_candidates is far above max_open_positions; "
                         "the extra names could never be traded")

    ls = _map(top["live_safety"], "live_safety", {"require_env", "halt_on_position_mismatch"})
    if not isinstance(ls["require_env"], str) or not ls["require_env"]:
        raise RulesError("live_safety.require_env: expected an environment variable name")
    live = LiveSafety(ls["require_env"], _bool(ls, "halt_on_position_mismatch", "live_safety"))

    cfg = Config(costs=costs, risk=RiskConfig(
        starting_capital=starting, risk_per_trade_pct=per_trade, max_daily_loss_pct=daily,
        max_open_positions=pos_n, max_position_notional_pct=pos_cap,
        max_total_notional_pct=total_cap, min_stop_pct=min_stop, max_drawdown_pct=dd_pct,
        max_5day_loss_pct=loss5, max_losing_streak_days=streak,
        entry_cutoff=sched.entry_cutoff, square_off=sched.square_off))
    return Rules(cfg, sched, d["candle_interval"], FeedRules(stale, flat, tick_s), Path(uni) if uni else None, filters, chain, orb, ema, pre, live)


def load_rules(path: Path | str = DEFAULT_RULES) -> Rules:
    try:
        raw = yaml.safe_load(Path(path).read_text())
    except yaml.YAMLError as e:
        raise RulesError(f"{path}: invalid YAML: {e}") from e
    return parse_rules(raw)


# --- persona.md --------------------------------------------------------
def load_persona(path: Path | str = DEFAULT_PERSONA) -> str:
    text = Path(path).read_text().strip()
    if not text:
        raise RulesError(f"{path}: persona file is empty")
    return text
