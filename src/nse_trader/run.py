"""Daily runner.

  python -m nse_trader.run --mode paper --symbols auto            # pre-market agent picks
  python -m nse_trader.run --mode paper --symbols RELIANCE,INFY,TCS
  python -m nse_trader.run --mode dry   --symbols auto            # logs the orders it WOULD send
  NSE_TRADER_LIVE=1 python -m nse_trader.run --mode live --confirm-live --symbols auto

paper: live candles from Kite MCP, simulated fills (PaperBroker). No orders sent.
dry:   same, but intended Kite orders are built and logged. No orders sent.
live:  real orders through Kite MCP. Needs the env var named in rules.yaml
       (live_safety.require_env) set to 1 AND --confirm-live.

Limits and parameters come from config/rules.yaml; the news-tagging agent's
character comes from config/persona.md. Weekends and NSE holidays (config/nse_holidays.yaml)
are skipped. Every completed day is appended to the hash-chained ledger in runs/; see
journal.py and `python -m nse_trader.report`. --unattended is for the scheduler: it opens the
Kite login link in the browser and alerts you instead of waiting at a prompt.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import date, datetime, time as dtime
from pathlib import Path
from typing import Callable

from .brokers.paper import PaperBroker
from .engine import Engine
from .guard import evaluate as evaluate_guard
from .journal import LedgerError, record_day
from .kite.broker import KiteMcpBroker
from .kite.feed import KiteCandleFeed
from .kite.bars import TickCandleFeed
from .kite.connect_login import LoginFailed, connect_tools
from .kite.ticker import KiteTicker
from .kite.login import LoginTimeout, wait_for_login
from .kite.mcp_client import McpSession, kite_login
from .lock import DEFAULT as DEFAULT_LOCK, AlreadyRunning, InstanceLock
from .market_calendar import load_calendar
from .models import Trade
from .watchdog import FLATTEN, OK, STALE, FeedWatchdog, Status
from .notify import Notifier
from .optionchain.service import attach_views
from .premarket.agent import PreMarketAgent
from .premarket.feeds import default_sources
from .premarket.tagger import ClaudeTagger, KeywordTagger
from .premarket.universe import DEFAULT as DEFAULT_UNIVERSE
from .premarket.universe import load_universe
from .rules import DEFAULT_PERSONA, DEFAULT_RULES, Rules, RulesError, load_persona, load_rules
from .strategies.filtered import FilteredStrategy

DEFAULT_URL = "https://mcp.kite.trade/mcp"
NO_DATA_CHECK = dtime(9, 50)  # if no candle has arrived by now, the market is not trading


def today_at(t, base: datetime | None = None) -> datetime:
    return (base or datetime.now()).replace(hour=t.hour, minute=t.minute, second=0, microsecond=0)


@dataclass
class RunOptions:
    mode: str = "paper"
    symbols: str = "auto"
    tagger: str = "keyword"
    runs_dir: str = "runs"
    persona: str | None = None
    ticker: object | None = None  # a started KiteTicker: live ticks + pushed order fills
    state_dir: Path | None = None  # where the live broker saves its crash-recovery state


@dataclass
class DayResult:
    symbols: list[str]
    trades: list[Trade]
    events: list[str] = field(default_factory=list)
    forced_closes: int = 0
    candles_seen: int = 0
    latency: list = field(default_factory=list)  # per-trade order timings in ms (live brokers)


def should_run(today: date, ignore_calendar: bool = False, calendar=None) -> tuple[bool, str]:
    if ignore_calendar:
        return True, "calendar check skipped"
    status, why = (calendar or load_calendar()).status(today)
    if status in ("weekend", "holiday"):
        return False, f"market closed today ({status}: {why})"
    if status == "unknown":
        return True, f"WARNING: {why}; assuming the market is open"
    return True, "market day"


def run_day(tools, rules: Rules, opts: RunOptions, notifier: Notifier, *,
            feed: KiteCandleFeed | None = None, now: Callable[[], datetime] = datetime.now,
            sleep: Callable[[float], None] = time.sleep,
            pick: Callable = None) -> DayResult:
    """One trading day: choose stocks, trade candle by candle until the close."""
    cfg = rules.config
    chain_bias: dict[str, str] = {}
    if opts.symbols.lower() == "auto":
        symbols, chain_bias = (pick or pick_symbols)(tools, opts, rules, opts.persona)
    else:
        symbols = [s.strip().upper() for s in opts.symbols.split(",") if s.strip()]

    broker = (PaperBroker(cfg) if opts.mode == "paper"
              else KiteMcpBroker(tools, cfg, live=opts.mode == "live",
                                 require_env=rules.live_safety.require_env,
                                 halt_on_mismatch=rules.live_safety.halt_on_position_mismatch,
                                 order_updates=opts.ticker.orders if opts.ticker is not None else None,
                                 state_path=(opts.state_dir / "live_state.json") if opts.state_dir else None))
    if opts.mode == "live":  # rebuild after a restart BEFORE doing anything else; flattens what it cannot explain
        for note in broker.recover(now().date()):
            notifier.notify("Start-up recovery", note)
    engine = Engine(cfg, rules.strategies(), broker=broker)
    for strat in engine.strategies:
        if isinstance(strat, FilteredStrategy):
            strat.chain_bias = chain_bias
    if feed is None:
        feed = (TickCandleFeed(tools, symbols, opts.ticker, interval=rules.candle_interval)
                if opts.ticker is not None else KiteCandleFeed(tools, symbols, interval=rules.candle_interval))

    warm_up = getattr(tools, "warm_if_idle", None)  # direct path only: avoids a cold TLS handshake mid-trade
    fw = rules.feed
    watchdog = FeedWatchdog(stale_after_s=fw.stale_after_s, flatten_after_s=fw.flatten_after_s,
                            tick_stale_s=fw.tick_stale_s, ticker=opts.ticker,
                            session=(dtime(9, 20), cfg.risk.square_off))
    feed_events: list[str] = []

    def on_feed(st: Status) -> None:
        """Act ONLY when the watchdog's state changes."""
        if not st.changed:
            return
        if st.state == STALE:
            engine.entries_blocked = True
            msg = f"Data feed stale ({st.reason}): no new entries until it resumes"
            notifier.notify("Data feed stale", msg)
        elif st.state == FLATTEN:
            engine.entries_blocked = True
            engine.halt("data feed lost")
            msg = f"Data feed lost ({st.reason}): positions flattened, no more trading today"
            notifier.notify("Data feed lost", msg)
        else:
            engine.entries_blocked = False
            msg = "Data feed recovered: trading resumed"
            notifier.notify("Data feed recovered", msg)
        feed_events.append(msg)

    def on_tick(now_):
        engine.tick(now_)
        on_feed(watchdog.check(now_))
        if warm_up is not None:
            warm_up()

    warm = feed.poll()
    engine.warmup(warm)  # catch up on today's candles without trading
    seen = len(warm)
    if warm:
        watchdog.candle(now())
    base = now()
    for candle in feed.stream(until=today_at(NO_DATA_CHECK, base), on_tick=on_tick):
        on_feed(watchdog.candle(now()))
        engine._step(candle)
        seen += 1
    if seen == 0:
        notifier.notify("No market data", f"No candles by {NO_DATA_CHECK:%H:%M}: market appears closed. "
                                          "Nothing was traded or recorded.")
        return DayResult(symbols, [], ["no candles by 09:50"], 0, 0)
    halted_before = False
    for candle in feed.stream(until=today_at(rules.schedule.market_close, base), on_tick=on_tick):
        on_feed(watchdog.candle(now()))
        engine._step(candle)
        seen += 1
        if getattr(broker, "halted", False) and not halted_before:
            halted_before = True
            notifier.notify("Trading halted", "; ".join(getattr(broker, "events", [])[-2:]) or "broker halted")
    engine.settle()
    return DayResult(symbols, list(broker.trades), list(getattr(broker, "events", [])) + feed_events,
                     engine.forced_closes, seen, list(getattr(broker, "latency", [])))


def open_tools(args, notifier: Notifier):
    """A logged-in tool client: direct Kite Connect (--connect) or the hosted MCP server."""
    if args.connect:
        return connect_tools(os.environ, notifier)
    session = McpSession(url=args.url)
    try:
        if args.unattended:
            wait_for_login(session, notifier, timeout_min=args.login_timeout_min)
        else:
            kite_login(session)
    except Exception:
        session.close()
        raise
    return session


def print_summary(res: DayResult) -> None:
    net = sum(t.net_pnl for t in res.trades)
    print(f"\n{len(res.trades)} trades, net P&L after estimated costs: Rs {net:,.2f}")
    for t in res.trades:
        print(f"  {t.symbol} {t.side.value} {t.qty} {t.entry_price:.2f}->{t.exit_price:.2f} "
              f"{t.exit_reason} net {t.net_pnl:,.2f}")
    for e in res.events:
        print("  EVENT:", e)


def main(argv: list[str] | None = None, opener=None) -> int:
    ap = argparse.ArgumentParser(prog="nse_trader.run")
    ap.add_argument("--mode", choices=["paper", "dry", "live"], default="paper")
    ap.add_argument("--symbols", default="auto",
                    help="comma-separated NSE tradingsymbols, or 'auto' for the pre-market agent")
    ap.add_argument("--rules", default=str(DEFAULT_RULES), help="limits and parameters (YAML)")
    ap.add_argument("--persona", default=str(DEFAULT_PERSONA),
                    help="news-tagging agent's character (Markdown); used with --tagger claude")
    ap.add_argument("--tagger", choices=["keyword", "claude"], default="keyword",
                    help="news tagger for --symbols auto (claude needs ANTHROPIC_API_KEY)")
    ap.add_argument("--runs-dir", default="runs", help="watchlists, chain snapshots, journal")
    ap.add_argument("--url", default=DEFAULT_URL, help="Kite MCP endpoint")
    ap.add_argument("--connect", action="store_true",
                    help="use the direct Kite Connect API (lower latency) instead of the hosted MCP "
                         "server; needs KITE_API_KEY and KITE_API_SECRET")
    ap.add_argument("--ticks", action="store_true",
                    help="build candles from the live WebSocket tick stream and use pushed order fills "
                         "(needs --connect and a Kite Connect plan that includes streaming)")
    ap.add_argument("--unattended", action="store_true",
                    help="scheduler mode: open the login link, alert, poll for approval")
    ap.add_argument("--login-timeout-min", type=float, default=30.0)
    ap.add_argument("--ignore-calendar", action="store_true")
    ap.add_argument("--no-journal", action="store_true", help="do not record this run in the ledger")
    ap.add_argument("--confirm-live", action="store_true")
    ap.add_argument("--override-guard", action="store_true",
                    help="trade today even though the multi-day loss guard has tripped (recorded in the ledger)")
    ap.add_argument("--lock-file", default=str(DEFAULT_LOCK), help="single-instance lock")
    ap.add_argument("--state-dir", default=str(Path.home() / ".nse_trader"),
                    help="crash-recovery state for the live broker")
    args = ap.parse_args(argv)

    if args.mode == "live" and not args.confirm_live:
        ap.error("--mode live also requires --confirm-live")
    if args.ticks and not args.connect:
        ap.error("--ticks needs --connect (the WebSocket uses your Kite Connect login)")
    if args.mode == "live" and args.unattended:
        ap.error("live trading cannot run unattended")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    try:
        rules = load_rules(args.rules)
        rules_text = Path(args.rules).read_text()
        persona = load_persona(args.persona) if args.tagger == "claude" else None
    except (RulesError, OSError) as e:
        ap.error(str(e))
    notifier = Notifier()
    today = datetime.now().date()

    ok, why = should_run(today, args.ignore_calendar)
    print(f"{today}: {why}")
    if not ok:
        return 0
    try:  # one copy at a time: two instances would both place orders
        lock = InstanceLock(args.lock_file, label=f"{args.mode} started {datetime.now():%H:%M}").acquire()
    except AlreadyRunning as e:
        notifier.notify("Not started: already running", str(e))
        return 4
    try:
        return _run_locked(args, rules, rules_text, persona, notifier, today, opener or open_tools)
    finally:
        lock.release()


def _run_locked(args, rules: Rules, rules_text: str, persona, notifier: Notifier, today, opener) -> int:
    cfg = rules.config
    guard = evaluate_guard(args.runs_dir, args.mode, cfg.risk)
    override: list[str] = []
    if not guard.ok:
        why_blocked = "; ".join(guard.reasons)
        if not args.override_guard:
            notifier.notify("Trading guard tripped: not trading", why_blocked + ". Review, then pass "
                            "--override-guard to trade anyway.")
            return 3
        override = guard.reasons
        notifier.notify("Trading guard OVERRIDDEN", why_blocked)
    print(f"Rules: {args.rules} | capital Rs {cfg.risk.starting_capital:,.0f}, "
          f"risk/trade {cfg.risk.risk_per_trade_pct:.2%}, daily loss limit "
          f"{cfg.risk.max_daily_loss_pct:.2%}, max {cfg.risk.max_open_positions} positions")

    try:
        session = opener(args, notifier)
    except (LoginTimeout, LoginFailed) as e:
        notifier.notify("Kite login failed", str(e))
        return 1
    ticker = None
    try:
        if args.ticks:
            ticker = KiteTicker(*session.credentials())
            ticker.start()
            if not ticker.connected.wait(15):
                notifier.notify("Tick feed unavailable", "WebSocket did not connect in 15 s; "
                                "check that your Kite Connect plan includes streaming.")
                return 1
        opts = RunOptions(args.mode, args.symbols, args.tagger, args.runs_dir, persona, ticker,
                          Path(args.state_dir))
        try:
            res = run_day(session, rules, opts, notifier)
        except Exception as e:  # noqa: BLE001 - alert first, then let it propagate
            notifier.notify("nse-trader crashed", f"{type(e).__name__}: {e}. Check open positions manually.")
            raise
        print_summary(res)
        if res.candles_seen and not args.no_journal:
            try:
                record_day(args.runs_dir, today, mode=args.mode, symbols=res.symbols,
                           trades=res.trades, rules_text=rules_text, persona_text=persona,
                           events=res.events, forced_closes=res.forced_closes,
                           extra={"latency_ms": res.latency, "guard_override": override})
            except LedgerError as e:
                notifier.notify("Journal not written", str(e))
                return 1
        net = sum(t.net_pnl for t in res.trades)
        notifier.notify("Day finished", f"{len(res.trades)} trades, net Rs {net:,.0f} ({args.mode})")
    finally:
        if ticker is not None:
            ticker.stop()
        session.close()
    return 0


def pick_symbols(session, args, rules: Rules, persona: str | None = None) -> tuple[list[str], dict[str, str]]:
    """Stage 1 now (ideally at the stage-1 time), stage 2 once the pre-open price forms."""
    pm = rules.premarket
    tagger = (ClaudeTagger(model=pm.llm_model, max_items=pm.llm_max_headlines, persona=persona)
              if args.tagger == "claude" else KeywordTagger())
    universe = load_universe(rules.universe_file or DEFAULT_UNIVERSE)
    agent = PreMarketAgent(session, universe, default_sources(), tagger,
                           out_dir=Path(args.runs_dir), weights=pm.weights,
                           stage1_n=pm.stage1_n, final_n=pm.final_n,
                           atr_period=pm.atr_period, news_lookback_hours=pm.news_lookback_hours)
    wl = agent.stage1()
    print(f"Stage 1: {len(wl.candidates)} candidates from {wl.news_count} headlines")
    wait = (today_at(rules.schedule.premarket_stage2) - datetime.now()).total_seconds()
    if wait > 0:
        print(f"Waiting {wait / 60:.0f} min for the pre-open price "
              f"({rules.schedule.premarket_stage2:%H:%M})...")
        time.sleep(wait)
    final = agent.stage2(wl)
    chain_bias: dict[str, str] = {}
    if rules.option_chain.enabled:
        chain_bias = attach_views(session, final.candidates, rules.option_chain,
                                  datetime.now().date(), Path(args.runs_dir))
    for c in final.candidates:
        print(f"  {c.symbol:<11} score {c.score:.2f} bias {c.bias:<7} " + "; ".join(c.reasons))
    if not final.candidates:
        raise SystemExit("pre-market agent produced no candidates; refusing to trade blind")
    return final.symbols, chain_bias


if __name__ == "__main__":
    sys.exit(main())
