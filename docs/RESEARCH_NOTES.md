# nse-trader

Agentic intraday trading system for NSE equities. Paper-first; options later.
Orders go through Zerodha's Kite MCP server. Strategy, sizing and risk are
deterministic code; any LLM component is advisory only.

## Layout

```
src/nse_trader/
  config.py          Config/RiskConfig/CostModel dataclasses (built from rules.yaml)
  rules.py           strict loader for rules.yaml and persona.md
  models.py          Instrument, Candle, Signal, Order, Position, Trade
  costs.py           NSE intraday charges + slippage
  risk.py            position sizing and limits, independent of strategies
  engine.py          candle-driven loop (backtest, paper and live share it)
  lock.py            single-instance lock (OS flock: freed even if the process is killed)
  guard.py           multi-day loss brake read from the ledger (drawdown / bad week / losing streak)
  watchdog.py        stale-data guard: block entries, then flatten, when prices stop arriving
  run.py             daily runner: --mode paper | dry | live, --unattended for the scheduler
  market_calendar.py weekends + config/nse_holidays.yaml (third-party list: verify vs NSE)
  journal.py         hash-chained forward-test ledger (runs/ledger.jsonl)
  report.py          cumulative forward record with 95% CIs
  notify.py          macOS / Telegram alerts (best effort)
  schedule.py        writes a launchd plist (paper/dry only; live is refused)
  strategies/        base.py, orb.py, ema_rsi.py, indicators.py (EMA/RSI/ATR), features.py
                     (VWAP, time-of-day RVOL, volume surge), filtered.py (volume/VWAP/chain gate that
                     wraps any strategy), controls.py (random-entry control)
  swing/             daily-bar research: data.py, signals.py, study.py (matched-control, holdout)
  research/          gapfade.py: pre-open gap study (does the biggest gap-up fade? pre-registered)
                     bracket_search.py: pre-registered search for a 70%+ win-rate intraday strategy
  optionchain/       analytics.py (PCR, max pain, OI walls: UNVALIDATED), kite.py (fetch via MCP),
                     recorder.py (saves snapshots for later validation), service.py
  brokers/           base.py (Broker protocol), paper.py (simulated fills)
  kite/              mcp_client.py (MCP session + login), login.py (open link, alert, poll),
                     connect.py (DIRECT Kite Connect REST: warm connection, same tool interface),
                     state.py (atomic crash-recovery file), history.py (resumable multi-year download into data/kite.db),
                     connect_login.py (daily api_key login), ticker.py (WebSocket ticks + pushed
                     order fills), bars.py (ticks -> candles), latency.py (measure your own round trip), broker.py (live orders,
                     reconciliation), feed.py (live candles)
  backtest/          store.py (SQLite candles), yahoo.py (free 5m history), runner.py (+ ATR/gap
                     selector), walkforward.py, metrics.py (bootstrap CIs), __main__.py (CLI)
  premarket/         8:30 agent: agent.py (2-stage pipeline), sources.py + feeds.py (RSS),
                     tagger.py (keyword / Claude), ranker.py (pure scoring),
                     universe.py + universe_nifty50.csv (editable stock list)
config/              rules.yaml (every limit and parameter) and persona.md (the news-tagging
                     agent's character; no numbers). Kept separate on purpose.
runs/                saved watchlists per day (stage1.json, stage2.json): the audit trail
tests/               test_core.py, test_kite_broker.py, test_premarket.py, test_rules.py, test_backtest.py, test_ema_rsi.py, test_features_study.py, test_filtered.py,
                     test_optionchain.py, test_daily.py, test_swing.py, test_connect.py,
                     test_connect_login.py, test_ticker.py, test_history.py, test_gapfade.py, test_bracket_search.py,
                     test_hardening_{lock,guard,watchdog,recovery,main}.py, fakes.py
```

## Run

```
.venv/bin/python -m pytest -q
.venv/bin/python -m nse_trader.run --mode paper --symbols auto      # pre-market agent picks the stocks
.venv/bin/python -m nse_trader.run --mode paper --symbols RELIANCE,INFY,TCS
```

Edit limits in `config/rules.yaml` (unknown keys and unsafe values are rejected on load);
edit the analyst's character in `config/persona.md`. `--tagger claude` uses Claude for news tagging (`pip install -e .[llm]`, set `ANTHROPIC_API_KEY`).

Modes: `paper` simulates fills on live candles; `dry` builds and logs the Kite
orders without sending; `live` sends real orders and needs both
`NSE_TRADER_LIVE=1` and `--confirm-live`.

## Safety hardening (what protects you when things go wrong)

* **One copy at a time** (`lock.py`): a second run refuses to start and says who holds the lock. The lock
  dies with the process, so a crash can never leave a stale lock blocking tomorrow.
* **Multi-day loss guard** (`guard.py`, limits in `rules.yaml` under `risk:`): before any login it reads the
  ledger and refuses to start a day if recorded P&L for that mode shows a drawdown over 10% of capital, a
  5-day loss over 5%, or 5 losing days in a row (or a ledger that fails its integrity check). It is sticky:
  while blocked nothing new is recorded, so it cannot improve on its own. `--override-guard` trades that one
  day anyway and writes the override into the day's record.
* **Stale-data watchdog** (`watchdog.py`, `data:` in `rules.yaml`): no candles for 8 min = no new entries and an
  alert; 15 min = flatten everything and stay out. Data returning while merely stale resumes trading; after a
  flatten it does not. With `--ticks` a silent socket is caught in ~20 s.
* **Crash recovery** (live broker, `kite/state.py`): state is saved atomically before every risky step. On
  restart it reloads, books exits that happened while down, reuses protective orders already placed (never
  places a second stop), and then checks against what Kite really holds: any position it cannot explain is
  flattened and trading halts. A saved `halted` flag survives restarts. If Kite cannot be read, it does not trade.
* **API outage**: 5 failed syncs in a row stops new entries instead of crashing; open positions keep their
  exchange-side stop orders.

Honest limits: recovery finds our orders by their `tag` in `get_orders`, whose real shape has not been seen
with real orders yet (the probe account was empty), so verify it in the dry/1-share steps. If both this machine
and the network are down with positions open, only the exchange-side stops and your broker's MIS auto
square-off protect you. Deleting the ledger resets the guard (the integrity check flags edits, not deletion of
the whole folder).

## Low-latency direct path (orders without the MCP middleman)

The hosted MCP server adds a hop, errors under bursts, and ties login to one connection. For
live trading use Kite Connect directly:

```
# one-time: create an app at developers.kite.trade, set its redirect URL to http://127.0.0.1:5010/
export KITE_API_KEY=...  KITE_API_SECRET=...        # never commit these
.venv/bin/python -m nse_trader.kite.latency          # read-only: measures YOUR round trip
.venv/bin/python -m nse_trader.run --mode paper --connect --symbols auto            # REST data + orders
.venv/bin/python -m nse_trader.run --mode paper --connect --ticks --symbols auto    # + WebSocket ticks
```

What changed versus the MCP path (all in code, all tested against fakes and a local WebSocket
server; none of it verified against the live API without your credentials):

* **Stop and target within a round trip of the fill**, not at the next candle. Previously a fresh
  position could sit unprotected for up to a whole bar. Now the broker watches the entry (pushed
  order update first, 100 ms REST polling as fallback), places the stop first and then the target,
  and records the timings in the ledger (`latency_ms`).
* **One warm HTTPS connection** (cold TLS handshake measured at ~270 ms from this Mac, warm
  request ~110 ms), kept alive while idle.
* **`--ticks`**: candles are built from the WebSocket and emitted within ~0.2 s of the bar
  boundary instead of polling history after a settle delay. Reconnects with backoff and treats a
  silent feed as dead.
* **Wall-clock square-off, before 15:15**: since 2026-08-03 F&O-listed stocks stop CONTINUOUS
  trading at 15:15 and move into a closing auction (secondary sources, not NSE's circular), so
  Kite's 5-minute data now ends with the 15:10 bar and no candle arrives near the close. The
  default square-off is 15:05, and the engine squares off from the clock, not from a candle.
  Check your broker's own MIS auto-square-off time as well.
* **Orders are never blind-retried.** If the network fails mid-order, the order is looked up by its
  tag instead of being sent again, so one signal cannot become two orders.

Honest limits: retail latency is roughly 100-300 ms per call, against microseconds for
professional firms, so this helps patterns that last seconds to minutes, not speed races. Faster
execution does not make signals better: every backtest assumed entry at the next bar's open.
Streaming ticks need a Kite Connect plan that includes them (check current pricing), and API
orders may require a registered static IP under SEBI's retail algo rules (verify the current
circular and Zerodha's requirements before going live).

**Before any real money**, in this order: (1) `--connect --mode paper` for a few days; (2)
`--mode dry`; (3) a single 1-share live order in a cheap stock by hand, checking in the Kite app
that the stop and target appear; (4) live with tiny capital and `NSE_TRADER_LIVE=1 --confirm-live`,
watching the screen. Live cannot be scheduled by design.

## Forward paper trading (the test that matters)

```
.venv/bin/python -m nse_trader.schedule --mode paper --time 08:20   # writes deploy/*.plist
cp deploy/com.nse-trader.daily.plist ~/Library/LaunchAgents/
launchctl load ~/Library/LaunchAgents/com.nse-trader.daily.plist
.venv/bin/python -m nse_trader.report                                # cumulative record
```

Each weekday at 08:20 the job skips weekends/holidays, opens the Kite login link and alerts you
(Kite needs your approval every morning), picks stocks, paper-trades to 15:30, and appends the
day to `runs/ledger.jsonl`. The ledger stores the exact rules text and a hash of the code used,
and chains every day to the last, so editing a past day is detected by `report`. It is
tamper-evident, not tamper-proof: commit or publish the ledger somewhere you cannot rewrite.
The Mac must be awake. Live trading cannot be scheduled by design. Not built: crash recovery of
open positions, which matters for live and not for paper.

## Pre-open gap fade (a user hypothesis, tested on 10 years of real data)

```
.venv/bin/python -m nse_trader.research.gapfade
```

Hypothesis: short the 5 stocks with the biggest pre-open gain at the open, cover at the close (NSE's
opening price IS the pre-open auction price). Pre-registered: two primary tests (short gap-ups, buy
gap-downs), full costs, pass needs t >= 2.24 and >= 70% of years positive. 50 stocks, 2,441 days.

* **Short gap-ups: passes the pre-registered bar, narrowly.** Gross +0.273%/day (t = 10.3), net
  +0.067%/day (t = 2.51), positive in 10 of 11 years, beat 300/300 random same-side picks, and the
  picks lag the average stock by 0.20% intraday. The gross tendency is real.
* **But it is decaying and cost-limited.** Net by period: 2016-18 +0.18%/day (t 3.7); 2019-21 +0.05%;
  2022-24 +0.06%; 2025-26 -0.02%; last year -0.07%. Holdout (last 30%) net +0.02% (t 0.56).
  Break-even round-trip cost is 0.273%; assumed 0.206%. Slippage of 0.10% per side makes it lose.
* **Not market-neutral, no stop.** Worst day -8% (2019-09-20 tax-cut rally), worst 1% of days average
  -5%, because the book is net short. Extreme days are real events, not data errors.
* **Buy gap-downs: fails** (net -0.02%/day, positive in 36% of years).
* **Intraday check on 3 years of real Kite 5-minute bars (743 days, 50 stocks, pre-registered):**
  `python -c "from nse_trader.research.gapfade import intraday_report; print(intraday_report())"`.
  Short the 5 biggest gap-ups at the 09:15 open, exit 15:05: gross +0.228%/day (t 5.7) but net
  +0.022% (t 0.55), only 54% of quarters positive: **fails**. 86% of the move happens in the first
  5 minutes (+0.196% by 09:20) and nothing after 09:30; entering at the 09:20 open earns +0.04% gross
  and LOSES 0.16%/day net (t -4.6). The fade lives in the opening auction price itself. Buying
  gap-downs shows the same shape (+0.158% gross, all in the first 5 minutes) and also fails.
  Cross-check: Yahoo daily data for the same 3 years gives +0.226% gross, matching Kite's +0.228%.
* Unverifiable from history: pre-open indicative price at 09:07 versus the final open, and whether
  MIS shorts can be placed in the pre-open session. Needs a forward test (record both).

## "A strategy with a 70% win rate" (searched properly, none found)

```
.venv/bin/python -m nse_trader.research.bracket_search
```

Win rate is set mostly by payoff geometry, not skill: random entries with a 0.3% target and a 1.5%
stop win 64% of trades and lose 0.22% on average. Pre-registered search: 7 signals x 9 target/stop
geometries = 63 tests, 3 years of real Kite 5-minute bars (50 stocks), 0.206% round-trip costs,
bar = win >= 70% AND net > 0 AND day-clustered t >= 3.16, selected on the first 24 months with the
last 12 held out. **Result: zero candidates.** Win rates up to 76% exist (gap-and-go, 0.3% target /
1.5% stop) but every cell nets about -0.2% per trade, i.e. gross edge is about zero and the cost
decides the outcome. Nothing was taken to the holdout, and the criteria were not loosened.

## Long real history (the data the strategy search needs)

```
.venv/bin/python -u -m nse_trader.kite.history --years 3 --interval 5minute --indices
# resumable: rerun it and it fetches only what is missing; failed windows are retried
.venv/bin/python -m nse_trader.backtest --db data/kite.db run        # same studies, ~10x the data
```

Kite caps each request (5-minute bars: 100 days), so it walks fixed calendar windows, paced for the
3 requests/second limit, and records each finished window so a hole in the middle is retried.
Disk: 3 years x 52 instruments is ~405 MB; keep free space on the drive (a full disk crashed the
quality report once; the store now keeps its temporary sort files in memory).
Keep this database separate from the Yahoo one: the sources differ (Yahoo zero-volume first bar,
Kite's final bar stamped 15:10) and must not be mixed.

## Backtest

```
.venv/bin/pip install -e .[backtest]
.venv/bin/python -m nse_trader.backtest fetch          # ~59 days of 5m bars, Nifty 50 (Yahoo)
.venv/bin/python -m nse_trader.backtest run            # ORB vs random-entry control + stress tests
.venv/bin/python -m nse_trader.backtest walkforward    # pick params on train, score on unseen test
.venv/bin/python -m nse_trader.backtest study          # event study of 9 pre-registered signals
```

First result (2026-10-26, 49 stocks, ~44 traded days, costs and slippage included): plain
5-minute ORB has **no demonstrable edge**. Gross P&L is about zero, costs turn it negative,
it beat only 19 of 30 random-entry runs, and walk-forward out-of-sample was slightly negative.
The ATR+gap stock selector helped relative to trading all stocks, but not significantly.
EMA/RSI (9/21 EMA cross, RSI 50-70 long / 30-50 short, 2x ATR stop, 2R target; same data,
costs and selector): also **no edge**. Net -Rs 12,830 with the selector (277 trades), gross -Rs 5,337,
zero-cost run +Rs 994 (CI spans zero), beat only 12/30 random-entry runs, walk-forward
out-of-sample -Rs 5,518 (95% CI of avg/trade entirely below zero). Costs ~Rs 25-27 per trade
are the common killer. Two strategies tested so far: discount any later "positive" result for
multiple testing.

Volume/VWAP round (hypotheses and thresholds fixed BEFORE seeing results; ideas from open-source
repos HRaj07/algo-intraday and Gaurav-UwU/intraday-playbook, code written from scratch because most
have no licence):
* Event study (`study`, 16 primary tests, day-clustered t, every month must be positive): **0 pass**.
  The best raw gross move after any signal is +0.04%; a round trip costs 0.206%. Volume
  confirmation nudged raw drift up (EMA cross 0.001% -> +RVOL 0.018% -> +VWAP side 0.021% over
  8 bars; gross t=1.98, short of the 3.0 needed) but it is ~10x too small to pay costs.
* Strategy level: the volume/VWAP gate cut EMA/RSI from -Rs 12,830 (277 trades) to -Rs 343
  (97 trades), beat 20/20 gated random controls, and walk-forward out-of-sample was -Rs 42 (46 trades,
  95% CI per trade [-61, +57]) versus -Rs 5,518 ungated. Gross +Rs 29/trade, costs ~Rs 30/trade:
  breakeven, not profit. The gate did nothing for ORB (-Rs 6,942, 11/20).
* Option chain: analytics + recorder built, but NO historical chain data exists to validate
  them. They only record and display; `veto_against_bias` is off. Validate after months of snapshots.
* Independent corroboration: HRaj07's repo reports its VWAP-reversion and VWAP/volume-momentum
  versions lost money on 189k bars / 210 stocks, with edge ~ costs and month-to-month sign flips.

Data caveats: Yahoo only (about 60 days), current Nifty 50 members (survivorship), TATAMOTORS
returns no data (stale symbol after the demerger), last bar is usually 15:15 so end-of-day exits
use the last bar's close, and news cannot be backtested (no point-in-time archive).

## Swing (daily-bar) research

```
.venv/bin/python -m nse_trader.swing fetch --years 10
.venv/bin/python -m nse_trader.swing study
```

Four textbook rules, parameters fixed in advance and never tuned: SMA200 trend, RSI(2) pullback in an
uptrend, Donchian 55/20 breakout, monthly top-10 momentum. 50 stocks, 10 years, delivery costs
~0.32% round trip. Every trade is compared with the average of all other stocks over exactly the
same dates, so market direction cancels. Last 30% of the calendar (from 2023-11-16) is an untouched
holdout, month-clustered t >= 2.5 required.

Result (run once): **0 of 4 pass.** All four earn less than the average stock over the same windows,
in development and in the holdout (excess -0.23% to -1.69% per trade after costs; trend following
is significantly negative in the holdout, t = -3.5). Caveats: universe is today's large caps
(survivorship lifts strategy and benchmark alike), and costs are from memory.

## Status

- Tested against a fake Kite server only. Real response shapes (order ids,
  statuses, historical data, instrument search) are still unverified.
- Pre-market agent: news feeds verified live; Kite-side calls (daily history,
  get_quotes pre-open fields) unverified until a logged-in run. The keyword tagger is
  crude (matches "ITC Hotels" to ITC, multi-stock listicles to every stock); use
  `--tagger claude` for real runs. `bias` is a hint and is not yet used by strategies.
- Universe file is Nifty 50 from memory; verify symbols against the current index.
- Not built yet: more strategies, walk-forward backtest runner, evaluation dashboard.
