# nse-trader

**A paper-first, risk-gated intraday trading system for NSE equities, built to find out honestly whether a strategy has an edge before any real money is at risk.**

Orders go through Zerodha Kite (MCP server or direct Kite Connect). Strategy, position sizing and risk are deterministic code. Any LLM component (news tagging) is advisory only and can never place or size a trade.

> **Status: research / paper trading. No strategy tested so far has demonstrated a profitable edge after costs.** See [Performance](#performance) for the numbers. This is not financial advice and it is not a money-making bot.

---

## Performance

Short version: **gross (before-cost) results hover around zero, and trading costs of roughly 0.2% per round trip turn them negative.** The project's value so far is a rigorous test harness that rejects strategies that look good by luck.

All results below use real data, include brokerage, STT, exchange fees, GST, stamp duty and 0.05% slippage per side (about 0.206% round trip), and were **pre-registered**: thresholds were fixed before looking at results.

### Intraday strategies (5-minute bars, Nifty 50 universe, ~44 trading days from Yahoo)

| Strategy | Trades | Net P&L | Gross P&L | vs. random entry | Walk-forward out-of-sample | Verdict |
|---|---|---|---|---|---|---|
| Opening Range Breakout (ORB) | n/a | negative | ~0 | beat 19 of 30 random runs | slightly negative | **No edge** |
| EMA 9/21 cross + RSI | 277 | **-Rs 12,830** | -Rs 5,337 | beat 12 of 30 | **-Rs 5,518** (95% CI entirely below 0) | **No edge** |
| EMA/RSI + volume/VWAP gate | 97 | **-Rs 343** | about +Rs 29/trade | beat 20 of 20 gated random runs | -Rs 42 (46 trades, CI per trade -61 to +57) | **Breakeven, not profit** |
| ORB + volume/VWAP gate | n/a | -Rs 6,942 | n/a | beat 11 of 20 | n/a | **No edge** |

The volume/VWAP gate is the best result so far: it cut EMA/RSI losses from -Rs 12,830 to -Rs 343 by filtering out low-quality signals. Gross profit per trade (~Rs 29) is almost exactly cancelled by costs (~Rs 30 per trade).

### Event study: 9 pre-registered signals, 16 primary tests

**0 of 16 pass** (needs day-clustered t >= 3.0 and every month positive). The best raw move after any signal is +0.04%, while a round trip costs 0.206%.

### Pre-open gap fade (10 years daily data, 50 stocks, 2,441 days)

Short the 5 biggest gap-ups at the open, cover at the close.

| Measure | Result |
|---|---|
| Gross | +0.273% per day (t = 10.3), a real tendency |
| Net of costs | **+0.067% per day** (t = 2.51), positive in 10 of 11 years |
| Recent years | decaying: 2016-18 +0.18%, 2019-21 +0.05%, 2022-24 +0.06%, 2025-26 **-0.02%** |
| Last-30% holdout | +0.02% (t = 0.56), not significant |
| Intraday check (3 years of real Kite 5-min bars) | net **+0.022%** (t = 0.55), **fails** |
| Break-even cost | 0.273% round trip, versus 0.206% assumed. With 0.10% slippage per side it loses |
| Tail risk | worst day -8%, no stop, book is net short |

It passes the pre-registered bar only on long daily history and fails on the intraday data you could actually trade. 86% of the move happens in the first 5 minutes, inside the opening auction price.

### The "70% win rate" search

63 tests (7 signals x 9 target/stop shapes), 3 years of Kite 5-minute bars, with a 12-month holdout. Win rates up to 76% exist, but every one nets about **-0.2% per trade**. **Zero candidates passed.** A high win rate came from payoff geometry (small target, wide stop), not skill: random entries with a 0.3% target and 1.5% stop already win 64% of the time and still lose money.

### Swing (daily bars, 10 years, 50 stocks)

SMA200 trend, RSI(2) pullback, Donchian 55/20 breakout, monthly top-10 momentum. **0 of 4 pass.** All underperform the average stock over the same windows, and trend following is significantly negative in the holdout (t = -3.5).

### What this means

* There is **no win rate or return figure to advertise**, and this README will not invent one.
* Costs (about Rs 25-30 per trade at this account size) are the main killer. The raw signals carry roughly +0.02% to +0.04% of edge against 0.206% of cost.
* The next steps are forward paper trading (the only test that matters) and strategies with a larger edge per trade, not tuning the existing ones.

---

## What is used to produce those numbers

### Strategies and signals

* **Opening Range Breakout** (`strategies/orb.py`): first 3 five-minute candles define the range, 2R target. Disabled by default.
* **EMA/RSI** (`strategies/ema_rsi.py`): 9/21 EMA cross, RSI 50-70 for longs and 30-50 for shorts, 2x ATR(14) stop, 2R target, entries 09:45-13:30, max 2 trades per symbol per day. Enabled by default.
* **Volume/VWAP gate** (`strategies/filtered.py`, `features.py`): signal-bar volume at least 1.5x the same bar's 10-day average (time-of-day RVOL), longs only above VWAP and shorts only below. Wraps any strategy.
* **Random-entry control** (`strategies/controls.py`): same exits and costs with random entries, used to check whether a strategy beats chance.
* **Pre-market agent** (`premarket/`): picks 8 stocks per day from the Nifty 50 using ATR volatility (weight 0.6), news (0.4), and after the pre-open price forms, gap size (0.40 / ATR 0.35 / news 0.25). News tagging is keyword-based or Claude (`claude-haiku-5-5`).
* **Option-chain analytics** (`optionchain/`): PCR, max pain, OI walls. **Unvalidated**: it records snapshots for later study and does not affect trades.

### Statistical rigor

* Pre-registered hypotheses and thresholds, fixed before seeing results
* Bootstrap 95% confidence intervals, day-clustered t-statistics
* Walk-forward testing (pick parameters on train, score on unseen test) and untouched holdouts
* Matched random-entry controls and matched same-date benchmarks
* Multiple-testing discipline: later "positive" results are discounted for the number of tests already run

### Data

* Yahoo Finance 5-minute bars (about 60 days), used for quick backtests
* Kite historical data: 3 years of 5-minute bars for 52 instruments (about 405 MB in SQLite), resumable download
* 10 years of daily bars for the swing and gap studies
* Known caveats: current Nifty 50 members only (survivorship bias), news cannot be backtested, and Yahoo and Kite data are kept in separate databases

### Cost model (`costs.py`, `config/rules.yaml`)

Brokerage 0.03% (cap Rs 20), STT 0.025% on sell, exchange charges 0.00297%, SEBI 0.0001%, stamp duty 0.003% on buy, GST 18%, plus 0.05% slippage per side. Verify these against your broker's calculator.

---

## Safety design

| Protection | What it does |
|---|---|
| Paper-first modes | `paper` simulates fills, `dry` builds orders without sending them, `live` needs `NSE_TRADER_LIVE=1` **and** `--confirm-live`, and cannot be scheduled |
| Per-trade risk | 1% of capital max loss per trade, 30% max single position, 100% max gross exposure, 5 open positions max |
| Daily loss limit | 3% daily loss halts trading and squares off |
| Multi-day guard (`guard.py`) | Refuses to start a day after a 10% drawdown, a 5% five-day loss, or 5 losing days in a row |
| Stale-data watchdog | No candles for 8 min blocks entries, 15 min flattens everything |
| Crash recovery | State saved atomically, restart reconciles against Kite, and unexplained positions are flattened |
| Single instance lock | OS-level `flock`, freed even if the process is killed |
| No blind order retries | A failed network call looks the order up by tag instead of resending |
| Square-off at 15:05 | Done from the wall clock, before the 15:15 end of continuous trading |
| Tamper-evident ledger | Hash-chained daily record that stores the exact rules and code hash used |

---

## Quick start

```bash
git clone https://github.com/harikrishna-au/nse-trader.git
cd nse-trader
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[backtest,llm]"

pytest -q                                   # 400 tests

# Backtests
python -m nse_trader.backtest fetch         # ~59 days of 5-minute bars (Yahoo)
python -m nse_trader.backtest run           # strategy vs. random-entry control
python -m nse_trader.backtest walkforward   # out-of-sample scoring
python -m nse_trader.backtest study         # event study of pre-registered signals

# Paper trading
python -m nse_trader.run --mode paper --symbols auto
python -m nse_trader.run --mode paper --symbols RELIANCE,INFY,TCS
python -m nse_trader.report                 # cumulative forward record with 95% CIs
```

Every limit and parameter lives in `config/rules.yaml`. Unknown keys and unsafe values are rejected on load.

### Direct Kite Connect (lower latency)

```bash
export KITE_API_KEY=...  KITE_API_SECRET=...     # never commit these
python -m nse_trader.kite.latency                # read-only round-trip measurement
python -m nse_trader.run --mode paper --connect --ticks --symbols auto
```

### Daily forward test on macOS

```bash
python -m nse_trader.schedule --mode paper --time 08:20
cp deploy/com.nse-trader.daily.plist ~/Library/LaunchAgents/
launchctl load ~/Library/LaunchAgents/com.nse-trader.daily.plist
```

### Before any real money

1. `--connect --mode paper` for several days
2. `--mode dry`
3. One 1-share live order placed by hand, checking the stop and target appear in the Kite app
4. Live with tiny capital, watching the screen

---

## Architecture

```
config/rules.yaml  ->  premarket agent (news + ATR + gap)  ->  strategies (+ volume/VWAP gate)
                                                                  |
                           risk.py (sizing, limits)  <-  engine.py (same loop for backtest, paper, live)
                                                                  |
                      brokers/paper.py | kite/broker.py  ->  journal.py (hash-chained ledger)
```

| Path | Purpose |
|---|---|
| `src/nse_trader/engine.py` | Candle-driven loop shared by backtest, paper and live |
| `src/nse_trader/strategies/` | ORB, EMA/RSI, filters, indicators, random control |
| `src/nse_trader/premarket/` | 8:30 news and volatility stock picker |
| `src/nse_trader/backtest/` | Store, runner, walk-forward, metrics, bootstrap CIs |
| `src/nse_trader/research/` | Gap-fade and bracket-search studies |
| `src/nse_trader/swing/` | Daily-bar research |
| `src/nse_trader/kite/` | MCP client, direct Connect, ticks, history, recovery state |
| `docs/RESEARCH_NOTES.md` | Full engineering notes and every study in detail |

---

## Known limitations

* Tested against a fake Kite server. Real response shapes for orders and statuses are not yet verified with live orders.
* Backtest history is short (about 60 days on the Yahoo path) and survivorship-biased.
* Option-chain analytics cannot be validated yet (no historical chain data).
* The holiday calendar is a third-party list. Verify it against NSE.
* SEBI retail algo rules (static IP, registration) may apply to API orders. Check the current circular and Zerodha's requirements.
* Retail latency is roughly 100-300 ms per call. Faster execution does not create a better signal.

## Disclaimer

For research and education. Trading involves substantial risk of loss. Nothing here is investment advice, and past or backtested results do not guarantee future performance.
