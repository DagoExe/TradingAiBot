# regime-trader

**HMM Volatility-Regime Algorithmic Trading System**

---

## Philosophy

Most retail algorithmic trading systems try to predict price direction.
This system does not.

**regime-trader** is built on a single empirical observation: the market
alternates between distinct *volatility environments*, and the correct
portfolio response depends on which environment you are in — not on which
way prices will move next.

A Hidden Markov Model (HMM) detects these environments from a rolling
window of 10 technical features (returns, realised volatility, volume,
momentum, mean-reversion). It classifies each bar as belonging to a
LOW, MID, or HIGH volatility regime. Strategy rules then translate that
classification into portfolio allocation and leverage:

- **LOW volatility** — calm markets trend upward ~70 % of the time.
  Be fully invested at 95 % equity with 1.25× leverage.
- **MID volatility** — stay invested if the trend is intact (price >
  EMA50), reduce to 60 % when it breaks. No leverage.
- **HIGH volatility** — V-shaped recoveries wipe out short gains instantly.
  Stay LONG at 60 % allocation. Never short. No leverage.

The HMM is *not* a crystal ball. It will be 2-3 bars late detecting a
regime change, and it will occasionally flicker between states. The
stability filter, flicker detection, and circuit breakers are designed
to handle these imperfections gracefully without catastrophic losses.

**ALWAYS LONG, NEVER SHORT.** Shorting destroys compounded returns because
the market has long-term upward drift. The correct response to high
volatility is *reducing allocation*, not reversing direction.

---

## Architecture

```
OHLCV bars (Alpaca REST / WebSocket)
         │
         ▼
  FeatureEngineer          14 features: log_ret_1/5/20, realized_vol_20,
  data/feature_engineering.py   vol_ratio, vol_norm, adx_14, rsi_14_zscore,
         │                  dist_sma200, roc_10/20, atr_norm_14, sma50_slope
         │                  All features are CAUSAL — no future data used.
         ▼
    HMMEngine              Forward algorithm (NOT Viterbi).
    core/hmm_engine.py     P(state_t | obs_{0:t}) — strictly causal.
         │                 BIC model selection (n=3..7 states).
         │                 Stability filter: 3-bar confirmation.
         │                 Flicker detection: count in 20-bar window.
         ▼
  VolRegime: LOW | MID | HIGH
         │
         ▼
  StrategyOrchestrator     Maps regime_id → LowVolBull / MidVolCautious /
  core/regime_strategies.py   HighVolDefensive based on volatility RANK
         │                 (independent of return-based label).
         │                 Uncertainty mode: halves size when flickering
         │                 or posterior probability < min_confidence (0.55).
         │
         │   (core/signal_generator.py is an OPTIONAL portfolio-level
         │    wrapper with a 200-bar trend filter — NOT part of the
         │    live loop, which validates per-symbol signals directly.)
         ▼
  RiskManager              10-step validation pipeline:
  core/risk_manager.py     1. Lock file / HALT_ALL
                           2. Circuit breaker level
                           3. Daily trade limit
                           4. Stop-loss present
                           5. Position sizing (1% risk rule)
                           6. Gap-risk overnight cap
                           7. Leverage rules (7 in priority order)
                           8. Portfolio exposure limits
                           9. Correlation check (0.85 / 0.70 thresholds)
                          10. Order validation (buying power, spread, dedup)
         │
         ▼
  OrderExecutor            LIMIT ±0.1% from mid, 30-s cancel timer.
  broker/order_executor.py Bracket orders (OTO / BRACKET).
         │                 Stop tightening only (never widens).
         │                 UUID trade_id links signal → fill.
         ▼
  PositionTracker          Live position state, regime tracking, fill events.
  broker/position_tracker.py Syncs with Alpaca REST on startup and on fills.
         │
         ▼
  Dashboard + Alerts       Rich 6-panel terminal dashboard (5-s refresh).
  monitoring/              SMTP email + Slack/Discord webhook.
                           Rate-limited: 1 alert per event type per 15 min.
         │
         ▼
  state_snapshot.json      Atomic writes every 5 bars: session state, the
  state_bars.json          OHLC buffers, and one appended line in the
  logs/state_history.jsonl 30-day equity log.  Every realised fill also
  logs/trade_log.jsonl     appends one line to the trade log.
         │
         ▼
  Web dashboard            SEPARATE process (`--web-dashboard`) that only
  monitoring/web_dashboard.py READS those files — the trading loop and
                           the web server can each die without the other.
```

### File map

```
regime-trader/
├── config/
│   ├── settings.yaml          — all tunable parameters
│   ├── settings_small.yaml    — profile for a few hundred dollars
│   ├── settings_aggressive.yaml — the same account with more market risk
│   ├── event_calendar.yaml    — FOMC / CPI / payroll dates, kept by hand
│   ├── variants/              — the settings files of the measured studies
│   └── credentials.yaml.example
├── core/
│   ├── hmm_engine.py          — HMM fit, forward algorithm, stability filter
│   ├── regime_strategies.py   — LowVol / MidVol / HighVol strategies
│   ├── risk_manager.py        — CircuitBreaker, RiskManager, PortfolioState
│   ├── news_filter.py         — events and headlines as a reason NOT to buy
│   │                            (off by default)
│   └── signal_generator.py    — optional portfolio-level wrapper
│                                (not used by the live loop)
├── broker/
│   ├── alpaca_client.py       — Alpaca REST + WebSocket client
│   ├── order_executor.py      — order lifecycle management
│   └── position_tracker.py   — live position state
├── data/
│   ├── feature_engineering.py — 14 causal features, z-score normalisation
│   ├── market_data.py         — bar fetch, stream, cache, gap detection
│   ├── news_feed.py           — headlines, filings and calendars: one
│   │                            interface, one provider per source, disk cache
│   ├── news_sentiment.py      — FinBERT on this machine, scores cached
│   └── trading_calendar.py    — NYSE sessions from the exchange's rules
├── monitoring/
│   ├── logger.py              — 4 rotating JSON log files
│   ├── dashboard.py           — Rich terminal dashboard
│   ├── web_dashboard.py       — browser dashboard + JSON API (FastAPI,
│   │                            separate process, reads the snapshot only)
│   ├── web_static/index.html  — the dashboard page, built from webapp/ (no CDN)
│   ├── telegram_notifier.py   — Telegram alerts + commands + dashboard panel
│   ├── telegram_charts.py     — equity / candle PNGs (matplotlib, optional)
│   └── alerts.py              — multi-channel alert dispatcher
├── backtest/
│   ├── backtester.py          — walk-forward engine, fill simulation;
│   │                            applies the LIVE RiskManager sizing caps
│   │                            (1% risk, 15% single position, 80% gross)
│   ├── performance.py         — Sharpe, Sortino, Calmar, regime breakdown
│   ├── regime_nulls.py        — null regime sources (constant / shuffled)
│   │                            and the SMA200 / vol-target reference rules
│   └── stress_test.py         — crash injection, MC simulation (100 runs)
├── tests/
│   ├── test_hmm.py            — HMM engine (38 tests)
│   ├── test_look_ahead.py     — MANDATORY look-ahead bias (18 tests)
│   ├── test_strategies.py     — strategy layer (88 tests)
│   ├── test_risk.py           — risk manager (105 tests)
│   ├── test_orders.py         — order executor + position tracker (43 tests)
│   └── test_web_dashboard.py  — web dashboard API, auth, bars, history,
│                                  halt lock, drawdown, performance, trades
└── main.py                    — CLI entry point
```

---

## Quick Start

### 1. Clone and create virtual environment

```bash
git clone <repo-url>
cd regime-trader
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set Alpaca credentials

Create a `.env` file in the project root:

```bash
cp .env.example .env
```

Edit `.env`:

```
ALPACA_API_KEY=your_paper_api_key
ALPACA_SECRET_KEY=your_paper_api_secret
```

> **Never commit `.env` to version control.**
> Paper trading is the default. Live trading requires an explicit
> confirmation string at startup.

### 4. Configure optional alerts

```bash
cp config/credentials.yaml.example config/credentials.yaml
```

Edit `config/credentials.yaml` to add SMTP and/or webhook credentials
for email/Slack alerts. Leave blank to disable.

### 5. Review settings

Open [`config/settings.yaml`](config/settings.yaml) and adjust the
symbol universe, HMM parameters, risk limits, and backtest settings.

### 6. Run the mandatory look-ahead test first

```bash
python -m pytest tests/test_look_ahead.py -v
```

**All tests in this file must pass before you trust any backtest result.**
A failure here means a feature or the HMM forward pass is using future data.

---

## CLI Reference

```
python main.py [OPTIONS]
```

| Option | Description |
|---|---|
| *(no options)* | Live paper trading (default) |
| `--mode live` | Live trading — requires `paper_trading: false` + confirmation |
| `--mode backtest` | Walk-forward backtest |
| `--mode stress` | Stress test (crash injection + Monte Carlo) |
| `--dry-run` | Start live loop but never submit orders; logs signals only |
| `--train-only` | Fit HMM and exit; saves model to `config/` |
| `--dashboard` | Show terminal dashboard (polls `state_snapshot.json`) |
| `--web-dashboard` | Serve the browser dashboard + JSON API (separate process) |
| `--host ADDR` | Web dashboard bind address (default `127.0.0.1`; a non-loopback host requires a token) |
| `--port N` | Web dashboard port (default `8899`) |
| `--start DATE` | Backtest start date (YYYY-MM-DD) |
| `--end DATE` | Backtest end date (YYYY-MM-DD) |
| `--symbols S [S …]` | Override symbol universe |
| `--compare` | Run buy-and-hold and 60/40 benchmarks alongside backtest |
| `--stress-test` | Append Monte Carlo crash injection to backtest output |
| `--export PATH` | Write backtest results to CSV/JSON at PATH |

### Examples

```bash
# Paper trading (default mode)
python main.py

# Dry run — logs signals, submits no orders
python main.py --dry-run

# Walk-forward backtest, SPY + QQQ, 2018-2024
python main.py --mode backtest --symbols SPY QQQ --start 2018-01-01 --end 2024-01-01 --compare

# Stress test with 100 MC simulations
python main.py --mode stress --start 2018-01-01 --end 2024-01-01

# Train HMM and exit (saves model)
python main.py --train-only

# Dashboard from another terminal while bot is running
python main.py --dashboard

# Browser dashboard on http://127.0.0.1:8899 (also from another terminal)
python main.py --web-dashboard --port 8899
```

---

## Monitoring & Dashboards

Four ways to watch the bot. They are independent — run any combination.

| Surface | Command | Where it reads state from |
|---|---|---|
| Inline dashboard | `python main.py` | in-process, printed by the trading loop every 5 bars |
| Terminal dashboard | `python main.py --dashboard` | polls `state_snapshot.json` every 3 s |
| Web dashboard | `python main.py --web-dashboard` | reads `state_snapshot.json`, `state_bars.json`, `logs/state_history.jsonl` |
| Telegram | automatic when `TELEGRAM_*` is set | in-process callbacks + the same state files as the web dashboard |

Every 5 processed bars the trading loop writes three files atomically:
`state_snapshot.json` (session state, kept small — it is also the recovery
file), `state_bars.json` (last 240 OHLC bars per symbol, for the candle
chart), and one appended `{timestamp, nav, regime, cb_level}` line in
`logs/state_history.jsonl` (rotated to the last 30 days). Each CLOSE or
REDUCE fill also appends one `{timestamp, symbol, qty, price, realised_pl,
regime_at_entry, holding_seconds, …}` line to `logs/trade_log.jsonl` (rotated
to the last 365 days) — the structured form of what the 50-entry event buffer
can only show as prose. Both dashboards are **read-only consumers** of those
files, so neither can disturb trading.

### Web dashboard

```bash
# In a second terminal, with or without the trading bot running
python main.py --web-dashboard          # http://127.0.0.1:8899
```

Started without a running bot it serves the page anyway and says it is
waiting for the bot until the trading loop writes a snapshot. The same page is
the Telegram Mini App. It is dark-only, mobile-first, in Italian, and split
into three tabs on a sticky bottom bar (the thumb zone):

* **Portafoglio**: total value, what it did **today** (NAV against the day's
  opening equity, not `pnl_today`, which is the total *open* P&L despite its
  name), the gain or loss since `starting_capital`, the market regime in
  words, the equity curve over a selectable range (session / 24 h / 7 d /
  30 d / all), the positions by value, and a donut of how the capital is
  split (the four largest holdings, the rest as *Altri*, and cash). Tap a
  position for its detail sheet: value, P&L since purchase, its price chart
  with the bot's buys and sells marked on it, and *when the bot sells it*
  (the stop and the trim, as prices and as the move needed).
* **Attività**: what was banked today and in total, and every realised sale in
  plain words, newest first.
* **Pro**: everything else — regime internals (probability, stability,
  flicker, last transitions), the circuit breaker with the daily / weekly /
  from-peak drawdown bars against their limits, the drawdown-from-peak curve,
  the full positions table, live performance, realised-trade statistics, the
  price chart of any traded symbol (line, or candles with volume), the news /
  event filter (the scheduled events of the next five sessions and the sessions
  they stop purchases in, the purchases held back today with the reason, the
  state of each source), the event feed and the system details.

**Price charts** use TradingView's
[Lightweight Charts](https://github.com/tradingview/lightweight-charts). Buys
are white ▲ under the bar; sells are ▼ over it, green when the sale realised a
gain and red when it realised a loss. Several fills on one bar share one marker
(`A×2`). Open positions also draw their entry, stop and trim prices. A refresh
that only moves the last bar updates the series in place, so a zoom you set
survives it. The markers come from `logs/fill_log.jsonl`, which the trading
loop appends on every OPEN / ADD / REDUCE / CLOSE; sales from before that log
existed are read from `trade_log.jsonl`, so they still show. The allocation
donut is [Recharts](https://recharts.org). Its four hues were run through a
colour-blindness validator against the card surface, and none of them is the
green or red that means gain and loss.

Colour carries one meaning: **green is a gain, red is a loss**. Warnings
(paused, stale, halted) are amber, and every figure uses tabular digits so
nothing shifts as it refreshes. One status pill in the header (Attivo / In
pausa / Rischio ridotto / Dati non aggiornati / Bloccato / Non raggiungibile)
replaces the old row of badges.

**Halt state comes from the lock file, not from `cb_level`.** The breaker
level is not persisted, so after a restart the snapshot reports `NONE` while
`trading_halted.lock` is still on disk rejecting every entry. The page reads
the file and shows *Bloccato* plus the lock's contents on every tab — safety
banners are never hidden behind Pro. Exits are never blocked —
`is_reduction` skips the entry gates — so "halted" means "cannot open or add",
never "cannot get out".

Two Pro cards report performance rather than state:

* **Performance** runs the same `backtest.performance.PerformanceAnalyzer`
  the backtester uses over the equity log's **daily closes** — Sharpe,
  Sortino, Calmar, CAGR, annualised vol, max drawdown and its duration, the
  longest underwater run, and a per-regime cut. Below
  `MIN_DAYS_FOR_RATIOS` (20) daily closes the whole card is greyed and
  labelled provisional: annualising from a handful of returns produces a
  confident number with no information in it.
* **Operazioni realizzate** aggregates `logs/trade_log.jsonl` into per-**trade**
  win rate, average win/loss, profit factor, loss streak, average hold, and
  the same cut by `regime_at_entry` — attribution to the regime that *chose*
  the trade. These will not match the Performance card, whose win rate and
  profit factor are per-**day**; both are labelled accordingly.

Multi-day equity ranges are served as one point per day rather than as raw
samples. The log holds a point per snapshot write, including writes taken
mid-liquidation when NAV is transiently wrong — on 2026-09-14 it recorded
116,106 at 13:38 and 43,872 at 13:48 with the account really near 97,000
throughout. A running-peak drawdown over those samples invented a -62 % crash;
over daily closes the same window reads -1.3 %, which is what happened.

Each endpoint is polled only while a tab shows it, and nothing is polled while
the page is hidden (phone locked, Mini App minimised).

#### Changing the page

The page is a React + TypeScript + Tailwind app in `webapp/`. `npm run build`
compiles it into **one self-contained file**, `monitoring/web_static/index.html`,
with every script and style inlined — no CDN, no asset paths, so it works at
`/` and under a tailscale-serve path prefix alike. The build is committed:
running the dashboard needs Python only, never Node.

```bash
cd webapp
npm ci                 # once
npm run dev            # live-reloading page; proxies /api to python main.py --web-dashboard
npm test               # unit tests for the status / P&L / exit-plan logic
npm run build          # type-check, then rewrite monitoring/web_static/index.html
```

Commit the rebuilt `index.html` together with the source change. The page is
about 770 KB, 240 KB gzipped (the server compresses it). React, Recharts and
Lightweight Charts are most of that.

Lightweight Charts is Apache-2.0 and asks for a visible link to TradingView;
its attribution logo is left on in every chart for that reason.

| Endpoint | Purpose |
|---|---|
| `GET /` | the dashboard page (one self-contained HTML file built from `webapp/`, gzip-compressed, no CDN) |
| `GET /api/state` | enriched snapshot as JSON |
| `GET /api/history?range=30d` | NAV / regime / circuit-breaker series plus `dd_pct` from the running peak; `range` is one of `session` `1d` `7d` `30d` `all` |
| `GET /api/performance` | Sharpe / Sortino / Calmar / CAGR / drawdown over the equity log's daily closes, with a `sufficient` flag |
| `GET /api/trades?limit=500&days=30` | realised fills with win rate, profit factor and the per-regime breakdown |
| `GET /api/bars?symbol=SPY&limit=300` | OHLC candles for one symbol + the symbol list |
| `GET /api/fills?symbol=SPY` | that symbol's buys and sells, oldest first, from `fill_log.jsonl` plus the older exits in `trade_log.jsonl` |
| `GET /healthz` | `200` when the snapshot is fresh **or** the market is closed; `503` when the market is open and the snapshot is older than 15 minutes |

```bash
curl http://127.0.0.1:8899/api/state
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8899/healthz
```

`/healthz` needs no token, so external monitoring can poll it directly.

### Web dashboard security

Configured under `monitoring.web_dashboard` in
[`config/settings.yaml`](config/settings.yaml):

```yaml
monitoring:
  web_dashboard:
    enabled: true
    host: "127.0.0.1"     # loopback only — the safe default
    port: 8899
    auth_token: ""        # leave empty; use DASHBOARD_AUTH_TOKEN instead
    public_url: ""        # tunnel URL reported by the Telegram /dashboard command
```

Rules enforced at start-up:

* **Default bind is `127.0.0.1`** — nothing outside this machine can connect.
* **A non-loopback host requires a token.** `--host 0.0.0.0` (or any LAN
  address) without one refuses to start rather than publishing your NAV.
* With a token set, every route **except `/healthz`** requires
  `Authorization: Bearer <token>` or `?token=<token>`; anything else gets `401`.
* `DASHBOARD_AUTH_TOKEN` (in `.env`) **takes precedence** over
  `auth_token` in settings.yaml — keep the secret out of version control.

```bash
# .env
DASHBOARD_AUTH_TOKEN=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
```

The API only ever exposes fields derived from the state snapshot — never API
keys, the full account id, or anything from `.env`.

### Reaching the dashboard from outside the LAN

**Do not** port-forward `0.0.0.0:8899` from your router. The token would then
travel in clear text over HTTP (and sit in browser history and proxy logs),
and the port would be exposed to internet-wide scanning.

Keep the server on loopback and let a tunnel handle identity and transport:

```bash
# Option A — Tailscale (private mesh; the dashboard stays off the public net)
tailscale up
python main.py --web-dashboard --host 127.0.0.1
tailscale serve --bg 8899        # reachable at https://<machine>.<tailnet>.ts.net
```

```bash
# Option B — Cloudflare Tunnel (public HTTPS hostname + Cloudflare Access)
cloudflared tunnel --url http://127.0.0.1:8899
# then put the hostname behind Cloudflare Access (email / SSO) before sharing it
```

Both give TLS and an identity layer in front of the app, so the dashboard token
becomes a second factor instead of the only one. Set `public_url` to the tunnel
URL so the Telegram `/dashboard` command reports the address you actually use.

### Telegram

With `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` set in `.env` the bot is both
an alert channel and a pocket-sized copy of the web dashboard.

**Commands**

| Command | Reply |
|---|---|
| `/dashboard` | dashboard panel — buttons switch the view in place |
| `/status` | NAV, P&L, regime, circuit-breaker level, mode |
| `/positions` | open positions: qty, entry, price, P&L, stop, weight |
| `/regime` | HMM regime, confidence, stability, last transitions |
| `/risk` | daily / weekly / peak drawdown vs the halt limits |
| `/chart` | session equity curve + NAV / P&L / regime / CB tiles |
| `/candles SYM` | OHLC candles for one symbol (buttons switch symbol) |
| `/events` | the trading loop's recent-event buffer |
| `/pause` `/resume` | suspend / re-enable signal generation |
| `/ping` `/help` | liveness check, command list |

Only `TELEGRAM_CHAT_ID` may drive the bot — commands from any other chat are
refused and logged, so `/pause` is not reachable by anyone who finds the bot's
@username.

**Push alerts**

| Event | Message |
|---|---|
| Bot start | mode, NAV, regime, HMM states, symbols, open positions |
| Signal | symbol, direction, size % of NAV, leverage, regime, reason |
| Order submitted | side, qty, type, price, notional, trade id |
| **Position opened** | qty, entry price, notional, stop (and its % risk), regime |
| **Position increased** | added qty, new quantity, new average entry |
| **Position reduced** | partial exit: realised P&L in $ and %, shares left |
| **Position closed** | 🟢 PROFIT / 🔴 LOSS, realised P&L $ and %, entry vs exit, holding time, realised total for the day |
| Regime change | transition, probability, confirmed / pending |
| Circuit breaker | level, reason, NAV, what is being done |
| Daily summary | 16:05 ET recap + the dashboard image; with the news filter on, the events of the next five sessions and what it held back today |
| **News filter** | an entry or add held back (or, in shadow mode, one that would have been), with the reason; a source it needs going down or coming back |
| Crash | exception type, message, traceback head |

Position alerts are driven by *fills*, not by orders, so a stop that fires
broker-side overnight is reported with its realised P&L just like a
loop-initiated exit. In `--dry-run` the same alerts come from the simulated
book, so the whole flow can be rehearsed without sending an order.

**Panel and charts**

`/dashboard` reads `state_snapshot.json`, `state_bars.json` and
`logs/state_history.jsonl` — the same files as the browser page — so the panel
works whether or not the web dashboard process is running, and shows the
snapshot age (with a stale warning) instead of pretending to be live. It also
reports whether the web dashboard is answering; when it is disabled in
settings.yaml or down, it says *"web dashboard non attiva"* — the notifier
never imports FastAPI, so Telegram works with the web stack uninstalled (and
vice versa).

Charts are PNG when `matplotlib` is installed and unicode sparklines otherwise;
nothing else changes. Alert families, chart size and the daily-summary time are
configured under `monitoring.telegram` in
[`config/settings.yaml`](config/settings.yaml), and `enabled: false` there
mutes the bot without editing `.env`.

---

## Configuration Guide

All parameters live in [`config/settings.yaml`](config/settings.yaml).

### `broker`

```yaml
broker:
  symbols:          [SPY, QQQ, AAPL, MSFT, AMZN]
  timeframe:        1Day          # bar resolution
  paper_trading:    true          # ALWAYS true unless you know the risks
  live_confirmation: "YES I UNDERSTAND THE RISKS"
```

### `hmm`

```yaml
hmm:
  n_candidates:     [3, 4, 5]     # state counts to try (BIC selects best)
  n_init:           5             # random restarts per candidate
  covariance_type:  full          # full | diag | spherical | tied
  min_train_bars:   504           # ~2 years of daily bars
  stability_bars:   3             # consecutive bars before regime confirmed
  flicker_window:   20            # look-back window for flicker count
  flicker_threshold: 4            # flicker count that triggers uncertainty mode
  min_confidence:   0.55          # posterior below this → uncertainty mode
  regime_source:    hmm           # hmm | vol_rank (realised-vol terciles, back-test only)
                                  #   | constant | shuffled (null benchmarks, back-test only)
  shuffle_seed:     0             # shuffled: seed of the random run order
  constant_tier:    mid           # constant: the tier every bar trades (low | mid | high)
```

`constant` and `shuffled` are null benchmarks for the question "is the
regime's timing worth anything?": one regime on every bar, or the HMM's own
out-of-sample path with its runs (stretches in one tier) in a random order —
the same time in each tier and the same regime durations, with the timing
destroyed.  Everything else (symbols, signals, sizing, stops) is unchanged.
They cannot trade; the live loop refuses them.  See
[`docs/reports/allocation_edge.md`](docs/reports/allocation_edge.md).

### `strategy`

```yaml
strategy:
  low_vol_leverage:       1.25
  rebalance_threshold:    0.10    # 10 % deviation before rebalancing
  uncertainty_size_mult:  0.50    # halve size when uncertain
  min_confidence:         0.55
  stops:                          # one policy for the live loop AND the back-test
    min_distance_atr:      0.5    # a stop never sits closer than k×ATR to the price
    entry_grace_bars:      0      # bars after entry before the stop starts tightening
    reentry_cooldown_bars: 0      # completed bars a stopped name waits before re-entry
    reentry_rule:          none   # none | reclaim_ema50 | reclaim_stop
    ratchet_on:            intraday   # live: intraday (every poll) | close (completed bars)
  trend_filter:
    below_sma200:      "off"      # off | scale | hold   (applied by the RiskManager)
    below_sma200_mult: 1.0        # size multiplier under `scale`
```

The stop formulas (`BaseStrategy.stop_from`), the tightening rule
(`ratchet_stop`) and the re-entry rule (`StopPolicy.reentry_allowed`) live in
`core/regime_strategies.py`; the live loop and the back-tester both call them,
so the simulated stop cannot drift from the live one.  Every key defaults to
the behaviour from before it existed: none of the variants measured beat the
"market × same beta" benchmark out of sample, so none is switched on.  How
each was measured is in [`docs/reports/stop_churn.md`](docs/reports/stop_churn.md).

### `risk`

```yaml
risk:
  max_risk_per_trade:   0.01   # 1 % equity per trade
  max_exposure:         0.80   # 80 % gross long exposure
  regime_exposure_mult:         # share of max_exposure held per vol tier
    low:  1.0                   #   → 80 % of NAV
    mid:  0.6                   #   → 48 %
    high: 0.3                   #   → 24 %
  max_leverage:         1.25
  max_single_position:  0.15   # 15 % per symbol
  max_sector_exposure:  0.30   # 30 % per sector bucket (broker.sectors)
  correlation_reject:   0.85   # 60-day correlation with a held name: refuse above
  correlation_reduce:   0.70   #   … half size above
  max_concurrent:       10     # simultaneous open positions (= whole universe)
  max_daily_trades:     20
  daily_dd_reduce:      0.02   # -2 % → 50 % size reduction
  daily_dd_halt:        0.03   # -3 % → trading halt
  weekly_dd_reduce:     0.05
  weekly_dd_halt:       0.07
  max_dd_from_peak:     0.10   # -10 % from peak → HALT_ALL
  exposure_split:       first_come   # first_come | equal_share (cap / planned slots each)
```

The sector cap and the two correlation thresholds were constants in the code;
they are settings since 2026-11 with those constants as defaults.  On a book of
index ETFs they are met almost every day — with SPY held, QQQ is above 0.85 on
84 % of days — which is why the small-account profile holds little more than
SPY.  A threshold above 1.0 switches the check off.

### Small accounts (`config/settings_small.yaml`)

A profile for a few hundred dollars. It `extends: settings.yaml`, so it only lists
what changes: three symbols (SPY first), fractional shares, no leverage, and the
$100 order/position floors lowered to $5 (`broker.min_order_usd`,
`risk.min_position_usd`). Run it with `--config config/settings_small.yaml`.

Open point: the bot sends entry + stop as one OTO/bracket order, and Alpaca does
not document that for fractional quantities. Try it on the paper account; if
orders are rejected, set `broker.use_bracket_orders: false` (no broker-side stop).

### A riskier small-account profile (`config/settings_aggressive.yaml`)

The small profile with more **beta**: SPY plus two 2× daily-reset funds (SSO,
QLD), the exposure caps raised to 98 % / 78 % / 49 % by regime, a third of the
book per position, and the correlation and sector gates lifted.  The account
itself stays unleveraged (no margin); the 1 %-per-trade and 2.5 %-whole-book
risk rules and the circuit breakers are the standard ones.

```bash
python main.py --config config/settings_aggressive.yaml --dry-run
```

It is **not a default and not a recommendation**.  It was picked by a rule fixed
beforehand — the highest beta to SPY among six variants whose max drawdown
stays within a 30 % budget in the selection windows and in every stress
scenario — and what it buys is market exposure, at a price: 2.4-2.9 % of the
capital a year in slippage and 0.7-0.9 % in fees on a 230 USD account.  It is
not validated (no unused history is left).  Every variant, the stress table and
the limits are in [`docs/reports/risk_and_news.md`](docs/reports/risk_and_news.md).

`broker.leverage_factors` (`{SSO: 2.0, QLD: 2.0}` there, empty by default)
tells the stress scenarios that a crash hits those funds at their multiple,
compounded daily.  Sizing and the exposure caps stay in NAV terms.

### `news` — events and headlines as an entry filter

**Off by default.**  A reason *not* to buy: around FOMC, CPI and payroll
releases, around a company's earnings, after a material SEC filing, or when the
day's headlines about a company are strongly negative, a new entry or an add is
refused (`action: block`) or taken smaller (`action: scale`).  It never opens a
position, never raises a size and never sells — stops, the trailing ratchet,
exits and the circuit breakers do not go through it.

```yaml
news:
  enabled: false                # master switch
  enforce: false                # false = shadow mode: verdicts are logged, never acted on
  action:  block                # block | scale
  scale_mult: 0.5
  cache_dir: data/cache/news
  calendar_file: config/event_calendar.yaml
  refresh_minutes: 30
  calendar:
    enabled: false
    fomc:     {before: 0, after: 0}     # sessions to stand aside before / after
    cpi:      {before: 0, after: 0}
    nfp:      {before: 0, after: 0}
    earnings: {before: 0, after: 0}     # single stocks only
    sec_8k:   {after: 0, items: ["1.03", "2.04", "2.05", "2.06", "3.01", "4.01", "4.02"]}
    funds:    [SPY, QQQ, IWM, …]        # no earnings, no filings to wait for
  sentiment:
    enabled: false
    model: finbert
    lookback_hours: 24
    min_items: 3
    max_symbols: 3
    threshold: -0.30
```

One rule in one place: `core/news_filter.py` decides, the live session planner
and the per-symbol back-test both ask it, and the `RiskManager` applies the
verdict.  It reads only what was public at the close of the decision bar
(16:00 New York): a headline by the later of its creation and its last update,
a filing by the time SEC accepted it, a scheduled event by its calendar date.
`before` / `after` are counted in NYSE sessions (`data/trading_calendar.py`),
not days: with `before: 1` an FOMC statement at 14:00 stops that morning's
entries, a CPI release at 08:30 stops the entries of the session before.

| Source | What for | Needs |
|---|---|---|
| Alpaca news API | headlines per symbol, live and back to 2015 | the bot's own keys |
| SEC EDGAR | 8-K filings; item 2.02 as the history of earnings dates | `SEC_EDGAR_USER_AGENT="Name e-mail"` in `.env` (no key) |
| Finnhub (free plan) | the earnings calendar ahead | `FINNHUB_API_KEY` in `.env` |
| `config/event_calendar.yaml` | FOMC, CPI, payrolls | nothing: a file kept by hand, once a year |
| FinBERT (`ProsusAI/finbert`) | headline sentiment, on this CPU | `torch`, `transformers`; the model is downloaded once |

**A source that is down never blocks anything.**  The trading loop only reads a
disk cache; a separate thread refreshes it, with each source's rate limit and
back-off on 429.  When a rule cannot vouch for its data — the calendar file is
past its `valid_through`, SEC was not read since the cut-off, a headline has no
score — that rule stands aside, the bot trades as if the filter were off, and
it says so in the log, on Telegram and on the dashboard.

```bash
# fill the cache for a back-test (headlines, filings, scores) and look at it
python tools/news_cache.py --universe stocks --start 2017-12-01 --end 2023-10-01 --news --filings --score
python tools/news_cache.py --universe stocks --status

# the mandatory look-ahead tests of the filter
python -m pytest tests/test_news_look_ahead.py -v
```

**Not validated.**  It was measured on the selection windows only
([`docs/reports/risk_and_news.md`](docs/reports/risk_and_news.md)).  The only
supported next step is `enabled: true, enforce: false` on paper for at least
eight weeks: every verdict goes to `logs/news_filter.jsonl`, and nothing the
bot does changes.

### `backtest`

```yaml
backtest:
  initial_capital:  100000
  slippage_pct:     0.0005     # 5 bps per side
  train_window:     504        # bars of in-sample HMM training
  test_window:      126        # bars of out-of-sample evaluation
  step_size:        63         # fold step (quarterly)
  risk_free_rate:   0.045      # for Sharpe ratio
  fill_delay_bars:  1          # simulated execution delay
  simulate_stops:   true       # play the protective stops bar by bar
  simulate_circuit_breaker: true
  sizing:           per_symbol # per_symbol (the live RiskManager, symbol by symbol) | pooled
  sell_fee_usd:     0.0        # flat fee per simulated SELL fill (0 = off)
```

`sell_fee_usd` stands for the regulatory fees Alpaca passes on, each rounded up
to the cent: invisible on 100 000, about 0.7 % of the capital a year on a 230
USD account that the stops trade in and out of.  The small-account variants in
`config/variants/` set 0.01.  Every simulated fill is in
`BacktestResult.metadata["fills"]`.

`sizing: per_symbol` runs every signal through the live
`RiskManager.validate_signal` against the simulated book — risk per trade,
the heat budget shared across the session's planned slots, exposure, sector
and correlation limits, first come first served — and trades each position on
its own 10 % drift like the live executor.  `pooled` (the code default, and
what every back-test used before 2026-10) sums the per-signal sizes, caps
them once and splits the total equally: a book the live bot never holds.  On
2018-2023 it scored the allocation model at Sharpe 0.43 where the live book
scores 0.02.  A single series copied to every symbol (the stress tests) is
always sized pooled, since the copies are 100 % correlated.

### Comparing variants (`tools/evaluate.py`)

```bash
python tools/evaluate.py config/variants/baseline.yaml config/variants/a_floor_2.0.yaml --stress both --out results_eval/mine
```

Runs each variant file (a settings file that `extends:` another) on five fixed
walk-forward windows — 10 stocks 2018-19 / 2019-23 / 2023-26, 10 ETFs 2019-23 /
2023-26 — as the full bot and as the allocation model alone, next to "the
equal-weight universe scaled by the bot's beta", and optionally on the named
stress scenarios.  Choose parameters on `--windows select` (2018-2023 stocks)
and only then look at `--windows validate`.  Bars are cached in `data/cache/`.
Every row reports α (annual return above β × market, cash at 0 — independent
of the risk-free rate) and the mean gross exposure.

A risk profile on its own symbols, and the news filter (the risk-and-news study):

```bash
# each variant on ITS OWN broker.symbols over the windows' dates, with the stress scenarios;
# return, beta and α to SPY, drawdown and recovery, costs as a share of the capital;
# then: which variants stay within a 30 % drawdown budget, and the highest beta among them
python tools/evaluate.py config/variants/r0_small.yaml config/variants/ra*.yaml --universe config --windows select --no-alloc --stress universe --risk-table --budget 0.30 --out results_eval/ra_select

# the news filter: the bot with the filter only watching (nb0_shadow) against the filter enforced
python tools/evaluate.py config/variants/nb*.yaml --windows select --no-alloc --out results_eval/nb_select
python tools/evaluate.py --report results_eval/nb_select --windows select --mode full --compare nb1_calendar:nb0_shadow nb2_sentiment:nb0_shadow nb3_both:nb0_shadow
python tools/evaluate.py --report results_eval/nb_select --blocked nb0_shadow     # what became of the entries it refuses
```

Timing tests (the allocation-edge study):

```bash
# each variant + 200 runs with its HMM path shuffled, and the two reference rules
python tools/evaluate.py config/variants/e_per_symbol.yaml config/variants/pn_constant.yaml --windows select --refs --null 200 --out results_eval/edge
python tools/evaluate.py --report results_eval/edge                                  # tables + null percentiles
python tools/evaluate.py --report results_eval/edge --compare e_per_symbol:pn_constant  # paired bootstrap, B at A's beta
python tools/evaluate.py --report results_eval/edge --forward                         # forward return / vol by regime
```

---

## Testing

Run the full test suite:

```bash
python -m pytest tests/ -v
```

Run only mandatory look-ahead tests:

```bash
python -m pytest tests/test_look_ahead.py tests/test_news_look_ahead.py -v
```

Run paper-trading integration tests (requires live paper credentials):

```bash
export APCA_API_KEY_ID=...
export APCA_API_SECRET_KEY=...
export RUN_PAPER_TRADING_TESTS=1
python -m pytest tests/test_orders.py::TestPaperTrading -v
```

### Test counts (expected)

| File | Tests | Coverage |
|---|---|---|
| `test_hmm.py` | 47 | HMM engine, BIC, forward algorithm, stability |
| `test_look_ahead.py` | 19 | Feature causality, forward vs Viterbi, determinism |
| `test_strategies.py` | 73 | All strategy classes, orchestrator, uncertainty mode |
| `test_risk.py` | 105 | Circuit breaker, position sizing, correlation, orders |
| `test_orders.py` | 43 + 6 skipped | Order executor, position tracker, paper trading |
| `test_web_dashboard.py` | 58 | Snapshot parsing, auth, /healthz, OHLC export, history rotation |
| **Total** | **345 + 6 skipped** | |

---

## End-to-End Integration Test

After `python -m pytest tests/` passes, verify the full pipeline manually:

```bash
# 1. Dry run: starts the live loop but never submits orders
python main.py --dry-run
```

Expected output:
- `HMM fitted` log line within ~30 s
- `Regime: LOW | MID | HIGH` logged per bar
- `Signal generated` logged per bar
- `[DRY RUN] Signal approved — no order submitted` logged
- Dashboard panels all show data (no "N/A")
- No `ERROR` or `CRITICAL` log lines

```bash
# 1b. Web dashboard: same numbers as the terminal dashboard, in a browser
python main.py --web-dashboard        # third terminal → http://127.0.0.1:8899
curl http://127.0.0.1:8899/api/state
```

```bash
# 2. Recovery test: kill the process and restart
# Start the bot, then press Ctrl+C after ~2 minutes
python main.py --dry-run
# ^C

# Verify state_snapshot.json was written
cat state_snapshot.json

# Restart — it should reload the snapshot and resume
python main.py --dry-run
```

Expected output on restart:
- `Loaded state snapshot from state_snapshot.json` log line
- Regime state and position values restored

---

## Pre-flight Checklist

**Do NOT proceed to live trading until every checkbox is ticked.**

```
[ ] 1. All 259 unit tests pass: python -m pytest tests/ -q

[ ] 2. Mandatory look-ahead tests pass:
       python -m pytest tests/test_look_ahead.py -v
       All 18 tests PASSED.

[ ] 3. Paper-trading integration tests pass:
       export RUN_PAPER_TRADING_TESTS=1
       python -m pytest tests/test_orders.py::TestPaperTrading -v
       All 6 tests PASSED.

[ ] 4. Dry-run completes at least 30 bars without errors:
       python main.py --dry-run
       Review logs/ — no ERROR or CRITICAL lines.

[ ] 5. Walk-forward backtest reviewed:
       python main.py --mode backtest --start 2018-01-01 --end 2024-01-01 --compare
       Out-of-sample Sharpe > 0.5. Max drawdown < 20 %.

[ ] 6. Stress test completed:
       python main.py --mode stress --start 2018-01-01 --end 2024-01-01
       System survives all 100 MC crash scenarios (no infinite loss).

[ ] 7. Recovery test passed (kill + restart + state restored).
       state_snapshot.json present and valid JSON after Ctrl+C.

[ ] 8. `.env` contains paper API credentials:
       APCA_API_KEY_ID and APCA_API_SECRET_KEY set.
       paper_trading: true in config/settings.yaml.

[ ] 9. `.env` and `config/credentials.yaml` are in `.gitignore`:
       grep -r "APCA_API_KEY_ID" .git/    # must return nothing

[ ] 10. Circuit-breaker test: confirm lock file behaviour:
        python -c "
        from core.risk_manager import CircuitBreaker
        import pathlib, tempfile
        with tempfile.TemporaryDirectory() as d:
            import core.risk_manager as m
            m._HALT_LOCK_FILE = pathlib.Path(d) / 'trading_halted.lock'
            cb = CircuitBreaker({'max_dd_from_peak': 0.10, ...})
        "
        (Passes if no exception raised.)

[ ] 11. Alert channels tested (if configured):
        python -c "
        from monitoring.alerts import AlertDispatcher
        d = AlertDispatcher(config={})
        d.trigger_hmm_retrained(n_states=3, log_likelihood=-1500, duration_secs=12.5)
        "
        Console alert appears. Email/webhook delivered if configured.

[ ] 12. Symbol universe confirmed tradeable in Alpaca paper account.
        python -c "
        import os; from broker.alpaca_client import build_client_from_settings
        c = build_client_from_settings({'broker': {'paper_trading': True, ...}})
        print(c.get_snapshot('SPY'))
        "

[ ] 13. Final review of config/settings.yaml:
        - paper_trading: true
        - max_dd_from_peak: 0.10 (hard limit)
        - max_risk_per_trade: 0.01 (1 % rule)
        - All dollar figures appropriate for account size
```

---

## FAQ

**Q: Why use the forward algorithm instead of Viterbi?**

Viterbi is a global sequence decoder — it processes the entire observation
sequence and uses future data to revise past state estimates. In backtesting
or live trading this introduces look-ahead bias: your HMM would have known
the future. The forward algorithm computes P(state_t | obs_{0:t}) using
*only* data up to bar t. The `tests/test_look_ahead.py::test_no_look_ahead_bias`
test proves this property holds.

**Q: The HMM assigned BEAR when the market was rising. Is it broken?**

Regime labels (BEAR, BULL, etc.) are sorted by mean return of the HMM
emission distribution — not by what the market does tomorrow. The strategy
layer ignores the label entirely and uses only the *volatility rank*
(LOW/MID/HIGH). A "BEAR" regime with low volatility still triggers
LowVolBullStrategy (full allocation, 1.25× leverage).

**Q: Why does the system stay long in a crash?**

V-shaped recoveries in volatility regimes happen fast. The system reduces
allocation to 60 % in HIGH volatility, which limits drawdown, but maintains
a long position to capture the recovery. Historically, going to cash after
a crash materially underperforms staying 60 % invested.

**Q: How long does HMM training take?**

On 2 years of daily bars (~504 rows) for 3-state candidates with 5
random restarts: approximately 15-45 seconds depending on hardware. Weekly
retraining runs in a daemon thread and doesn't block the main trading loop.

**Q: How do I add a new symbol?**

Edit `config/settings.yaml`:
```yaml
broker:
  symbols: [SPY, QQQ, AAPL, MSFT, AMZN, GOOG]  # add here
```
The HMM is trained jointly on all symbols. Adding many symbols increases
training time roughly linearly but improves regime robustness through
cross-sectional information.

**Q: What happens if the API connection drops?**

The `AlpacaClient` has exponential-backoff retry (3 attempts, 1/2/4 s
delays). If the connection cannot be restored, `AlertDispatcher` triggers
a `DATA_FEED_DOWN` alert (email + webhook if configured). The live loop
pauses bar processing but does not close positions — they are protected by
existing stop-loss orders already submitted to Alpaca.

---

## Disclaimer

> **This software is provided for educational and research purposes only.**
>
> Algorithmic trading involves substantial risk of loss. Past performance
> of a backtested strategy is not indicative of future results. Backtests
> are inherently optimistic due to survivorship bias, execution assumptions,
> and regime stationarity.
>
> The authors make no representation that any strategy will achieve
> profits or avoid losses. You should not risk capital you cannot afford
> to lose.
>
> Before running this system with real money:
> - Consult a qualified financial advisor.
> - Understand every line of code that will execute.
> - Start with the minimum position size your broker allows.
> - Monitor the system continuously during initial deployment.
>
> The `paper_trading: true` default exists for a reason. Respect it.

---

## License

MIT — see [LICENSE](LICENSE) for details.
