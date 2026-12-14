"""
main.py
=======
Entry point for regime-trader.

Usage
-----
Live / paper trading (default):
    python main.py
    python main.py --dry-run
    python main.py --symbols SPY QQQ

Offline modes:
    python main.py --train-only
    python main.py --backtest  --start 2019-01-01 --end 2024-12-31
    python main.py --backtest  --start 2019-01-01 --end 2024-12-31 --compare
    python main.py --stress-test
    python main.py --dashboard
    python main.py --web-dashboard [--port 8899]

Options
-------
--dry-run       Full signal + risk pipeline, no orders submitted.
--train-only    Train (or retrain) the HMM and exit immediately.
--backtest      Walk-forward back-test mode.
--stress-test   Run all crash-injection / gap / misclassification scenarios.
--compare       Add buy-and-hold / SMA200 / random benchmarks to back-test.
--dashboard     Attach to a running instance and display its state snapshot.
--web-dashboard Serve the browser dashboard + JSON API (separate process).
--host ADDR     Web dashboard bind address (default: 127.0.0.1).
--port N        Web dashboard port (default: 8899).
--config PATH   Path to settings.yaml (default: config/settings.yaml).
--start DATE    Back-test / stress start date (ISO-8601).
--end   DATE    Back-test / stress end date (ISO-8601).
--scenario NAME Specific stress scenario (default: all).
--n-sims N      Monte-Carlo simulation count (default: 100).
--symbols SYM … Override symbol universe from settings.yaml.
--export DIR    Export CSV results to directory.
--verbose       Enable DEBUG-level logging.
"""

from __future__ import annotations

from timeutils import utcfromtimestamp, utcnow

import argparse
import collections
import datetime
import json
import logging
import os
import queue
import signal
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import pandas as pd
from dotenv import load_dotenv

# ─── Project root on sys.path (script-mode support) ──────────────────────────
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ─── Module-level logger (set properly in main()) ────────────────────────────
logger: logging.Logger = logging.getLogger("regime-trader")

# ─── Paths ────────────────────────────────────────────────────────────────────
_MODELS_DIR      = ROOT / "models"
_SNAPSHOT_PATH   = ROOT / "state_snapshot.json"
_BARS_PATH       = ROOT / "state_bars.json"   # OHLC buffers for the web dashboard
_BARS_KEEP       = 240          # bars per symbol exported to state_bars.json
_HMM_MAX_AGE_DAYS = 7           # retrain if model file is older than this
_BAR_BUFFER_SIZE  = 600         # rolling bars kept per symbol (>252 for features)
_FEATURE_MIN_BARS = 252         # bars needed before HMM inference
_STOP_FILL_TOLERANCE = 0.005    # a CLOSE within 0.5% above the tracked stop is a stop-out
_RETRAIN_DOW      = 0           # Monday = 0 (weekly retrain day)
_SHUTDOWN_TIMEOUT = 15          # seconds to wait for clean shutdown
_DASHBOARD_POLL   = 3.0         # seconds between dashboard file-watch refreshes
_POSITION_SYNC_INTERVAL = 60    # seconds between forced broker reconciliations
                                 # (backstop for a stalled fill WebSocket — see
                                 # PositionTracker's module docstring)
_IDLE_DASHBOARD_REFRESH = 300.0  # seconds between panel repaints while no bar
                                 # arrives.  Every repaint prints a full panel
                                 # into the log stream, so this trades frame
                                 # rate for readable logs: two repaints still
                                 # fall inside the 900 s staleness window.
_BASELINE_HALT_MARGIN = 0.001    # how much room under a halt threshold a
                                 # RESTORED equity baseline must leave.  Every
                                 # HALT level closes all positions, and a
                                 # baseline read from a snapshot has been
                                 # verified against nothing: at startup it is
                                 # the one number able to liquidate the book
                                 # before a single bar is processed.  Clamped
                                 # this far short, a restart can re-arm the
                                 # breaker but never fire it by itself — a
                                 # drawdown that goes on after the restart
                                 # still does.


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="regime-trader",
        description="HMM volatility-regime trading system.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # ── Operating modes (mutually exclusive flags, not --mode sub-command) ───
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--backtest",    action="store_true", help="Walk-forward back-test.")
    mode.add_argument("--stress-test", dest="stress_test",  action="store_true",
                      help="Crash / gap / misclassification stress scenarios.")
    mode.add_argument("--train-only",  dest="train_only",   action="store_true",
                      help="Train HMM and exit.")
    mode.add_argument("--dashboard",   action="store_true",
                      help="Display live state from a running instance.")
    mode.add_argument("--web-dashboard", dest="web_dashboard", action="store_true",
                      help="Serve the browser dashboard + JSON API (separate process).")

    # ── Live modifiers ────────────────────────────────────────────────────────
    p.add_argument("--dry-run", dest="dry_run", action="store_true",
                   help="Full pipeline, no orders submitted.")

    # ── Web dashboard ─────────────────────────────────────────────────────────
    p.add_argument("--port", type=int, metavar="N",
                   help="Web dashboard port (default: 8899 or settings.yaml).")
    p.add_argument("--host", metavar="ADDR",
                   help="Web dashboard bind address (default: 127.0.0.1). "
                        "A non-loopback host requires an auth token.")

    # ── Config / symbols ──────────────────────────────────────────────────────
    p.add_argument("--config",   default="config/settings.yaml",
                   metavar="PATH", help="Path to settings.yaml.")
    p.add_argument("--symbols",  nargs="+", metavar="SYM",
                   help="Override symbol universe from settings.yaml.")

    # ── Date range ────────────────────────────────────────────────────────────
    p.add_argument("--start",    metavar="DATE",
                   help="Start date (ISO-8601, e.g. 2019-01-01).")
    p.add_argument("--end",      metavar="DATE",
                   help="End date (ISO-8601, e.g. 2024-12-31).")

    # ── Back-test / stress options ────────────────────────────────────────────
    p.add_argument("--compare",  action="store_true",
                   help="Include benchmark comparison in back-test output.")
    p.add_argument("--scenario", default="all",
                   help="Stress scenario name or 'all' (default).")
    p.add_argument("--n-sims",   dest="n_sims", type=int, default=100,
                   help="Monte-Carlo simulation count (default: 100).")
    p.add_argument("--export",   metavar="DIR",
                   help="Export CSV results to directory.")

    # ── Verbosity ─────────────────────────────────────────────────────────────
    p.add_argument("--verbose",  action="store_true",
                   help="Enable DEBUG-level logging.")

    return p


# ═══════════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════════

def _deep_merge(base: dict, override: dict) -> dict:
    """Return ``base`` with ``override`` laid over it; nested dicts merge, anything else replaces."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_config_file(config_path: str, _seen: Optional[tuple] = None) -> dict:
    """
    Read one YAML config, resolving an optional top-level ``extends: other.yaml``.

    The base path is relative to the file that names it.  The extending file
    only needs the keys it changes; lists (e.g. broker.symbols) are replaced,
    not appended.
    """
    import yaml
    path = Path(config_path)
    if not path.exists():
        path = ROOT / config_path
    if not path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}\n"
            f"Expected at: {path.resolve()}"
        )
    resolved = path.resolve()
    seen = (_seen or ()) + (resolved,)
    if _seen and resolved in _seen:
        raise ValueError(f"Circular 'extends' in configuration: {resolved}")
    with open(path, encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid configuration file: {config_path}")
    parent = config.pop("extends", None)
    if parent:
        base = _read_config_file(str(path.parent / parent), seen)
        config = _deep_merge(base, config)
    return config


def load_config(config_path: str) -> dict:
    config = _read_config_file(config_path)
    required = ["broker", "hmm", "strategy", "risk", "backtest"]
    missing  = [s for s in required if s not in config]
    if missing:
        raise ValueError(f"Missing required config sections: {missing}")
    return config


# ═══════════════════════════════════════════════════════════════════════════════
# State snapshot  (persist session state across restarts)
# ═══════════════════════════════════════════════════════════════════════════════

def _save_snapshot(state: dict, path: Path = _SNAPSHOT_PATH) -> None:
    """Atomically write state_snapshot.json."""
    tmp = path.with_suffix(".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(state, fh, indent=2, default=str)
        tmp.replace(path)
        logger.debug("State snapshot saved → %s", path)
    except Exception as exc:
        logger.error("Failed to save state snapshot: %s", exc)


def _save_bars(payload: dict, path: Path = _BARS_PATH) -> None:
    """
    Atomically write state_bars.json — the OHLC buffers for the web dashboard.

    Kept OUT of state_snapshot.json on purpose: the snapshot is read on every
    start-up for session recovery and must stay small, while this file is a
    few hundred kB of chart data nothing else depends on.  Written without
    indentation for the same reason.
    """
    tmp = path.with_suffix(".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, default=str)
        tmp.replace(path)
        logger.debug("Bar export saved → %s", path)
    except Exception as exc:
        logger.debug("Failed to save bar export: %s", exc)


def _load_snapshot(path: Path = _SNAPSHOT_PATH) -> Optional[dict]:
    """Load state_snapshot.json; return None if absent or corrupt."""
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        logger.info("Loaded state snapshot from %s  (saved=%s)",
                    path, data.get("saved_at", "?"))
        return data
    except Exception as exc:
        logger.warning("Could not parse state snapshot: %s", exc)
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# HMM model helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _latest_model_path() -> Optional[Path]:
    """Return the newest *.pkl model in models/, or None."""
    _MODELS_DIR.mkdir(parents=True, exist_ok=True)
    pkls = sorted(_MODELS_DIR.glob("hmm_*.pkl"), key=lambda p: p.stat().st_mtime)
    return pkls[-1].with_suffix("") if pkls else None


def _model_is_fresh(base_path: Path) -> bool:
    """True if the model file is younger than _HMM_MAX_AGE_DAYS."""
    pkl = Path(f"{base_path}.pkl")
    if not pkl.exists():
        return False
    age = utcnow() - utcfromtimestamp(pkl.stat().st_mtime)
    return age.days < _HMM_MAX_AGE_DAYS


def _model_save_path() -> str:
    """Build a timestamped model base path."""
    ts = utcnow().strftime("%Y%m%d_%H%M%S")
    return str(_MODELS_DIR / f"hmm_{ts}")


# ═══════════════════════════════════════════════════════════════════════════════
# Data loading helpers (shared by live + backtest)
# ═══════════════════════════════════════════════════════════════════════════════

def _load_bars(
    symbols:  List[str],
    start:    Optional[str],
    end:      Optional[str],
    config:   dict,
    verbose:  bool = False,
) -> pd.DataFrame:
    """
    Fetch OHLCV bars from MarketData, falling back to synthetic GBM data.
    Returns multi-index (symbol, timestamp) or single-index DataFrame.
    """
    try:
        from data.market_data import MarketData
        if end is None:
            # Offline runs stop just short of "now" so the history comes from
            # the complete SIP feed rather than the patchy free-plan IEX one.
            end = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=30)).isoformat()
        md   = MarketData(config)
        bars = md.get_bars(
            symbols   = symbols,
            start     = start,
            end       = end,
            timeframe = config.get("broker", {}).get("timeframe", "1Day"),
        )
        if verbose:
            logger.info("Loaded %d bars from MarketData.", len(bars))
        return bars
    except Exception as exc:
        logger.warning("MarketData unavailable (%s) — using synthetic bars.", exc)
        return _generate_synthetic_bars(symbols, start, end)


def _generate_synthetic_bars(
    symbols: List[str],
    start:   Optional[str],
    end:     Optional[str],
) -> pd.DataFrame:
    """GBM synthetic OHLCV (mu=10%/yr, sigma=18%/yr, seed=42)."""
    import numpy as np
    start_dt = pd.Timestamp(start) if start else pd.Timestamp("2019-01-01")
    end_dt   = pd.Timestamp(end)   if end   else pd.Timestamp("2024-12-31")
    dates = pd.bdate_range(start=start_dt, end=end_dt)
    n     = len(dates)
    rng   = np.random.default_rng(seed=42)
    mu    = 0.10 / 252
    sig   = 0.18 / (252 ** 0.5)
    lr    = rng.normal(mu - 0.5 * sig**2, sig, size=n)
    close = 400.0 * np.exp(np.cumsum(lr))
    dr    = rng.uniform(0.005, 0.015, size=n) * close
    df0   = pd.DataFrame({
        "open":   close * np.exp(rng.normal(0, 0.003, n)),
        "high":   close + dr * 0.6,
        "low":    close - dr * 0.4,
        "close":  close,
        "volume": rng.integers(30_000_000, 100_000_000, n).astype(float),
    }, index=dates)
    if len(symbols) == 1:
        return df0
    frames = []
    for sym in symbols:
        sdf = df0.copy()
        noise = np.random.default_rng(hash(sym) % 2**32).normal(0, 0.01, n)
        for col in ("open", "high", "low", "close"):
            sdf[col] *= 1.0 + np.cumsum(noise) / n
        sdf.index = pd.MultiIndex.from_tuples(
            [(sym, ts) for ts in dates], names=["symbol", "timestamp"]
        )
        frames.append(sdf)
    return pd.concat(frames)


def _daily_bar_key(ts) -> pd.Timestamp:
    """
    Normalise a daily-bar timestamp to a naive date key.

    yfinance stamps daily bars at midnight UTC while Alpaca stamps them at
    04:00/05:00 UTC — same trading day, different timestamps.  Keying daily
    bars by date makes same-day bars from any source replace each other in
    the rolling buffer instead of duplicating the day (which would corrupt
    log-returns, ATR and every downstream feature).
    """
    return pd.Timestamp(pd.Timestamp(ts).date())


def _ny_session(ts) -> pd.Timestamp:
    """The US-equities trading date ``ts`` falls in, as a naive date key (naive = UTC)."""
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return pd.Timestamp(t.tz_convert("America/New_York").date())


def _ny_today() -> pd.Timestamp:
    """Today's US-equities trading date, as a naive date key like _daily_bar_key."""
    return pd.Timestamp(pd.Timestamp.now(tz="America/New_York").date())


def _is_market_hours() -> bool:
    """
    True during the regular US-equities session (Mon–Fri 09:30–16:00 ET).

    Delegates to the web dashboard's helper so the trading loop and
    ``/healthz`` agree on when bars are expected.  Holidays are not modelled
    there: a holiday just suppresses the stale-feed warning, never adds one.
    Any import failure degrades to True — enforcing staleness is the safer
    side of the trade.
    """
    try:
        from monitoring.web_dashboard import is_market_hours
    except Exception:                                   # pragma: no cover
        return True
    return is_market_hours()


def _bars_for_symbol(bars: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Extract single-symbol DataFrame from multi-index or plain index."""
    if isinstance(bars.index, pd.MultiIndex):
        try:
            return bars.xs(symbol, level="symbol").sort_index()
        except KeyError:
            return pd.DataFrame()
    return bars.sort_index()


# ═══════════════════════════════════════════════════════════════════════════════
# LiveTrader
# ═══════════════════════════════════════════════════════════════════════════════

class LiveTrader:
    """
    Orchestrates the full live (or paper) trading lifecycle.

    Startup sequence
    ----------------
    1. Connect to Alpaca; verify account active.
    2. Check market hours; wait if opening within the hour, otherwise
       warn and continue (bars simply won't arrive until the open).
    3. Load or retrain HMM (stale if > _HMM_MAX_AGE_DAYS).
    4. Initialise RiskManager + CircuitBreaker from current portfolio.
    5. Sync PositionTracker against Alpaca's authoritative positions.
    6. Recover prior session from state_snapshot.json if present.
    7. Subscribe WebSocket data + trade-update feeds; start daemon threads.
    8. Log "System online".

    Main loop (per bar close)
    -------------------------
    Each incoming bar is pushed onto a queue.Queue by the WebSocket thread;
    the main thread consumes it and runs the 11-step pipeline.

    Parameters
    ----------
    config  : dict
    dry_run : bool  No orders submitted when True.
    verbose : bool
    """

    # ── Construction ──────────────────────────────────────────────────────────

    def __init__(self, config: dict, dry_run: bool = False, verbose: bool = False) -> None:
        self.config   = config
        self.dry_run  = dry_run
        self.verbose  = verbose

        self._broker_cfg   = config.get("broker",   {})
        self._hmm_cfg      = config.get("hmm",      {})
        self._strategy_cfg = config.get("strategy", {})
        self._risk_cfg     = config.get("risk",     {})

        self.symbols: List[str] = self._broker_cfg.get("symbols", ["SPY"])

        # symbol → GICS-style sector bucket (settings.yaml broker.sectors).
        # Feeds the RiskManager 30% sector-exposure cap.
        self._sector_map: Dict[str, str] = self._broker_cfg.get("sectors", {}) or {}

        # strategy.mode: "regime" (the HMM pipeline, default) or "trend_core"
        # (one moving-average rule, core/trend_core.py).  In trend_core the
        # HMM, the RiskManager sizing and the protective stops are bypassed:
        # see _trend_core_step().
        self._mode = str(self._strategy_cfg.get("mode", "regime")).lower()
        self._trend_cfg = None
        # (session, TrendDecision) of the last session the rule decided for
        self._trend_decision: Optional[tuple] = None
        if self._mode == "trend_core":
            from core.trend_core import TrendCoreConfig
            self._trend_cfg = TrendCoreConfig.from_config(config)
            needed  = [self._trend_cfg.signal_symbol, *self._trend_cfg.holdings]
            missing = [s for s in needed if s not in self.symbols]
            if missing:
                raise ValueError(
                    f"strategy.mode trend_core needs {missing} in broker.symbols "
                    "(the poller only fetches bars for those)"
                )
            if self._broker_cfg.get("timeframe", "1Day") != "1Day":
                raise ValueError("strategy.mode trend_core runs on daily bars only (timeframe: 1Day)")
        elif self._mode != "regime":
            raise ValueError(
                f"strategy.mode must be 'regime' or 'trend_core', got {self._mode!r}"
            )

        # ── Core components (set during startup) ──────────────────────────────
        self.alpaca_client   = None
        self.market_data     = None
        self.feature_eng     = None
        self.hmm_engine      = None
        self.hmm_fit_result  = None
        self.regime_strats   = None   # RegimeStrategies
        self.orchestrator    = None   # StrategyOrchestrator
        self.risk_manager    = None
        self.circuit_breaker = None
        self.position_tracker = None
        self.order_executor   = None

        # ── Live state ────────────────────────────────────────────────────────
        self._bar_queue: queue.Queue = queue.Queue(maxsize=2000)
        self._shutdown  = threading.Event()

        # Rolling bar buffers: symbol → deque[dict]
        self._bar_buffers: Dict[str, Deque[dict]] = {
            sym: collections.deque(maxlen=_BAR_BUFFER_SIZE)
            for sym in self.symbols
        }

        # Regime tracking
        self._current_regime_state = None      # RegimeState | None (market-level, from primary)
        self._last_regime_name: str = "UNKNOWN"   # market regime of most recent bar
        self._regime_history: List[dict]  = []

        # Daily timeframe: regime and signals are computed ONCE per session,
        # from completed bars only — see _refresh_daily_regime() and
        # _daily_signals().
        self._regime_asof: Optional[pd.Timestamp] = None   # session the regime was computed for
        self._day_signals: Dict[str, tuple] = {}           # symbol → (session key, [Signal])
        self._gap_logged: set = set()                      # (symbol, session) already warned
        # symbol → (session, fill price) of its last stop-out: what the
        # re-entry rules in strategy.stops are judged against.
        self._stop_outs: Dict[str, tuple] = {}
        from core.regime_strategies import StopPolicy
        self._stop_policy = StopPolicy.from_config(config)
        self._planned_slots: Optional[tuple] = None        # (session key, positions the day plans)

        # Recent operator-visible events (orders, regime changes, breakers).
        # Monitoring only — surfaced by the web dashboard via the snapshot.
        self._recent_events: Deque[dict] = collections.deque(maxlen=50)

        # Session counters (restored from snapshot)
        self._daily_trades       = 0
        # Orders already charged against today's trade budget, so the later
        # partial fills of an order the venue sliced do not charge it again.
        self._charged_orders: set[str] = set()
        # Realised P&L banked earlier today, before this process started.  The
        # tracker's own tally only counts fills THIS session saw, so without
        # this a restart would silently reset the day's realised figure to zero
        # — a wrong number on the panel is worse than no number at all.
        self._realised_before_restart = 0.0
        self._daily_open_equity  = 0.0
        self._weekly_open_equity = 0.0
        self._peak_equity        = 0.0
        self._last_train_date: Optional[datetime.date] = None
        self._session_start = utcnow()

        # Trading date of the last processed bar — drives the daily/weekly
        # reset of circuit breaker, trade counters and open-equity baselines.
        self._current_session_date: Optional[datetime.date] = None

        # Excess-position close-out, worst unrealised P&L first.  Every live
        # strategy emits LONG only, so the per-bar loop can shrink a position
        # but never close one: a position over the concurrency cap otherwise
        # sits there indefinitely, blocking new entries.
        self._max_concurrent      = int(self._risk_cfg.get("max_concurrent", 5))
        self._close_excess_by_pnl = bool(
            self._risk_cfg.get("close_excess_by_pnl", True)
        )
        # Symbols whose close order is already in flight: the position stays
        # visible until the fill lands, and re-sending would double-sell it.
        self._closing: set = set()

        # symbol → the notional the risk manager last approved for it.  Kept
        # so the dashboard can tell the operator WHEN a position would be
        # trimmed, instead of leaving "when does this sell?" unanswerable.
        self._last_targets: Dict[str, float] = {}
        self._trailing_cfg = self._strategy_cfg.get("trailing_stop", {}) or {}
        self._rebalance_threshold = float(
            self._strategy_cfg.get("rebalance_threshold", 0.10)
        )

        # Feed health
        self._feed_healthy = True
        # Broker REST health, measured on the 60-second position sync: the
        # only call that already runs on a timer, so the panel's API row costs
        # no extra request.  Before this it showed a hard-coded "✅ 0ms".
        self._api_healthy    = True
        self._api_latency_ms = 0.0
        # Whether the fill stream was alive at the last check, so its going
        # down is logged once rather than every sync.
        self._fill_stream_alive = True
        self._last_bar_ts: Optional[pd.Timestamp] = None
        # Wall-clock time the last bar was RECEIVED — staleness must be
        # measured on this, not on the bar's own timestamp (a daily bar is
        # stamped at the start of its trading day).
        self._last_bar_received_at: Optional[pd.Timestamp] = None
        # When the current regular session started, as observed by the feed
        # watchdog.  Staleness is counted from this, never from before it.
        self._market_open_since: Optional[pd.Timestamp] = None

        # Last time PositionTracker.sync() ran. Fills normally arrive via the
        # TradingStream WebSocket (subscribe_fills), updating state instantly —
        # but that stream can subscribe without error and then deliver nothing
        # (measured 2026-09-09: zero fill events for hours despite a clean
        # subscription), leaving _positions silently stuck at whatever it was
        # at startup. run() re-syncs from the broker on a fixed interval
        # regardless of the WebSocket's health, so that gap can't go unnoticed
        # again — this doesn't replace the WebSocket, it's the backstop for
        # when it goes quiet without saying so.
        self._last_position_sync: float = 0.0

        # Dashboard refresh counter + cached Dashboard instance (recreating
        # it every refresh resets the session uptime to 00:00:00)
        self._bar_count = 0
        self._dashboard = None
        self._dashboard_error_logged = False

        # Signal-generation pause flag (toggled by /pause and /resume commands)
        self._signals_paused = False

        # Dry-run position ledger — the broker never fills in dry-run, so the
        # simulated book lives here purely to drive the same position alerts
        # (opened / increased / reduced / closed with realised P&L) that real
        # fills produce.  symbol → {qty, avg, opened_at, regime}
        self._dry_book: Dict[str, dict] = {}
        self._dry_realised_today: float = 0.0

        # News / event entry filter (news.* in settings.yaml).  None while
        # news.enabled is false, which is the default: every hook below is
        # then a no-op.  See _init_news_filter().
        self._entry_filter = None
        self._news_feed    = None
        self._news_scorer  = None
        self._news_rows: Deque[dict] = collections.deque(maxlen=100)   # the filter's verdicts, newest last
        self._news_status: Dict[str, dict] = {}                         # source → last outcome
        self._news_ok: Dict[str, bool] = {}                             # source → was it usable last time
        self._news_warned: set = set()                                  # (session, source) already logged

        # Telegram notifier (optional — no-op if credentials absent)
        from monitoring.telegram_notifier import TelegramNotifier
        self.telegram = TelegramNotifier.from_env()

        if dry_run:
            logger.warning(
                "⚠️  DRY-RUN MODE — no orders sent to the broker; simulated "
                "fills are logged to logs/dry_run_trades.jsonl."
            )

    # ── Startup ───────────────────────────────────────────────────────────────

    def startup(self) -> None:
        """
        Full startup sequence (steps 1–8).

        Raises SystemExit on any fatal failure so main() gets a clean exit code.
        """
        logger.info("═══ regime-trader startup (%s) ═══",
                    "DRY-RUN" if self.dry_run else
                    ("PAPER" if self._broker_cfg.get("paper_trading", True) else "LIVE"))

        # ── 1. Connect + verify account ────────────────────────────────────────
        logger.info("[1/9] Connecting to Alpaca …")
        self._init_broker()

        # ── 2. Market hours ────────────────────────────────────────────────────
        logger.info("[2/9] Checking market hours …")
        self._check_market_hours()

        # ── 3. Load / train HMM ────────────────────────────────────────────────
        logger.info("[3/9] Loading HMM model …")
        self._load_or_train_hmm()

        # ── 3b. Pre-fill bar buffers with historical daily data ────────────────
        logger.info("[3b] Pre-filling bar buffers from yfinance …")
        self._prefill_bar_buffers()

        # ── 4. RiskManager ────────────────────────────────────────────────────
        logger.info("[4/9] Initialising RiskManager …")
        self._init_risk_manager()
        self._init_news_filter()

        # ── 5. PositionTracker sync ────────────────────────────────────────────
        logger.info("[5/9] Syncing positions from Alpaca …")
        self.position_tracker.sync()

        # ── 6. Recover snapshot ────────────────────────────────────────────────
        logger.info("[6/9] Checking for session recovery snapshot …")
        self._recover_snapshot()

        # ── 7. Backfill bar buffers ───────────────────────────────────────────
        logger.info("[7/9] Backfilling historical bars …")
        self._backfill_buffers()

        # ── 8. WebSocket feeds ────────────────────────────────────────────────
        logger.info("[8/9] Starting WebSocket data + trade-update feeds …")
        self._start_feeds()

        # ── 9. System online ──────────────────────────────────────────────────
        self._print_system_state()
        logger.info("[9/9] ✅  System online — waiting for bars …")

        # ── Telegram: wire callbacks, start, send online message ─────────────
        self.telegram.set_state_callback(self._get_bot_state)
        self.telegram.set_pause_callbacks(self._pause_signals, self._resume_signals)
        self.telegram.set_config(self.config)
        self.telegram.start()
        self._telegram_notify_system_online()
        self.telegram.schedule_daily_summary(self._get_bot_state)

    # ── Main loop ─────────────────────────────────────────────────────────────

    def run(self) -> None:
        """Block and process bars until _shutdown is set."""
        refresh_secs = self.config.get("monitoring", {}).get(
            "dashboard_refresh_seconds", 5
        )

        # Without a Rich Live context every refresh PRINTS a full panel into
        # the log stream, so the idle repaint is deliberately slower than the
        # configured refresh: it exists to keep the frame honest when no bar
        # is arriving, not to animate it.
        idle_refresh_secs = max(float(refresh_secs), _IDLE_DASHBOARD_REFRESH)
        last_refresh      = 0.0

        while not self._shutdown.is_set():
            self._maybe_sync_positions()

            try:
                bar = self._bar_queue.get(timeout=1.0)
            except queue.Empty:
                # No new bar — check feed health, update dashboard on timer
                self._check_feed_health()
                # The panel used to be redrawn from _process_bar() only, so a
                # feed that went quiet froze it on its last frame: the one
                # moment the "Data" indicator has something to say is the one
                # moment nothing repainted it.
                now = time.monotonic()
                if now - last_refresh >= idle_refresh_secs:
                    last_refresh = now
                    self._refresh_dashboard()
                continue

            try:
                self._process_bar(bar)
            except Exception:
                logger.exception("Unhandled error in _process_bar — saving state")
                self._save_snapshot_now()
                # Continue — don't kill the loop on a single bad bar
                time.sleep(0.1)

        logger.info("Main loop exited cleanly.")

    def _maybe_sync_positions(self) -> None:
        """Reconcile positions with the broker every _POSITION_SYNC_INTERVAL s.

        Independent of the fill WebSocket's health by design: that stream is
        the fast path when it works, this is what notices when it silently
        doesn't (see _POSITION_SYNC_INTERVAL's comment).
        """
        if self.position_tracker is None:
            return
        now = time.monotonic()
        if now - self._last_position_sync < _POSITION_SYNC_INTERVAL:
            return
        self._last_position_sync = now
        started = time.monotonic()
        try:
            self.position_tracker.sync()
        except Exception:
            self._api_healthy = False
            logger.exception("Periodic position sync failed")
        else:
            self._api_healthy    = True
            self._api_latency_ms = (time.monotonic() - started) * 1000.0
            # The sync is where the tracker learns the account's equity, so
            # it is also where the baselines it derives from it change.
            self._sync_equity_baselines()

        self._check_fill_stream()
        self._sync_stop_prices()
        self._close_excess_positions()

    def _check_fill_stream(self) -> None:
        """Restart the fill stream if its thread has died.

        This failure has now hidden twice — the stream was subscribed but
        never started, and nothing said so after the startup line scrolled
        away.  The 60-second sync keeps the book correct either way, so the
        only symptom was silence.  Checking here makes the state observable
        and, since start_streams() is idempotent, recoverable.
        """
        if self.alpaca_client is None or self.dry_run:
            return
        try:
            alive = bool(self.alpaca_client.stream_status().get("trade-stream"))
        except Exception:
            return
        if alive:
            self._fill_stream_alive = True
            return

        if self._fill_stream_alive:
            logger.warning(
                "Fill stream is down — fills are being reconstructed from this "
                "sync; attempting to restart it."
            )
            self._fill_stream_alive = False
        try:
            self.alpaca_client.start_streams()
            if self.alpaca_client.stream_status().get("trade-stream"):
                logger.info("Fill stream restarted.")
                self._fill_stream_alive = True
        except Exception as exc:
            logger.debug("Fill stream restart failed: %s", exc)

    def _sync_stop_prices(self) -> None:
        """Re-adopt the broker's live stop legs and mirror their prices.

        ``OrderExecutor._stop_order_ids`` is in-memory: a restart forgets
        every stop the bot placed while the legs stay live at Alpaca.  Until
        they are re-adopted ``modify_stop()`` has nothing to tighten and the
        dashboard prints "stop —" for positions that are in fact protected,
        which is the most misleading thing that panel can say.
        """
        if self.order_executor is None or self.position_tracker is None:
            return
        if self.dry_run:
            return
        try:
            stops = self.order_executor.sync_stop_orders()
        except Exception:
            logger.exception("Stop-order sync failed")
            return
        for sym, stop_price in stops.items():
            self.position_tracker.set_stop_price(sym, stop_price)

        self._repair_missing_stops()

    def _repair_missing_stops(self) -> None:
        """
        Re-protect shares whose stop leg has died since the last check.

        A bracket's stop leg inherits the parent's DAY time-in-force, so it
        expires at the closing bell while the shares live on.  ``modify_stop``
        repairs that, but it only runs off a new bar and bars stop at the
        bell: without this the book would sit unprotected from the close
        until the next session's first bar.

        The level restored is the one already tracked for the position — with
        no new bars there is nothing to recompute from, and reinstating what
        the strategy last chose is not the same thing as choosing anew.
        """
        if self.order_executor is None or self.position_tracker is None:
            return
        if self.dry_run:
            return

        levels = {
            sym: float(pos.stop_price)
            for sym, pos in self.position_tracker.positions.items()
            if pos.stop_price
        }
        if not levels:
            return
        try:
            self.order_executor.sweep_stop_coverage(levels)
        except Exception:
            logger.exception("Stop-coverage sweep failed")

    def _excess_close_candidates(self, positions: Dict[str, Any]) -> List[str]:
        """Symbols the excess-position rule would close next, worst P&L first.

        The single source of that decision: the closing loop acts on it and
        the dashboard shows it, so the panel can never name a different
        position than the one that actually goes.  Closes already in flight
        count toward the excess — their positions stay visible until the fill
        lands — and are never returned twice.
        """
        if not self._close_excess_by_pnl:
            return []

        open_positions = {
            sym: pos for sym, pos in positions.items()
            if float(getattr(pos, "qty", 0.0) or 0.0) > 0
        }
        needed = len(open_positions) - self._max_concurrent - len(self._closing)
        if needed <= 0:
            return []

        ranked = sorted(
            open_positions.values(),
            key=lambda p: float(getattr(p, "unrealised_pl_pct", 0.0) or 0.0),
        )
        return [p.symbol for p in ranked if p.symbol not in self._closing][:needed]

    def _close_excess_positions(self) -> None:
        """Close positions above ``max_concurrent``, worst P&L first.

        Every live strategy emits LONG only, so nothing in the per-bar loop
        ever closes a position — it can shrink one toward a target, and that
        is all.  A position over the cap (a fill the WebSocket missed, a
        manual trade, a re-entry storm) therefore stays open indefinitely and
        blocks every new entry with MAX_CONCURRENT_POSITIONS.

        Unrealised P&L picks the order: the deepest loser goes first.  Losers
        are the positions the concurrency cap exists to limit, and closing a
        winner to make room for an untested entry is the wrong trade.
        """
        if self.dry_run or not self._close_excess_by_pnl:
            return
        if self.order_executor is None or self.position_tracker is None:
            return
        if not _is_market_hours():
            return      # a market close outside RTH just gets rejected

        positions = {
            sym: pos
            for sym, pos in self.position_tracker.positions.items()
            if pos.qty > 0
        }
        # Anything that has actually gone is no longer "in flight"
        self._closing &= set(positions)

        targets = [
            positions[sym] for sym in self._excess_close_candidates(positions)
        ]

        for pos in targets:
            rec = self.order_executor.close_position(pos.symbol)
            if rec is None:
                # Retry this same symbol next cycle.  Falling through to the
                # next-worst position instead would close something that was
                # never selected — quite possibly a winner — because an
                # unrelated symbol's close request failed.
                logger.error(
                    "Excess-position close FAILED for %s — still %d position(s) "
                    "over the limit of %d, retrying next sync",
                    pos.symbol, len(positions) - self._max_concurrent,
                    self._max_concurrent,
                )
                continue

            self._closing.add(pos.symbol)
            logger.warning(
                "Excess position closed: %s  qty=%.4f  P&L=%.2f%%  "
                "(%d open > max_concurrent %d)",
                pos.symbol, pos.qty, pos.unrealised_pl_pct * 100,
                len(positions), self._max_concurrent,
            )
            self._record_event(
                "order",
                f"close {pos.symbol} qty={pos.qty:.4f} "
                f"P&L={pos.unrealised_pl_pct * 100:+.2f}% (over position limit)",
            )
            self.telegram.notify_order_executed(
                symbol     = pos.symbol,
                side       = "sell",
                quantity   = float(pos.qty),
                order_type = "market",
                trade_id   = str(rec.trade_id),
                price      = float(pos.current_price or 0.0),
                dry_run    = self.dry_run,
            )

    # ── Shutdown ──────────────────────────────────────────────────────────────

    def shutdown(self) -> None:
        """
        Graceful shutdown:
        * Close WebSocket connections.
        * Do NOT close positions (stops remain in place).
        * Save state_snapshot.json.
        * Print session summary.
        """
        logger.info("Shutting down …")
        self._shutdown.set()

        # Telegram: flush and stop sender thread
        self.telegram.stop()

        # Stop streams
        if self.market_data is not None:
            try:
                self.market_data.stop_stream()
            except Exception as exc:
                logger.warning("stop_stream error: %s", exc)

        # Cancel unfilled limit orders (stops stay — they're broker-side)
        if self.order_executor is not None:
            try:
                cancelled = self.order_executor.cancel_all_open_orders()
                if cancelled:
                    logger.info("Cancelled %d open orders on shutdown.", len(cancelled))
            except Exception as exc:
                logger.warning("cancel_all_open_orders error: %s", exc)

        # Save state
        self._save_snapshot_now()

        # Session summary
        self._print_session_summary()
        logger.info("Shutdown complete.")

    # ── Signal handling ───────────────────────────────────────────────────────

    def install_signal_handlers(self) -> None:
        """Register SIGINT / SIGTERM handlers that trigger graceful shutdown."""
        def _handler(signum, frame):  # noqa: ANN001
            logger.info("Signal %s received — initiating graceful shutdown.", signum)
            self._shutdown.set()

        signal.signal(signal.SIGINT,  _handler)
        signal.signal(signal.SIGTERM, _handler)

    # ── Private — startup helpers ─────────────────────────────────────────────

    def _init_broker(self) -> None:
        from broker.alpaca_client    import build_client_from_settings
        from broker.order_executor   import OrderExecutor
        from broker.position_tracker import PositionTracker
        from data.market_data        import MarketData

        self.alpaca_client = build_client_from_settings(
            self.config,
            skip_live_confirmation=False,
        )
        if not self.alpaca_client.health_check():
            logger.error("Alpaca health check FAILED — aborting startup.")
            sys.exit(1)

        account = self.alpaca_client.get_account()
        logger.info(
            "Account: id=%s  status=%s  equity=%.2f  paper=%s",
            account.get("id", "?"),
            account.get("status", "?"),
            account.get("equity", 0),
            self._broker_cfg.get("paper_trading", True),
        )

        self.market_data      = MarketData(self.alpaca_client, self.config)
        self.position_tracker = PositionTracker(self.alpaca_client, self.config)
        # Position lifecycle → Telegram alerts + event ring buffer.  Registered
        # here (not in _start_feeds) so REST-reconciled fills are covered too.
        self.position_tracker.set_trade_event_callback(self._on_trade_event)
        # order_executor wired after risk_manager is ready (step 4)

    def _check_market_hours(self) -> None:
        try:
            clock = self.alpaca_client.get_clock()
        except Exception as exc:
            # A courtesy check at startup — it decides whether to wait for the
            # open and what to log, nothing more.  On 2026-09-11 Alpaca served
            # 500s on /v2/clock for minutes and this killed the process on
            # every start, crash-looping with positions open: the one moment
            # the bot most needs to be running.  _is_market_hours() covers the
            # rest of the session from the local clock anyway.
            logger.warning(
                "Market clock unavailable (%s) — continuing without it; "
                "market hours fall back to the local estimate.", exc,
            )
            return
        now = pd.Timestamp.now(tz="UTC")
        logger.info(
            "Clock: is_open=%s  next_open=%s  next_close=%s",
            clock["is_open"],
            clock.get("next_open", "?"),
            clock.get("next_close", "?"),
        )
        if not clock["is_open"]:
            next_open = clock.get("next_open")
            if next_open:
                wait = (pd.Timestamp(next_open) - now).total_seconds()
                if wait > 0:
                    if wait > 3600:
                        logger.warning(
                            "Market closed; next open in %.1f hours — consider "
                            "running --backtest or waiting until market open.",
                            wait / 3600,
                        )
                    else:
                        logger.info(
                            "Market opens in %.0f minutes — waiting …", wait / 60
                        )
                        self._sleep_until_open(wait)
            else:
                logger.warning("Market closed and next_open unknown — proceeding anyway.")

    def _sleep_until_open(self, wait_secs: float) -> None:
        """Wait until market open, checking shutdown every 30 s."""
        deadline = time.monotonic() + wait_secs
        while time.monotonic() < deadline and not self._shutdown.is_set():
            remaining = deadline - time.monotonic()
            logger.info("Waiting for market open … %.0f min remaining", remaining / 60)
            self._shutdown.wait(timeout=min(30.0, remaining))

    def _load_or_train_hmm(self) -> None:
        from core.hmm_engine        import HMMEngine
        from core.regime_strategies import RegimeStrategies
        from data.feature_engineering import FeatureEngineer

        source = str(self._hmm_cfg.get("regime_source", "hmm")).lower()
        if source != "hmm":
            raise RuntimeError(
                f"hmm.regime_source={source!r} is back-test only — the live loop runs the HMM"
            )
        self.feature_eng = FeatureEngineer(self.config)
        self.hmm_engine  = HMMEngine(self.config.get("hmm", {}))

        base_path = _latest_model_path()
        loaded    = False

        # trend_core never reads the regime, and never reaches the weekly
        # retrain: any saved model will do, rather than a refit at every start.
        if base_path and (_model_is_fresh(base_path) or getattr(self, "_trend_cfg", None) is not None):
            try:
                self.hmm_fit_result = self.hmm_engine.load_model(str(base_path))
                self._last_train_date = utcfromtimestamp(
                    Path(f"{base_path}.pkl").stat().st_mtime
                ).date()
                logger.info("Loaded HMM model from %s.pkl  (n_states=%d)",
                            base_path, self.hmm_fit_result.n_states)
                loaded = True
            except Exception as exc:
                logger.warning("Failed to load cached model: %s — retraining.", exc)

        if not loaded:
            self._train_hmm()

        # Initialise strategy layer with fitted regime_infos
        self.regime_strats = RegimeStrategies(self.config, self.symbols)
        self.regime_strats.initialise(self.hmm_fit_result.regime_infos)

        from core.regime_strategies import StrategyOrchestrator
        self.orchestrator = StrategyOrchestrator(
            self.config, self.hmm_fit_result.regime_infos, self.symbols
        )

    def _train_hmm(self) -> None:
        """Fetch historical bars, compute features, and fit the HMM."""
        logger.info("Training HMM on historical data …")
        min_bars = self._hmm_cfg.get("min_train_bars", 252)
        # Fetch 2 years + buffer to give the feature windows enough data
        lookback = max(min_bars + 300, 800)
        primary  = self.symbols[0]

        try:
            bar_data = self.market_data.fetch_history(
                symbols       = [primary],
                lookback_bars = lookback,
                timeframe     = self._broker_cfg.get("timeframe", "1Day"),
            )
            bars = _bars_for_symbol(bar_data.df, primary)
        except Exception as exc:
            logger.warning("Alpaca history fetch failed: %s — trying yfinance …", exc)
            bars = self._fetch_history_yfinance(primary, lookback)
            if bars.empty:
                logger.error("yfinance fallback also failed — using synthetic data.")
                bars = _bars_for_symbol(
                    _generate_synthetic_bars([primary], None, None), primary
                )

        if bars.empty or len(bars) < min_bars:
            logger.error(
                "Insufficient bars for HMM training: got %d, need %d.",
                len(bars), min_bars,
            )
            sys.exit(1)

        # Build feature matrix
        fs = self.feature_eng.build_features(bars, symbol=primary)
        X  = fs.df[self.feature_eng.HMM_FEATURES].dropna()

        if len(X) < min_bars:
            logger.error(
                "Feature matrix too short after dropna: %d rows.", len(X)
            )
            sys.exit(1)

        logger.info("Fitting HMM on %d bars × %d features …", len(X), len(X.columns))
        self.hmm_fit_result = self.hmm_engine.fit(X, feature_names=self.feature_eng.HMM_FEATURES)

        # Persist model
        save_path = _model_save_path()
        self.hmm_engine.save_model(save_path)
        self._last_train_date = datetime.date.today()
        logger.info(
            "HMM trained: n_states=%d  BIC=%.2f  saved=%s",
            self.hmm_fit_result.n_states, self.hmm_fit_result.bic, save_path,
        )

    def _fetch_history_yfinance(self, symbol: str, lookback_bars: int) -> pd.DataFrame:
        """
        Fetch historical daily bars via yfinance (free, no subscription needed).
        Returns a DataFrame indexed by timestamp with OHLCV columns, or empty df on error.
        """
        try:
            import yfinance as yf
            # lookback_bars are trading days; multiply by 1.6 for calendar days
            calendar_days = int(lookback_bars * 1.6) + 30
            end   = pd.Timestamp.now(tz="UTC")
            start = end - pd.Timedelta(days=calendar_days)
            logger.info(
                "yfinance: downloading %s from %s to %s …",
                symbol, start.date(), end.date(),
            )
            df = yf.download(
                symbol,
                start    = start.strftime("%Y-%m-%d"),
                end      = end.strftime("%Y-%m-%d"),
                interval = "1d",
                auto_adjust = True,
                progress = False,
            )
            if df.empty:
                logger.warning("yfinance: empty response for %s", symbol)
                return pd.DataFrame()

            # Normalise columns to lowercase
            df.columns = [c.lower() if isinstance(c, str) else c[0].lower() for c in df.columns]
            df.index   = pd.to_datetime(df.index, utc=True)
            df.index.name = "timestamp"
            logger.info("yfinance: got %d bars for %s", len(df), symbol)
            return df
        except Exception as exc:
            logger.error("yfinance fetch failed for %s: %s", symbol, exc)
            return pd.DataFrame()

    def _prefill_bar_buffers(self) -> None:
        """
        Pre-fill _bar_buffers with the last _BAR_BUFFER_SIZE daily bars for
        every symbol using yfinance, so the HMM can start generating signals
        immediately without waiting 252+ trading days.
        """
        try:
            import yfinance as yf
        except ImportError:
            logger.warning("yfinance not installed — bar buffers will fill gradually.")
            return

        needed = _FEATURE_MIN_BARS + 50   # a bit extra for safety
        calendar_days = int(needed * 1.6) + 30

        end   = pd.Timestamp.now(tz="UTC")
        start = end - pd.Timedelta(days=calendar_days)

        logger.info(
            "Pre-filling bar buffers: %d symbols × ~%d bars from yfinance …",
            len(self.symbols), needed,
        )

        for sym in self.symbols:
            try:
                df = yf.download(
                    sym,
                    start       = start.strftime("%Y-%m-%d"),
                    end         = end.strftime("%Y-%m-%d"),
                    interval    = "1d",
                    auto_adjust = True,
                    progress    = False,
                )
                if df.empty:
                    logger.warning("Pre-fill: no data for %s", sym)
                    continue

                # Normalise columns
                df.columns = [
                    c.lower() if isinstance(c, str) else c[0].lower()
                    for c in df.columns
                ]
                df.index = pd.to_datetime(df.index, utc=True)

                # Keep last _BAR_BUFFER_SIZE rows
                df = df.tail(_BAR_BUFFER_SIZE)

                for ts, row in df.iterrows():
                    self._bar_buffers[sym].append({
                        "symbol":    sym,
                        "timestamp": _daily_bar_key(ts),
                        "open":      float(row.get("open",   0)),
                        "high":      float(row.get("high",   0)),
                        "low":       float(row.get("low",    0)),
                        "close":     float(row.get("close",  0)),
                        "volume":    float(row.get("volume", 0)),
                    })

                logger.info(
                    "Pre-filled %s: %d bars (last close=%.2f)",
                    sym, len(self._bar_buffers[sym]),
                    df["close"].iloc[-1] if "close" in df.columns else 0,
                )

            except Exception as exc:
                logger.warning("Pre-fill failed for %s: %s", sym, exc)

        logger.info("Bar buffer pre-fill complete.")

    def _init_risk_manager(self) -> None:
        from core.risk_manager import RiskManager
        from broker.order_executor import OrderExecutor

        self.risk_manager    = RiskManager(self.config)
        self.circuit_breaker = self.risk_manager.circuit_breaker  # already created internally
        self.order_executor = OrderExecutor(
            self.alpaca_client, self.risk_manager, self.config,
            dry_run=self.dry_run,
        )
        # Persistent liquidation hook: EVERY CircuitBreaker.update() call
        # (validate_signal, fill handler, main loop) triggers forced close on
        # halt — not only the main-loop call that used to pass a callback.
        self.circuit_breaker.set_force_close_callback(self._force_close_positions)

    # ── News / event entry filter ─────────────────────────────────────────────

    def _init_news_filter(self) -> None:
        """
        Build the entry filter (``news.*``) and start the thread that keeps
        its cache fresh.  Never fatal: with the filter broken or off the bot
        trades exactly as before.

        The split is deliberate.  The refresh thread is the only thing that
        talks to a news source; the trading loop only ever READS the disk
        cache through the filter.  A source that hangs, throttles or dies can
        therefore cost the loop neither time nor an exception — and the
        filter itself is consulted in one place only, the session plan, where
        a failure leaves the signal untouched.  Stops, trailing ratchets,
        exits and the circuit breakers never go near it.
        """
        try:
            from core.news_filter import EntryFilter
            from data.news_feed import NewsFeed
            feed = NewsFeed.from_config(self.config)
            flt  = EntryFilter.from_config(self.config, feed=feed)
        except Exception as exc:
            logger.error("News filter could not be set up (%s) — trading without it.", exc)
            return
        if flt is None:
            logger.info("News / event filter: off (news.enabled is false).")
            return

        self._entry_filter, self._news_feed = flt, feed
        s = flt.settings
        logger.warning(
            "News / event filter: ON — %s; calendar=%s sentiment=%s action=%s",
            "ENFORCED" if s.enforce else "shadow mode (verdicts are logged, never acted on)",
            s.calendar_enabled, s.sentiment_enabled, s.action,
        )
        minutes  = float((self.config.get("news") or {}).get("refresh_minutes", 30) or 30)
        interval = max(5.0, minutes) * 60.0

        def _loop() -> None:
            while not self._shutdown.is_set():
                self._refresh_news_once()
                self._shutdown.wait(interval)

        threading.Thread(target=_loop, name="news-refresh", daemon=True).start()

    def _refresh_news_once(self) -> None:
        """One pass of the news-refresh thread: fetch, score, note what is down.  Never raises."""
        feed, flt = self._news_feed, self._entry_filter
        if feed is None or flt is None:
            return
        try:
            now    = pd.Timestamp.now(tz="UTC")
            needed = flt.sources_needed(self.symbols)
            status = feed.refresh(
                self.symbols, now - pd.Timedelta(days=5), now,
                sources=[n for n in ("alpaca_news", "sec_edgar", "finnhub") if n in needed],
            )
            if "news_sentiment" in needed:
                status["news_sentiment"] = self._score_new_headlines(now)
            self._note_news_status(status, needed)
        except Exception as exc:
            logger.error("News refresh failed: %s", exc)

    def _score_new_headlines(self, now: pd.Timestamp) -> dict:
        """
        Score the headlines the sentiment rule will read, with the model
        already on disk (a download does not belong in a trading process:
        ``python tools/news_cache.py … --score`` fetches it once).
        """
        stamp = now.isoformat(timespec="seconds")
        out   = {"name": "news_sentiment", "configured": True, "ok": True,
                 "checked_at": stamp, "last_ok": stamp, "error": ""}
        try:
            from data.news_sentiment import FinBertScorer, score_symbol
            if self._news_scorer is None:
                self._news_scorer = FinBertScorer(local_only=True, threads=2).load()
            flt = self._entry_filter
            for sym in self.symbols:
                score_symbol(self._news_feed, flt.scores, self._news_scorer, sym,
                             now - pd.Timedelta(days=5), now, flt.settings.max_symbols)
        except Exception as exc:
            out.update({"ok": False, "last_ok": None, "error": str(exc)[:300]})
        return out

    def _note_news_status(self, status: Dict[str, dict], needed: set) -> None:
        """
        Remember what each source came to and say so when one the filter
        needs goes down or comes back — once per change, in the log, in the
        event feed and on Telegram.
        """
        for name in sorted(needed):
            st  = status.get(name) or {}
            ok  = bool(st.get("ok")) and bool(st.get("configured", True))
            was = self._news_ok.get(name)
            self._news_ok[name] = ok
            if ok and was is False:
                logger.info("News source %s is back.", name)
                self._record_event("news", f"source {name} is back")
                self.telegram.notify_news_source(name, True, "")
            elif not ok and was is not False:
                error = str(st.get("error") or ("not configured" if not st.get("configured", True)
                                                else "no answer"))
                logger.warning(
                    "News source %s is DOWN (%s) — the filter stands aside for the rules "
                    "that need it; trading continues without them.", name, error,
                )
                self._record_event("news", f"source {name} down: {error}")
                self.telegram.notify_news_source(name, False, error)
        self._news_status = status

    def _annotate_news(self, sym: str, signals: list, decision_day, session: pd.Timestamp) -> bool:
        """
        Ask the entry filter about ``sym``'s signals for this session and
        record what it said.  Returns True when it forbids a NEW entry — the
        symbol then sits the session out and gets no slot in the plan.

        Returns False, and leaves the signals alone, when the filter is off
        or fails: a broken filter must never stop a trade, let alone an exit.
        """
        flt = getattr(self, "_entry_filter", None)
        if flt is None or not signals:
            return False
        try:
            from core.news_filter import entry_blocked
            pos  = self.position_tracker.positions.get(sym) if self.position_tracker else None
            held = pos is not None and float(getattr(pos, "qty", 0.0) or 0.0) > 0
            rows = flt.annotate(signals, decision_day, session, held=[sym] if held else [])
        except Exception as exc:
            logger.error("News filter failed for %s (%s) — signals left as they are.", sym, exc)
            return False
        for row in rows:
            self._on_news_verdict(row)
        return (not held) and any(entry_blocked(sg) for sg in signals)

    def _on_news_verdict(self, row: dict) -> None:
        """Log one verdict of the filter everywhere an operator looks.  Never raises."""
        try:
            row = {**row, "time": utcnow().isoformat(timespec="seconds"), "mode": self._mode_label()}
            self._news_rows.append(row)
            try:
                from monitoring.web_dashboard import append_news_filter
                append_news_filter(row)
            except Exception as exc:
                logger.debug("News filter log append failed: %s", exc)

            symbol, session = row.get("symbol", "?"), row.get("exec_session", "?")
            if row.get("action") in ("block", "scale"):
                enforced = bool(row.get("enforced"))
                verb = {"block": "held back", "scale": "sized down"}[row["action"]]
                if not enforced:
                    verb = f"would be {verb} (shadow mode — nothing changed)"
                target = "add" if row.get("held") else "entry"
                logger.info("NEWS FILTER  %s %s %s for session %s — %s",
                            symbol, target, verb, session, row.get("reasons", ""))
                self._record_event("news", f"{symbol} {target} {verb}: {row.get('reasons', '')}")
                self.telegram.notify_news_filter(
                    symbol=symbol, action=str(row["action"]), reasons=str(row.get("reasons", "")),
                    enforced=enforced, held=bool(row.get("held")), dry_run=self.dry_run,
                )
            for source in filter(None, str(row.get("unavailable") or "").split(",")):
                key = (session, source)
                if key not in self._news_warned:
                    self._news_warned.add(key)
                    logger.warning(
                        "News filter: %s could not vouch for session %s (first seen on %s) — "
                        "that rule did not act; the signal goes on without it.",
                        source, session, symbol,
                    )
        except Exception as exc:
            logger.debug("News verdict logging failed: %s", exc)

    def _news_block(self) -> dict:
        """What the filter is, what it is waiting for and what it stopped — for the snapshot."""
        flt = getattr(self, "_entry_filter", None)
        if flt is None:
            return {"enabled": False}
        try:
            s      = flt.settings
            today  = _ny_today()
            needed = flt.sources_needed(self.symbols)
            status = self._news_status or (self._news_feed.status() if self._news_feed else {})
            sources = [
                {"name": name, "needed": name in needed,
                 "configured": bool(st.get("configured", True)), "ok": st.get("ok"),
                 "last_ok": st.get("last_ok"), "error": str(st.get("error") or "")}
                for name, st in sorted(status.items())
            ]
            return {
                "enabled":  True,
                "enforce":  bool(s.enforce),
                "action":   s.action,
                "rules":    {"calendar": bool(s.calendar_enabled), "sentiment": bool(s.sentiment_enabled)},
                "sources":  sources,
                "upcoming": flt.upcoming(today, sessions=5, symbols=self.symbols)[:15],
                "today":    [r for r in self._news_rows if r.get("exec_session") == str(today.date())],
                "recent":   list(self._news_rows)[-20:],
            }
        except Exception as exc:
            logger.debug("News block failed: %s", exc)
            return {"enabled": True, "error": str(exc)[:200]}

    def _recover_snapshot(self) -> None:
        snap = _load_snapshot()
        if snap is None:
            logger.info("No state snapshot found — fresh session.")
            return
        self._daily_trades       = int(snap.get("daily_trades",       0))
        # The daily trade counter only carries over a same-day restart —
        # a snapshot from a previous session date must not eat into today's
        # max_daily_trades budget.
        snap_date = snap.get("trading_date")
        # Realised P&L carries over a same-day restart for the same reason the
        # trade counter does, and is dropped on a new session date for the same
        # reason too.
        self._realised_before_restart = float(snap.get("realised_today", 0.0) or 0.0)
        if snap_date != str(datetime.date.today()):
            self._daily_trades = 0
            self._realised_before_restart = 0.0

        # The event feed is written to the snapshot but was never read back, so
        # every restart wiped the operator's record of what the bot had just
        # done — including the exits it is the main surface for.  Events carry
        # their own timestamps, so they are restored whatever the session date:
        # a panel that is empty every morning teaches you not to look at it.
        for ev in (snap.get("recent_events") or []):
            if isinstance(ev, dict):
                self._recent_events.append(ev)
        # Stop-outs carry their own session, so a restart inside a cooldown
        # keeps holding the name back.
        for sym, rec in (snap.get("stop_outs") or {}).items():
            try:
                self._stop_outs[sym] = (pd.Timestamp(rec[0]), float(rec[1]))
            except (TypeError, ValueError, IndexError):
                continue
        # Baselines to work from until PositionTracker has asked the broker
        # for the account's equity and seeded its own — see
        # _sync_equity_baselines(), which takes over from the first sync on.
        self._daily_open_equity  = float(snap.get("daily_open_equity",  0.0))
        self._weekly_open_equity = float(snap.get("weekly_open_equity", 0.0))
        self._peak_equity        = float(snap.get("peak_equity",        0.0))
        self._last_regime_name   = snap.get("current_regime", "UNKNOWN")
        rd = snap.get("last_train_date")
        if rd:
            try:
                self._last_train_date = datetime.date.fromisoformat(rd)
            except ValueError:
                pass
        self._restore_tracker_baselines(snap)
        logger.info(
            "Recovered snapshot: regime=%s  daily_trades=%d  peak_equity=%.2f",
            self._last_regime_name, self._daily_trades, self._peak_equity,
        )

    def _restore_tracker_baselines(self, snap: dict) -> None:
        """
        Give PositionTracker back the equity baselines it had before the restart.

        sync() seeds all three from the broker's account equity whenever they
        are still 0.0 — which is every process start — so a restart silently
        rebased the denominators the CircuitBreaker measures against: a
        drawdown in progress read as 0 from the restart on, and the real peak
        was forgotten.  The tell was in plain sight in every snapshot written
        after a restart: all three baselines identical and equal to that
        moment's equity.

        Three rules decide what may come back:

        * the daily baseline only for a restart on the same trading date —
          yesterday's open is not today's;
        * the weekly one only inside the same ISO week, for the same reason;
        * the peak always, because that is what "drawdown from peak" means.

        Each is then clamped to leave ``_BASELINE_HALT_MARGIN`` under its own
        halt threshold.  Every HALT level closes all positions, so an
        unverified number from a file must not be able to liquidate the book
        at startup; it may bring the breaker right up to the line, and the
        next bar that continues the drawdown fires it for real.
        """
        tracker = getattr(self, "position_tracker", None)
        if tracker is None or not hasattr(tracker, "restore_baselines"):
            return
        equity = float(getattr(tracker, "_equity", 0.0) or 0.0)
        if equity <= 0:
            logger.warning(
                "Equity baselines not restored: broker equity unknown "
                "(the tracker has not synced)."
            )
            return

        snap_date = None
        try:
            snap_date = datetime.date.fromisoformat(str(snap.get("trading_date")))
        except (TypeError, ValueError):
            pass
        today = datetime.date.today()
        risk  = self._risk_cfg if isinstance(getattr(self, "_risk_cfg", None), dict) else {}

        plan = {
            "daily": (
                snap.get("daily_open_equity"),
                snap_date == today,
                float(risk.get("daily_dd_halt", 0.03)),
            ),
            "weekly": (
                snap.get("weekly_open_equity"),
                bool(snap_date) and snap_date.isocalendar()[:2] == today.isocalendar()[:2],
                float(risk.get("weekly_dd_halt", 0.07)),
            ),
            "peak": (
                snap.get("peak_equity"),
                True,
                float(risk.get("max_dd_from_peak", 0.10)),
            ),
        }

        restored: Dict[str, float] = {}
        for name, (raw, applies, halt) in plan.items():
            try:
                value = float(raw or 0.0)
            except (TypeError, ValueError):
                continue
            if value <= 0 or not applies:
                continue
            cap = equity / max(1e-9, 1.0 - max(0.0, halt - _BASELINE_HALT_MARGIN))
            if value > cap:
                logger.warning(
                    "Restored %s baseline %.2f would put the breaker at or past "
                    "its %.1f%% halt on a snapshot alone — clamped to %.2f.",
                    name, value, halt * 100, cap,
                )
                value = cap
            restored[name] = value

        if not restored:
            return
        try:
            tracker.restore_baselines(**restored)
        except Exception as exc:
            logger.error("Restoring equity baselines failed: %s", exc)
            return
        self._sync_equity_baselines()
        logger.info(
            "Equity baselines restored from snapshot: %s (broker equity %.2f).",
            ", ".join(f"{k}={v:.2f}" for k, v in sorted(restored.items())), equity,
        )

    def _backfill_buffers(self) -> None:
        """
        Pre-fill the rolling bar buffers with historical bars.

        Without this, signal generation would only start after
        ``_FEATURE_MIN_BARS`` live bars have arrived — with a 1Day timeframe
        that means roughly a year of uptime before the first signal.
        """
        timeframe = self._broker_cfg.get("timeframe", "1Day")
        for sym in self.symbols:
            try:
                bar_data = self.market_data.fetch_history(
                    symbols       = [sym],
                    lookback_bars = _BAR_BUFFER_SIZE,
                    timeframe     = timeframe,
                )
                bars = _bars_for_symbol(bar_data.df, sym)
            except Exception as exc:
                logger.warning("Backfill failed for %s: %s — buffer starts empty.", sym, exc)
                continue

            if bars.empty:
                logger.warning("Backfill returned no bars for %s.", sym)
                continue

            buf         = self._bar_buffers[sym]
            alpaca_rows = bars.tail(_BAR_BUFFER_SIZE)

            # NEVER mix price sources in one buffer: yfinance pre-fill data is
            # adjusted, Alpaca is not.  Replace the pre-fill wholesale when the
            # Alpaca history is at least as complete; otherwise keep the
            # pre-fill untouched and skip the partial Alpaca data.
            if len(alpaca_rows) < len(buf):
                logger.warning(
                    "Backfill for %s returned %d bars < %d already pre-filled — "
                    "keeping pre-fill data (no source mixing).",
                    sym, len(alpaca_rows), len(buf),
                )
                continue
            buf.clear()

            for ts, row in alpaca_rows.iterrows():
                buf.append({
                    "symbol":    sym,
                    "timestamp": (_daily_bar_key(ts) if timeframe == "1Day"
                                  else pd.Timestamp(ts)),
                    "open":      float(row.get("open",   0)),
                    "high":      float(row.get("high",   0)),
                    "low":       float(row.get("low",    0)),
                    "close":     float(row.get("close",  0)),
                    "volume":    float(row.get("volume", 0)),
                })
            ready = len(buf) >= _FEATURE_MIN_BARS
            logger.info(
                "Backfilled %d bars for %s — %s",
                len(buf), sym,
                "signal pipeline READY" if ready
                else f"warming up ({len(buf)}/{_FEATURE_MIN_BARS})",
            )

    def _start_feeds(self) -> None:
        """Subscribe to bar data and trade-update streams.

        Strategy:
        - 1Day timeframe  → REST polling every 60 s (no WebSocket needed,
          avoids Alpaca's 1-connection-per-feed limit on free/paper accounts).
        - Intraday        → WebSocket with automatic reconnect.
        - Trade fills     → WebSocket where possible; silently degraded to
          REST reconciliation on connect-limit errors.
        """
        timeframe = self.config.get("broker", {}).get("timeframe", "1Day")

        if timeframe == "1Day":
            logger.info(
                "timeframe=1Day: using REST polling (60 s) instead of WebSocket."
            )
            self._start_rest_bar_poller()
        else:
            # Intraday — use WebSocket
            def _on_bar(bar: dict) -> None:
                sym = bar.get("symbol", "")
                if sym in self.symbols:
                    try:
                        self._bar_queue.put_nowait(bar)
                    except queue.Full:
                        logger.warning("Bar queue full — dropping bar for %s", sym)

            def _on_quote(q: dict) -> None:
                pass

            self.market_data.start_stream(
                symbols  = self.symbols,
                on_bar   = _on_bar,
                on_quote = _on_quote,
            )

        # Fill / trade-update stream — optional; degrade gracefully on error
        try:
            self.position_tracker.subscribe_fills(
                circuit_breaker  = self.circuit_breaker,
                on_fill_callback = self.order_executor.on_fill,
            )
            # Subscribing only registers the handler; this is what runs the
            # socket.  It used to be called from MarketData.start_stream(),
            # which runs on intraday timeframes only — so with timeframe=1Day
            # the stream was subscribed and never started, and no fill has
            # ever been delivered in this configuration.  start_streams() is
            # idempotent, so the intraday path calling it too is harmless.
            self.alpaca_client.start_streams()
            status = self.alpaca_client.stream_status()
            if not status.get("trade-stream"):
                logger.warning(
                    "Trade-update stream did not start — fills will be "
                    "reconstructed from the 60-second position sync instead."
                )
            else:
                logger.info("Fill stream running: %s", status)
        except Exception as exc:
            logger.warning(
                "Trade-update stream unavailable (%s). "
                "Fill state will be reconciled via REST on each bar.", exc
            )

    def _start_rest_bar_poller(self) -> None:
        """Background thread: fetch latest complete daily bar per symbol every 5 min.

        Uses the Alpaca REST bars endpoint (same one as backfill, so
        timestamps match the buffered history) as primary source; falls back
        to yfinance, then to Alpaca's get_latest_bar, on error.

        Deduplicates by timestamp+close so the same trading day is never
        queued twice, while still picking up in-place updates to today's
        still-evolving daily bar — this eliminates the intraday regime-flicker
        caused by processing many slightly-updated intraday bars as if they
        were independent daily bars.
        """
        _last_ts:    Dict[str, Any]   = {}
        _last_close: Dict[str, float] = {}
        timeframe = self._broker_cfg.get("timeframe", "1Day")

        def _fetch_daily_bar(sym: str) -> Optional[dict]:
            """Latest TRUE daily bar (same endpoint as backfill, so timestamps
            match the buffered history).  get_latest_bar would return a
            1-minute bar, which must never be appended to a daily buffer."""
            start = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
            df = self.alpaca_client.get_bars([sym], "1Day", start=start)
            if df.empty:
                return None
            df  = _bars_for_symbol(df, sym)
            row = df.iloc[-1]
            return {
                "symbol":    sym,
                "timestamp": pd.Timestamp(df.index[-1]),
                "open":      float(row.get("open",   0)),
                "high":      float(row.get("high",   0)),
                "low":       float(row.get("low",    0)),
                "close":     float(row.get("close",  0)),
                "volume":    float(row.get("volume", 0)),
            }

        def _get_bar_yfinance(sym: str) -> Optional[dict]:
            """Fallback: latest complete daily bar via yfinance, used when
            the Alpaca REST call fails (e.g. feed outage or rate limit)."""
            try:
                import yfinance as yf
                hist = yf.download(
                    sym,
                    period      = "5d",
                    interval    = "1d",
                    auto_adjust = True,
                    progress    = False,
                )
                if hist.empty:
                    return None
                row = hist.iloc[-1]
                ts  = pd.Timestamp(hist.index[-1])
                if ts.tzinfo is None:
                    ts = ts.tz_localize("America/New_York").tz_convert("UTC")
                cols = {c.lower() if isinstance(c, str) else c[0].lower(): c for c in hist.columns}
                return {
                    "symbol":    sym,
                    "timestamp": ts,
                    "open":      float(row[cols.get("open",  "Open")]),
                    "high":      float(row[cols.get("high",  "High")]),
                    "low":       float(row[cols.get("low",   "Low")]),
                    "close":     float(row[cols.get("close", "Close")]),
                    "volume":    float(row[cols.get("volume","Volume")]),
                }
            except Exception as exc:
                logger.debug("yfinance latest bar failed for %s: %s", sym, exc)
                return None

        def _poll() -> None:
            while not self._shutdown.is_set():
                for sym in self.symbols:
                    try:
                        if timeframe == "1Day":
                            bar = _fetch_daily_bar(sym)
                            if bar is None:
                                bar = _get_bar_yfinance(sym)
                        else:
                            bar = self.market_data.get_latest_bar(sym)
                        if bar is None or bar.get("timestamp") is None:
                            continue
                        ts = pd.Timestamp(bar["timestamp"])
                        bar["timestamp"] = ts
                        # Skip only if neither the bar nor its close moved:
                        # today's daily bar keeps evolving intraday and the
                        # buffer replaces the same-timestamp entry in place.
                        if _last_ts.get(sym) == ts and _last_close.get(sym) == bar["close"]:
                            continue
                        _last_ts[sym]    = ts
                        _last_close[sym] = bar["close"]
                        try:
                            self._bar_queue.put_nowait(bar)
                            logger.debug("REST poll: bar update for %s @ %s", sym, ts)
                        except queue.Full:
                            logger.warning("Bar queue full — dropping bar for %s", sym)
                    except Exception as exc:
                        logger.warning("REST poll error for %s: %s", sym, exc)
                # poll every 5 minutes — daily bars change only once per day
                self._shutdown.wait(300.0)

        t = threading.Thread(target=_poll, name="rest-bar-poller", daemon=True)
        t.start()
        logger.info(
            "REST bar poller started — polling %d symbols every 5 min (Alpaca daily bars, yfinance fallback).",
            len(self.symbols),
        )

    # ── Private — bar processing pipeline (11 steps) ─────────────────────────

    def _process_bar(self, bar: dict) -> None:
        """
        Full per-bar pipeline.  Called on the main thread for every WebSocket bar.

        Steps
        -----
        1.  Append bar to rolling buffer.
        2.  Compute features (no-lookahead, rolling window).
        3.  Forward-algorithm HMM prediction.
        4.  Regime stability check (3-bar persistence, inside HMMEngine).
        5.  Flicker-rate check → uncertainty mode flag.
        6.  Generate signals via StrategyOrchestrator.
        7.  For each signal: validate → execute (or log rejection).
        8.  Update trailing stops per new regime.
        9.  Circuit-breaker check.
        10. Dashboard refresh.
        11. Weekly retrain check.
        """
        sym       = bar.get("symbol", "")
        ts        = bar.get("timestamp", pd.Timestamp.now(tz="UTC"))
        close     = float(bar.get("close", 0))

        if not sym or close <= 0:
            return

        self._last_bar_ts          = pd.Timestamp(ts)
        self._last_bar_received_at = pd.Timestamp.now(tz="UTC")
        self._feed_healthy = True

        # ── 0. Daily / weekly counter rollover ────────────────────────────────
        self._roll_session_counters(pd.Timestamp(ts))

        # ── 1. Buffer ─────────────────────────────────────────────────────────
        # Daily bars are keyed by DATE so a same-day bar from any source
        # (Alpaca poller, yfinance fallback, backfill) replaces the last
        # entry instead of duplicating the trading day.
        daily = self._broker_cfg.get("timeframe", "1Day") == "1Day"
        if daily:
            ts_key = _daily_bar_key(ts)
            bar["timestamp"] = ts_key
        else:
            ts_key = pd.Timestamp(ts)
        buf = self._bar_buffers[sym]
        new_bar = not (buf and pd.Timestamp(buf[-1].get("timestamp")) == ts_key)
        if new_bar:
            buf.append(bar)
        else:
            buf[-1] = bar
        buf_len = len(buf)

        # Update price in PositionTracker.  An in-place update of today's
        # daily bar is not a new bar: counting it made holding_bars tick
        # ~78 times a session.
        self.position_tracker.update_prices({sym: close})
        if new_bar:
            self.position_tracker.increment_holding_bars(sym)

        # strategy.mode trend_core: the moving-average rule replaces steps
        # 2-9 entirely — no HMM, no risk sizing, no stops, no circuit-breaker
        # pass from here (its thresholds live in the profile).
        if getattr(self, "_trend_cfg", None) is not None:
            self._trend_core_step(ts_key)
            self._bar_count += 1
            if self._bar_count % 5 == 0:
                self._refresh_dashboard()
                self._save_snapshot_now()
            return

        # Not enough bars yet for features
        if buf_len < _FEATURE_MIN_BARS:
            if buf_len % 50 == 0:
                logger.info(
                    "Warming up bar buffer for %s: %d/%d",
                    sym, buf_len, _FEATURE_MIN_BARS,
                )
            return

        # ── 2-5. Market regime — computed on the PRIMARY symbol ONLY ─────────
        # The HMM is trained on the primary symbol's features; evaluating it
        # on other symbols' features would score mismatched emission
        # distributions.  The backtester likewise derives the regime from the
        # primary alone.  The market-level regime is cached here and applied
        # to every symbol's signals below.
        #
        # With daily bars the poller re-delivers today's UNFINISHED bar every
        # time its close moves, i.e. every 5 minutes.  Running the regime and
        # the signals on it re-sized every position ~78 times a session, and
        # the portfolio-risk cap — size = budget ÷ (price − stop)/price, with
        # the stop all but fixed — turned every 0.6% wiggle into a ~25% target
        # change: measured 2026-09-30, GOOGL bought and sold back nine times
        # between 349 and 352 and the 20-trade budget was gone by midday.  The
        # HMM also scored half a day's volume as if it were a whole day's.
        # The backtester decides on bar N's close and trades at N+1's open, so
        # live now does the same: once per session, on completed bars only.
        primary = self.symbols[0]
        if daily:
            self._refresh_daily_regime(ts_key)
        elif sym == primary:
            self._update_market_regime(sym)

        regime_state = self._current_regime_state
        if regime_state is None:
            # No market regime yet (primary still warming up / HMM error) —
            # the circuit breaker must still run on every bar.
            self._check_circuit_breaker(self._last_regime_name)
            return

        is_confirmed  = regime_state.is_confirmed
        is_flickering = self.hmm_engine.is_flickering()
        regime_name   = self._last_regime_name

        self.position_tracker.update_regime(sym, regime_name)

        # Only generate trading signals on confirmed, non-flickering, non-paused bars
        if not is_confirmed:
            logger.debug("%s regime not yet confirmed — skipping signals.", sym)
        elif self._signals_paused:
            logger.debug("Signal generation paused (/pause command) — skipping.")
        elif daily:
            signals = self._daily_signals(sym, ts_key, close, regime_state, is_flickering)
            if signals:
                self._execute_signals(signals, regime_state)
        else:
            # ── 6. Signals ────────────────────────────────────────────────────
            bars_by_sym = {sym: self._buffer_to_df(sym)}
            try:
                signals = self.orchestrator.generate_signals(
                    symbols        = [sym],
                    bars_by_symbol = bars_by_sym,
                    regime_state   = regime_state,
                    is_flickering  = is_flickering,
                )
            except Exception as exc:
                logger.warning("Signal generation failed for %s: %s", sym, exc)
                signals = []

            # ── 7. Risk validation + order execution ──────────────────────────
            if signals:
                self._execute_signals(signals, regime_state)

        # ── 8. Trailing stops ─────────────────────────────────────────────────
        self._update_trailing_stops(sym, close, regime_state if is_confirmed else None)

        # ── 9. Circuit-breaker check ─────────────────────────────────────────
        self._check_circuit_breaker(regime_name)

        # ── 10. Dashboard refresh ─────────────────────────────────────────────
        self._bar_count += 1
        if self._bar_count % 5 == 0:
            self._refresh_dashboard()
            # Keep state_snapshot.json fresh so `python main.py --dashboard`
            # (separate terminal) shows live data — otherwise the snapshot
            # is only written on shutdown/error.
            self._save_snapshot_now()

        # ── 11. Weekly retrain check ─────────────────────────────────────────
        if self._should_retrain():
            self._retrain_weekly()

    def _completed_bars_df(self, symbol: str, session: pd.Timestamp) -> pd.DataFrame:
        """The symbol's daily bars strictly BEFORE ``session`` — the finished ones."""
        df = self._buffer_to_df(symbol)
        if df.empty:
            return df
        return df[df.index < session]

    def _refresh_daily_regime(self, session: pd.Timestamp) -> None:
        """
        Compute the market regime once per session, from the primary's
        completed bars.

        Only moves forward: a symbol whose latest bar is still yesterday's
        (no print yet today) must not drag the regime back a session.  On
        failure ``_regime_asof`` is left alone so the next poll retries.
        """
        if self._regime_asof is not None and session <= self._regime_asof:
            return
        primary   = self.symbols[0]
        completed = self._completed_bars_df(primary, session)
        if len(completed) < _FEATURE_MIN_BARS:
            return
        if self._update_market_regime(primary, completed):
            self._regime_asof = session

    def _daily_signals(
        self,
        sym:           str,
        session:       pd.Timestamp,
        price:         float,
        regime_state,
        is_flickering: bool,
    ) -> list:
        """
        The session's signals for ``sym``: generated once, on completed bars,
        then handed back on every poll of the session.

        Handing them back is what keeps retries alive — an entry turned away
        at the open (wide spread, exposure cap) gets another go five minutes
        later — without the churn: the target was sized off yesterday's close
        and stop, so it stays put while the price moves, and the executor's
        rebalance threshold only fires on a real 10% drift.

        No signals outside regular hours: the poller runs round the clock,
        and the final bar landing after the bell is not a cue to trade.
        """
        if not _is_market_hours():
            return []
        # In the first minutes of the session the poller still returns
        # YESTERDAY's bar — today's has no print yet.  Taking that as the
        # session sized today's orders off bars a day stale: on 2026-10-01 at
        # 13:30 six buys went out on data through 09-29 (none filled).  It
        # would also replay yesterday's cached signals.  Wait for today's bar.
        if session != _ny_today():
            return []
        if self._regime_asof is None or self._regime_asof < session:
            return []          # this session's regime not computed yet — retry next poll

        if self._planned_slots is None or self._planned_slots[0] != session:
            self._plan_session(session, regime_state, is_flickering)
        cached = self._day_signals.get(sym)
        if cached is None or cached[0] != session:
            return []
        if self._reentry_blocked(sym, session):
            return []

        # A stop sized off yesterday's close can sit at or above today's
        # price after a gap down.  Buying there means a bracket whose stop is
        # already through the market — skip until a new session re-sizes it.
        live = []
        for sig in self._day_signals[sym][1]:
            stop = getattr(sig, "stop_loss", None)
            if stop and price <= stop:
                if (sym, session) not in self._gap_logged:
                    self._gap_logged.add((sym, session))
                    logger.info(
                        "%s: price %.2f at or below today's signal stop %.2f — "
                        "signal skipped for this session", sym, price, stop,
                    )
                continue
            live.append(sig)
        return live

    def _reentry_blocked(self, sym: str, session: pd.Timestamp) -> bool:
        """
        True while ``sym`` is flat after a stop-out and ``strategy.stops``
        still holds it back (cooldown bars, reclaim rule).

        Judged by ``StopPolicy.reentry_allowed`` on the session's completed
        bars, as the back-test judges it on the decision bar's close: the
        number of completed bars since the stop's own bar (−1 inside the
        stop's own session — no buy-back the same day), the last completed
        close and its EMA50.
        """
        rec = self._stop_outs.get(sym)
        if rec is None:
            return False
        policy = self._stop_policy
        if not policy.gates_reentry:
            return False
        pos = self.position_tracker.positions.get(sym) if self.position_tracker else None
        if pos is not None and float(getattr(pos, "qty", 0.0) or 0.0) > 0:
            return False                     # held again — the record no longer applies
        stop_session, fill = rec
        completed = self._completed_bars_df(sym, session)
        if completed.empty:
            return True
        bars_since = -1 if session <= stop_session else int((completed.index > stop_session).sum())
        close = completed["close"]
        ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
        return not policy.reentry_allowed(bars_since, float(close.iloc[-1]), ema50, float(fill))

    def _plan_session(self, session: pd.Timestamp, regime_state, is_flickering: bool) -> None:
        """
        Generate the session's signals for EVERY symbol at once, and fix how
        many positions the day intends to hold.

        That count is what the portfolio-risk cap divides its budget by.
        Dividing by the positions open *right now* re-sized the book every
        time one filled: measured 2026-10-01, GOOGL opening at 13:40 took the
        slots from 6 to 7, every share fell from $418 to $358 (−14%, past the
        10% rebalance threshold), and NVDA, bought at 13:35, was sold back at
        13:45; AMZN and TSLA opening then did it again at 13:50.  Knowing the
        whole plan before the first order goes out keeps the share fixed for
        the day.  A symbol whose signals fail to generate here sits the
        session out — no orders for it until the next session's plan.

        A symbol the risk check is bound to turn away for correlation is not
        counted: SPY wants a position every day and is refused every day for
        its 0.90 correlation with QQQ, and counting it shrank every other
        share by a tenth for a slot nobody fills.  The planner walks the
        symbols in the order the poller delivers them — the order the orders
        go out — against what is held plus what it has already admitted,
        with the same measure the check uses.  If the day goes differently
        (an entry that never fills), the cap still never divides by fewer
        slots than are held.
        """
        from core.risk_manager import CORRELATION_REJECT, plan_slots

        wanted: List[str] = []
        for sym in self.symbols:
            completed = self._completed_bars_df(sym, session)
            if len(completed) < _FEATURE_MIN_BARS:
                continue
            try:
                signals = self.orchestrator.generate_signals(
                    symbols        = [sym],
                    bars_by_symbol = {sym: completed},
                    regime_state   = regime_state,
                    is_flickering  = is_flickering,
                )
            except Exception as exc:
                logger.warning("Signal generation failed for %s: %s", sym, exc)
                continue
            signals = list(signals or [])
            # The news / event filter judges the session's signals here, once,
            # on the bar they were generated from — the call the back-test
            # makes on the same bar.  The verdict travels in the signals'
            # metadata to the RiskManager; nothing else reads it.
            news_blocked = self._annotate_news(sym, signals, completed.index[-1], session)
            self._day_signals[sym] = (session, signals)
            if news_blocked:
                continue                     # no entry today — no slot for it
            if self._reentry_blocked(sym, session):
                logger.info(
                    "Session %s plan: %s held back — stopped out on %s, re-entry "
                    "rules (strategy.stops) not met yet", session.date(), sym,
                    self._stop_outs[sym][0].date(),
                )
                continue                     # sits the session out — no slot for it
            if any(
                str(getattr(sg.direction, "value", sg.direction)) == "LONG"
                and float(sg.position_size_pct or 0) > 0
                for sg in signals
            ):
                wanted.append(sym)
            logger.info(
                "Daily signals for %s (session %s, bars through %s): %d",
                sym, session.date(), completed.index[-1].date(), len(signals),
            )
        price_hist = self._build_price_history()
        book = [s for s, v in self.position_tracker.get_notionals().items() if abs(v) > 0]
        # The risk manager's own threshold (risk.correlation_reject), so the
        # plan leaves out exactly the names the check will turn away.
        reject = getattr(getattr(self, "risk_manager", None), "correlation_reject", None)
        if not isinstance(reject, (int, float)):
            reject = CORRELATION_REJECT
        slots, refused = plan_slots(wanted, book, price_hist, float(reject))
        for sym, corr, other in refused:
            logger.info(
                "Session %s plan: %s left out — correlation %.2f with %s "
                "will refuse it", session.date(), sym, corr, other,
            )
        planned = len(slots)

        self._planned_slots = (session, planned)
        logger.info(
            "Session %s plan: %d position(s) — each gets 1/%d of the risk budget "
            "for the day", session.date(), planned, max(planned, 1),
        )

    def _update_market_regime(
        self, primary: str, bars_df: Optional[pd.DataFrame] = None,
    ) -> bool:
        """
        Recompute the market-level regime from the primary symbol's features
        and cache it in ``_current_regime_state`` / ``_last_regime_name``.

        ``bars_df`` defaults to the whole buffer; the daily path passes the
        completed bars only.  Returns True when the regime was updated.

        On feature or HMM errors the previous cached regime is retained
        (stops stay active; no regime flip on transient failures).
        """
        try:
            if bars_df is None:
                bars_df = self._buffer_to_df(primary)
            fs      = self.feature_eng.build_features(bars_df, symbol=primary)
            feat_df = fs.df[self.feature_eng.HMM_FEATURES].dropna()
        except Exception as exc:
            logger.warning("Feature computation failed for %s: %s", primary, exc)
            return False

        if len(feat_df) < 2:
            return False

        # Forward algorithm — no lookahead.  reset_filter=True because the
        # full window is re-processed from scratch each bar; the stability
        # filter must not accumulate state across passes.
        try:
            regime_states = self.hmm_engine.predict_regime_filtered(
                feat_df, reset_filter=True
            )
            regime_state = regime_states[-1]   # current bar only
        except Exception as exc:
            logger.warning(
                "HMM prediction error for %s: %s — holding regime %s",
                primary, exc, self._last_regime_name,
            )
            return False

        regime_name = str(getattr(regime_state.label, "value", regime_state.label))
        prev_regime = self._last_regime_name

        if regime_name != prev_regime:
            logger.info(
                "Market regime change: %s → %s  (confirmed=%s  prob=%.3f)",
                prev_regime, regime_name,
                regime_state.is_confirmed, regime_state.probability,
            )
            self.telegram.notify_regime_change(
                symbol      = primary,
                old_regime  = prev_regime,
                new_regime  = regime_name,
                probability = regime_state.probability,
                confirmed   = regime_state.is_confirmed,
            )
            self._regime_history.append({
                "timestamp": str(pd.Timestamp.now(tz="UTC")),
                "symbol":    primary,
                "regime":    regime_name,
                "confirmed": regime_state.is_confirmed,
                "prob":      regime_state.probability,
            })
            self._record_event(
                "regime",
                f"{prev_regime} → {regime_name} "
                f"(p={regime_state.probability:.0%}"
                f"{'' if regime_state.is_confirmed else ', unconfirmed'})",
            )

        self._last_regime_name     = regime_name
        self._current_regime_state = regime_state
        return True

    def _execute_signals(self, signals, regime_state) -> None:
        """
        Steps 7a-c: validate each signal → submit / log rejection.
        """
        positions   = self.position_tracker.get_notionals()
        metrics     = self.position_tracker.get_metrics()
        nav         = metrics.total_nav

        # Price history from the rolling bar buffers → activates the
        # RiskManager 60-day correlation check (0.85 reject / 0.70 half-size).
        price_hist = self._build_price_history()

        # Live NBBO spreads → activates the 0.5% bid-ask spread check.
        spreads = self._fetch_bid_ask_spreads([s.symbol for s in signals])

        # Sector metadata → activates the 30% sector-exposure cap.
        for sig in signals:
            sig.metadata.setdefault("sector", self._sector_map.get(sig.symbol))

        port_state = self.position_tracker.build_portfolio_state(
            circuit_breaker = self.circuit_breaker,
            flicker_rate    = (
                self.hmm_engine.get_regime_flicker_rate()
                if hasattr(self.hmm_engine, "get_regime_flicker_rate") else 0.0
            ),
            daily_trades    = self._daily_trades,
            price_history   = price_hist,
            bid_ask_spreads = spreads,
            regime_name     = self._last_regime_name,
        )
        if self._planned_slots is not None and self._planned_slots[0] == self._regime_asof:
            port_state.planned_slots = self._planned_slots[1]

        # Current mid-prices for order sizing
        try:
            current_prices = self.market_data.get_latest_prices(
                [s.symbol for s in signals]
            )
        except Exception:
            current_prices = {s.symbol: s.entry_price for s in signals}

        for sig in signals:
            try:
                decision = self.risk_manager.validate_signal(sig, port_state)
            except Exception as exc:
                logger.error("validate_signal error for %s: %s", sig.symbol, exc)
                continue

            if not decision.approved:
                logger.info(
                    "REJECTED  %s  reason=%s  (%s)",
                    sig.symbol,
                    getattr(decision.rejection_code, "value", decision.rejection_code),
                    decision.rejection_reason or "",
                )
                continue

            if decision.modifications:
                logger.info(
                    "MODIFIED  %s  changes=%s",
                    sig.symbol, "; ".join(decision.modifications),
                )

            final_sig = decision.modified_signal or sig

            # Remember what the risk manager just decided this position
            # should be worth — the dashboard turns it into the price at
            # which the position gets trimmed.
            try:
                self._last_targets[final_sig.symbol] = (
                    float(final_sig.position_size_pct) * float(final_sig.leverage) * nav
                )
            except (TypeError, ValueError):
                pass

            # In dry-run the executor runs the full sizing pipeline but
            # simulates the fill and logs it to logs/dry_run_trades.jsonl.
            self.telegram.notify_signal(
                symbol    = final_sig.symbol,
                direction = str(getattr(final_sig, "direction", "?")),
                size_pct  = float(getattr(final_sig, "position_size_pct", 0.0)),
                leverage  = float(getattr(final_sig, "leverage", 1.0)),
                regime    = self._last_regime_name,
                reason    = str(getattr(final_sig, "reason", "")
                                or getattr(final_sig, "strategy_name", "")),
                dry_run   = self.dry_run,
            )

            try:
                records = self.order_executor.execute_signal(
                    signal            = final_sig,
                    current_prices    = current_prices,
                    current_positions = positions,
                    portfolio_nav     = nav,
                )
                # The daily budget is spent by FILLS, counted in
                # _on_trade_event — not by submissions.  Counting these
                # charged the bot for orders that never traded: on
                # 2026-09-11, 11 of 38 limit orders expired unfilled, the
                # 20/day cap was reached at 18:43, and the last 1h15m of
                # the session was blocked — including any re-entry after
                # GOOGL stopped out.  A limit nobody hit is not a trade.
                self._report_orders(records, current_prices)
            except Exception as exc:
                logger.error("Order execution error for %s: %s", sig.symbol, exc)

    def _report_orders(self, records, current_prices: Dict[str, float]) -> None:
        """Log, record, notify (and in dry-run simulate) submitted orders."""
        for rec in records or []:
            price = float(current_prices.get(rec.symbol, 0.0) or 0.0)
            logger.info(
                "ORDER%s  %s %s  qty=%.4f  type=%s  trade_id=%.8s…",
                " (DRY-RUN)" if self.dry_run else "",
                rec.side, rec.symbol, rec.quantity,
                rec.order_type, rec.trade_id,
            )
            self._record_event(
                "order",
                f"{rec.side} {rec.symbol} qty={rec.quantity:.4f} "
                f"({rec.order_type}{' · DRY-RUN' if self.dry_run else ''})",
            )
            # Telegram: order submitted to Alpaca
            self.telegram.notify_order_executed(
                symbol     = rec.symbol,
                side       = str(rec.side),
                quantity   = float(rec.quantity),
                order_type = str(rec.order_type),
                trade_id   = str(rec.trade_id),
                price      = price,
                dry_run    = self.dry_run,
            )
            # Dry-run has no broker fills — mirror the position
            # lifecycle from the simulated book so the alerts match
            if self.dry_run:
                self._emit_dry_run_trade_event(rec, price)
            # Tag position with regime at entry
            self.position_tracker.set_regime_at_entry(
                rec.symbol, self._last_regime_name
            )

    # ── strategy.mode: trend_core ─────────────────────────────────────────────

    def _trend_core_step(self, session: pd.Timestamp) -> None:
        """
        One poll of the trend rule (core/trend_core.py): decide once per
        session on the signal symbol's COMPLETED bars, then hand the targets
        to the executor on every poll so an order the market turned away (a
        limit not hit in its 30 s) goes again five minutes later.  Once the
        book sits on target the executor's rebalance threshold makes every
        later pass a no-op.

        Same guards as the regime path's _daily_signals: regular hours only,
        and only once today's first bar is in — before it the poller still
        returns yesterday's bar.  The manual halt lock still holds: it blocks
        buys, never sells.  /pause stops it like it stops the regime path.
        """
        from core.trend_core import decide, target_weights

        if not _is_market_hours() or session != _ny_today():
            return
        if self._signals_paused:
            return
        cfg = self._trend_cfg

        if self._trend_decision is None or self._trend_decision[0] != session:
            completed = self._completed_bars_df(cfg.signal_symbol, session)
            closes    = completed["close"] if not completed.empty else pd.Series(dtype=float)
            decision  = decide(closes, cfg)
            if decision is None:
                logger.warning(
                    "Trend core: %d completed %s bars, %d needed — no decision this poll",
                    len(closes), cfg.signal_symbol, cfg.min_bars,
                )
                return
            previous = self._trend_decision[1] if self._trend_decision else None
            self._trend_decision = (session, decision)
            logger.info(
                "Trend core %s: %s %s close %.2f vs SMA%d %.2f (in above %.2f, "
                "out below %.2f; bar %s)",
                session.date(), decision.label, cfg.signal_symbol, decision.close,
                cfg.sma_days, decision.sma, decision.upper, decision.lower,
                decision.asof.date(),
            )
            old_label = previous.label if previous else self._last_regime_name
            if decision.label != old_label:
                self.telegram.notify_regime_change(
                    symbol      = cfg.signal_symbol,
                    old_regime  = old_label,
                    new_regime  = decision.label,
                    probability = 1.0,
                    confirmed   = True,
                )
                self._record_event(
                    "regime",
                    f"{old_label} → {decision.label} ({cfg.signal_symbol} "
                    f"{decision.close:.2f} vs SMA{cfg.sma_days} {decision.sma:.2f})",
                )
            self._last_regime_name = decision.label
        decision = self._trend_decision[1]

        positions = self.position_tracker.get_notionals()
        held      = [s for s, v in positions.items() if abs(v) > 0]
        targets   = target_weights(decision, cfg, held)
        nav       = self.position_tracker.get_metrics().total_nav
        if nav <= 0:
            return

        try:
            prices = self.market_data.get_latest_prices(list(targets))
        except Exception:
            prices = {}
        for sym in targets:
            if not prices.get(sym):
                buf = self._bar_buffers.get(sym)
                if buf:
                    prices[sym] = float(buf[-1].get("close", 0.0) or 0.0)

        halted = self.circuit_breaker is not None and self.circuit_breaker.is_lock_file_present()
        max_trades = int(self._risk_cfg.get("max_daily_trades", 20))

        from core.regime_strategies import Direction, Signal
        for sym, weight in targets.items():
            current = float(positions.get(sym, 0.0) or 0.0)
            if weight * nav > current and halted:
                continue                      # halt lock: no buys, sells still go
            if weight * nav > current and self._daily_trades >= max_trades:
                continue                      # trade budget spent: no new buys today
            price = float(prices.get(sym, 0.0) or 0.0)
            if price <= 0:
                continue
            sig = Signal(
                symbol             = sym,
                direction          = Direction.LONG if weight > 0 else Direction.FLAT,
                confidence         = 1.0,
                entry_price        = price,
                stop_loss          = None,
                take_profit        = None,
                position_size_pct  = weight,
                leverage           = 1.0,
                regime_id          = int(decision.invested),
                regime_name        = decision.label,
                regime_probability = 1.0,
                timestamp          = session,
                reasoning          = (
                    f"trend_core: {cfg.signal_symbol} {decision.close:.2f} vs "
                    f"SMA{cfg.sma_days} {decision.sma:.2f} → {decision.label}"
                ),
                strategy_name      = "TrendCore",
            )
            try:
                records = self.order_executor.execute_signal(
                    signal            = sig,
                    current_prices    = prices,
                    current_positions = positions,
                    portfolio_nav     = nav,
                )
            except Exception as exc:
                logger.error("Trend core: order execution error for %s: %s", sym, exc)
                continue
            if records:
                self._last_targets[sym] = weight * nav
                self._report_orders(records, prices)

    def _update_trailing_stops(
        self,
        symbol:       str,
        current_price: float,
        regime_state,
    ) -> None:
        """
        Ratchet the stop up to the ACTIVE STRATEGY's own stop formula.

        The strategy is the one the orchestrator trades this regime with, and
        both its formula (``BaseStrategy.stop_from``) and the tightening rule
        (``ratchet_stop``: grace bars, profit trail, the 0.5×ATR ceiling) are
        the very functions the back-tester calls — the live stop cannot
        diverge from the simulated one:

        * LOW  vol → max(price − 3×ATR, EMA50 − 0.5×ATR)
        * MID  vol → EMA50 − 0.5×ATR
        * HIGH vol → EMA50 − 1.0×ATR
        * clamped to ≤ price − strategy.stops.min_distance_atr × ATR

        With ``strategy.stops.ratchet_on: close`` and daily bars the stop is
        computed from the COMPLETED bars only (price = the last close), as
        the back-test does; ``intraday`` (the default) uses the session's
        unfinished bar and the latest price on every poll.

        Only tightens — OrderExecutor.modify_stop enforces the rule.  When
        the regime is unconfirmed (regime_state is None) the stop is left
        untouched instead of falling back to an arbitrary trailing proxy.
        """
        pos = self.position_tracker.positions.get(symbol)
        if pos is None or pos.qty <= 0:
            return
        if regime_state is None:
            return   # unconfirmed regime — keep the existing strategy stop

        from core.regime_strategies import BaseStrategy, ratchet_stop

        if self.orchestrator is None:
            return
        try:
            bars = self._buffer_to_df(symbol)
            if (self._stop_policy.ratchet_on == "close"
                    and self._broker_cfg.get("timeframe", "1Day") == "1Day"):
                bars = bars[bars.index < _ny_today()]
                if not bars.empty:
                    current_price = float(bars["close"].iloc[-1])
            if len(bars) < 60:
                return
            atr   = BaseStrategy._compute_atr(bars["high"], bars["low"], bars["close"])
            ema50 = BaseStrategy._compute_ema(bars["close"], 50)
        except Exception as exc:
            logger.debug("Trailing stop: indicator computation failed for %s: %s", symbol, exc)
            return

        if atr <= 0 or current_price <= 0:
            return

        strategy     = self.orchestrator.strategy_for(regime_state.state_id)
        entry        = float(getattr(pos, "avg_entry_price", 0.0) or 0.0)
        current_stop = pos.stop_price or 0.0
        strat_stop   = strategy.stop_from(current_price, ema50, atr)
        proposed = ratchet_stop(
            current_stop, strat_stop,
            entry        = entry,
            price        = current_price,
            atr          = atr,
            tier         = strategy.vol_tier,
            trailing_cfg = self._trailing_cfg,
            policy       = strategy.stop_policy,
            bars_held    = int(getattr(pos, "holding_bars", 0) or 0),
        )
        if proposed > entry >= max(current_stop, strat_stop) and entry > 0:
            logger.info(
                "Profit trail armed above entry: %s  stop %.4f → %.4f "
                "(entry %.4f, price %.4f) — this exit would now book a gain",
                symbol, max(current_stop, strat_stop), proposed, entry, current_price,
            )
        proposed = round(proposed, 2)

        if proposed > current_stop and not self.dry_run:
            ok = self.order_executor.modify_stop(symbol, proposed)
            if ok:
                self.position_tracker.set_stop_price(symbol, proposed)
                logger.debug(
                    "Trailing stop tightened: %s  %.4f → %.4f",
                    symbol, current_stop, proposed,
                )

    def _force_close_positions(self, positions) -> None:
        """
        Persistent CircuitBreaker liquidation callback (registered at startup).

        Called by CircuitBreaker.update() on any escalation to a HALT level,
        no matter which call site performed the update.
        """
        if self.dry_run:
            logger.warning("DRY-RUN: circuit-breaker halt would close all positions.")
            return
        logger.critical("CIRCUIT BREAKER HALT — closing all positions!")
        try:
            self.order_executor.close_all_positions()
        except Exception as exc:
            logger.error("Forced liquidation failed: %s", exc)

    def _roll_session_counters(self, bar_ts: pd.Timestamp) -> None:
        """
        Reset daily/weekly risk state when the bar date rolls to a new
        trading day (and week).

        Resets on a new day:  RiskManager daily counters + circuit-breaker
        daily levels, PositionTracker daily open equity, local trade counter.
        Additionally on a new ISO week: weekly circuit-breaker levels and
        weekly open equity.
        """
        bar_date = bar_ts.date()
        if self._current_session_date is None:
            self._current_session_date = bar_date
            return
        if bar_date <= self._current_session_date:
            return   # same day, or an out-of-order/backfill bar — no reset

        new_week = (
            bar_date.isocalendar()[:2]
            != self._current_session_date.isocalendar()[:2]
        )
        self._current_session_date = bar_date
        self._daily_trades = 0
        self._charged_orders.clear()
        self._realised_before_restart = 0.0
        self._dry_realised_today = 0.0
        try:
            self.position_tracker.reset_daily_pnl()
            self.risk_manager.reset_daily_counters(bar_ts)
            if new_week:
                self.position_tracker.reset_weekly_pnl()
                self.risk_manager.reset_weekly_counters(bar_ts)
            # The rollover just moved the baselines the snapshot publishes.
            self._sync_equity_baselines()
        except Exception as exc:
            logger.error("Session counter rollover failed: %s", exc)
        logger.info(
            "Session rollover → %s%s: daily counters reset.",
            bar_date, " (new week — weekly counters reset)" if new_week else "",
        )

    def _check_circuit_breaker(self, regime_name: str) -> None:
        """
        Build a fresh PortfolioState and run CircuitBreaker.update().

        If a halt fires, close_all_positions is triggered via the persistent
        callback registered in _init_risk_manager.
        """
        try:
            port_state = self.position_tracker.build_portfolio_state(
                circuit_breaker = self.circuit_breaker,
                flicker_rate    = 0.0,
                daily_trades    = self._daily_trades,
                regime_name     = regime_name,
            )

            event = self.circuit_breaker.update(port_state)
            if event:
                logger.warning(
                    "Circuit-breaker event: %s → %s",
                    event.breaker_type.value, event.action_taken,
                )
                self._record_event(
                    "breaker",
                    f"{event.breaker_type.value}: {event.action_taken}",
                )
                metrics = None
                try:
                    metrics = self.position_tracker.get_metrics()
                except Exception:
                    pass
                self.telegram.notify_circuit_breaker(
                    level   = str(event.breaker_type.value),
                    reason  = str(event.action_taken),
                    nav     = float(metrics.total_nav if metrics else 0.0),
                    dry_run = self.dry_run,
                )
        except Exception as exc:
            logger.error("Circuit-breaker check failed: %s", exc)

    def _should_retrain(self) -> bool:
        """True on Monday after market open if model is > _HMM_MAX_AGE_DAYS old."""
        today = datetime.date.today()
        if today.weekday() != _RETRAIN_DOW:
            return False
        if self._last_train_date is None:
            return True
        age = (today - self._last_train_date).days
        return age >= _HMM_MAX_AGE_DAYS

    def _retrain_weekly(self) -> None:
        """Retrain HMM in a background thread so the main loop doesn't stall."""
        logger.info("Weekly HMM retrain triggered …")

        def _do_retrain():
            try:
                self._train_hmm()
                self.regime_strats.update_regime_infos(self.hmm_fit_result.regime_infos)
                # Rebuild orchestrator with new regime_infos
                from core.regime_strategies import StrategyOrchestrator
                self.orchestrator = StrategyOrchestrator(
                    self.config, self.hmm_fit_result.regime_infos, self.symbols
                )
                logger.info("Weekly retrain complete — regime map updated.")
            except Exception as exc:
                logger.error("Weekly retrain failed: %s — keeping current model.", exc)

        t = threading.Thread(target=_do_retrain, daemon=True, name="hmm-retrain")
        t.start()

    # ── Private — feed health ─────────────────────────────────────────────────

    def _check_feed_health(self) -> None:
        """
        Called each second when no bar arrives.

        Staleness is measured from the WALL-CLOCK time the last bar was
        received — never from the bar's own timestamp: a daily bar is
        stamped at the start of its trading day, which would make the gap
        look like ~12 h even while the 5-minute REST poller is delivering
        updates normally.

        Staleness is only enforced during regular US-equities hours: out of
        hours no bar is expected at all (the REST poller keeps seeing the same
        unchanged daily bar and drops it as a duplicate), so the gap would grow
        overnight and latch the flag on a feed that is perfectly healthy.  This
        matches the web dashboard's ``/healthz``, which uses the same
        market-hours gate.  For the same reason the gap is measured from the
        later of the last bar and the start of the session being judged.

        The flag is informational: stop-losses live broker-side, and signal
        generation resumes automatically with the next processed bar.
        """
        if self._last_bar_received_at is None:
            return
        if not _is_market_hours():
            self._market_open_since = None
            return
        now = pd.Timestamp.now(tz="UTC")
        if self._market_open_since is None:
            self._market_open_since = now
        # 1Day bars arrive from the 5-minute REST poller → tolerate 3 missed
        # polls before declaring the feed stale; intraday keeps 5 minutes.
        stale_after = (
            900.0 if self._broker_cfg.get("timeframe", "1Day") == "1Day" else 300.0
        )
        # Count only the part of the gap that falls inside the session.  The
        # hours the market was shut are the very hours this method already
        # refuses to judge, so carrying them into the first seconds of the
        # session produced one bogus warning every single morning ("no bar
        # received for 62796 s", logged at 13:30:00 UTC on four consecutive
        # days) — before the poller could possibly have delivered anything.
        gap = (now - max(self._last_bar_received_at, self._market_open_since)).total_seconds()
        if gap > stale_after and self._feed_healthy:
            logger.warning(
                "Bar feed stale — no bar received for %.0f s (threshold %.0f s); "
                "stops remain active broker-side.",
                gap, stale_after,
            )
            self._feed_healthy = False
        elif gap <= stale_after / 2 and not self._feed_healthy:
            logger.info("Bar feed resumed after %.0f s gap.", gap)
            self._feed_healthy = True

    # ── Private — helpers ─────────────────────────────────────────────────────

    def _build_price_history(self) -> Dict[str, pd.Series]:
        """
        Build per-symbol daily close series from the rolling bar buffers.

        Feeds the RiskManager 60-day correlation check; ≥ 20 observations
        per symbol are required by the check, so short buffers are skipped.
        """
        history: Dict[str, pd.Series] = {}
        for sym, buf in self._bar_buffers.items():
            if len(buf) < 20:
                continue
            bars = list(buf)[-90:]   # correlation uses tail(60) of pct_change
            history[sym] = pd.Series(
                [float(b.get("close", 0.0)) for b in bars],
                index=[pd.Timestamp(b.get("timestamp")) for b in bars],
                name=sym,
            )
        return history

    def _fetch_bid_ask_spreads(self, symbols: List[str]) -> Optional[Dict[str, float]]:
        """
        Fetch live NBBO spreads for ``symbols`` (fractional, e.g. 0.0002).

        Feeds the RiskManager 0.5% max-spread check.  Returns None on any
        failure — the check is then skipped for this bar rather than
        blocking order flow on a quote outage.
        """
        try:
            df = self.alpaca_client.get_latest_quotes(symbols)
            if df is None or df.empty:
                return None
            return {
                str(sym): float(row["spread_pct"])
                for sym, row in df.iterrows()
            }
        except Exception as exc:
            logger.debug("Spread fetch failed (%s) — spread check skipped.", exc)
            return None

    def _buffer_to_df(self, symbol: str) -> pd.DataFrame:
        """Convert a symbol's bar deque into a DataFrame indexed by timestamp."""
        bars_list = list(self._bar_buffers[symbol])
        df = pd.DataFrame(bars_list)
        # Normalise column names
        if "timestamp" in df.columns:
            df = df.set_index("timestamp").sort_index()
        elif df.index.name != "timestamp":
            df.index.name = "timestamp"
        for col in ("open", "high", "low", "close", "volume"):
            if col in df.columns:
                df[col] = df[col].astype(float)
        return df

    def _refresh_dashboard(self) -> None:
        """Write/update the dashboard; fall back gracefully if stub.

        Every panel is fed from the same values the snapshot publishes, so the
        console and the web dashboard cannot disagree.  They did: the risk and
        system panels were never updated at all, leaving them on the
        dataclass defaults — a permanent "0.0%/3% ✅" on all three drawdowns
        and a permanent "Data: ✅" that stayed green through a stale feed.
        """
        try:
            from monitoring.dashboard import Dashboard
            if self._dashboard is None:
                self._dashboard = Dashboard(self.config)
            dash    = self._dashboard
            metrics = self.position_tracker.get_metrics()
            nav     = float(getattr(metrics, "total_nav", 0.0) or 0.0)
            unpl    = float(getattr(metrics, "unrealised_pl", 0.0) or 0.0)

            # Regime panel (probability / stability / flicker) — set BEFORE
            # update(), which renders the frame.
            rs = self._current_regime_state
            dash.update_regime(
                name           = self._last_regime_name,
                probability    = float(getattr(rs, "probability", 0.0) or 0.0),
                stability_bars = int(getattr(rs, "consecutive_bars", 0) or 0),
                flicker_count  = self._flicker_count(),
                flicker_window = int(self._hmm_cfg.get("flicker_window", 20)),
            )
            dd = self._drawdown_block(nav)
            dash.update_risk(
                daily_dd_pct        = float(dd["daily_pct"]),
                daily_dd_limit_pct  = float(dd["daily_limit_pct"]),
                weekly_dd_pct       = float(dd["weekly_pct"]),
                weekly_dd_limit_pct = float(dd["weekly_limit_pct"]),
                peak_dd_pct         = float(dd["peak_pct"]),
                peak_dd_limit_pct   = float(dd["peak_limit_pct"]),
                cb_level            = str(self.circuit_breaker.level.value),
            )
            dash.update_system(
                data_ok        = bool(self._feed_healthy),
                api_ok         = bool(self._api_healthy),
                api_latency_ms = float(self._api_latency_ms),
                hmm_age_days   = self._hmm_age_days(),
                mode_label     = self._mode_label(),
                last_bar_time  = (
                    str(self._last_bar_ts) if self._last_bar_ts is not None else None
                ),
            )
            dash.update(
                regime        = self._last_regime_name,
                nav           = nav,
                positions     = metrics.positions,
                cb_level      = self.circuit_breaker.level.value,
                bar_count     = self._bar_count,
                daily_pnl     = unpl,
                daily_pnl_pct = (unpl / nav * 100.0) if nav > 1 else 0.0,
                leverage      = float(getattr(metrics, "leverage", 0.0) or 0.0),
            )
        except (ImportError, NotImplementedError):
            pass   # dashboard not yet implemented — silent
        except Exception as exc:
            # First failure is worth saying out loud: a panel that quietly
            # stops being updated still renders, and keeps showing numbers
            # that look current.  The repeats stay at debug.
            if self._dashboard_error_logged:
                logger.debug("Dashboard refresh error: %s", exc)
            else:
                logger.warning("Dashboard refresh error: %s", exc)
                self._dashboard_error_logged = True

    def _emit_dry_run_trade_event(self, rec, price: float) -> None:
        """
        Build the position lifecycle event for a SIMULATED fill.

        Dry-run orders never reach the broker, so PositionTracker never sees a
        fill and would emit nothing.  This keeps a minimal book (qty, average
        entry, open time, entry regime) so ``--dry-run`` produces the same
        opened / increased / reduced / closed alerts — with realised P&L — as a
        paper session.  The book is local to alerting and never feeds risk.
        """
        from broker.position_tracker import (
            TRADE_ADD, TRADE_CLOSE, TRADE_OPEN, TRADE_REDUCE, TradeEvent,
        )

        symbol = str(getattr(rec, "symbol", "") or "")
        qty    = float(getattr(rec, "quantity", 0.0) or 0.0)
        fill   = float(getattr(rec, "filled_avg_price", 0.0) or price or 0.0)
        side   = str(getattr(rec, "side", "") or "").lower()
        if not symbol or qty <= 0 or fill <= 0:
            return

        now      = utcnow()
        realised = realised_pct = 0.0

        if side == "buy":
            pos = self._dry_book.get(symbol)
            if pos:
                total = pos["qty"] + qty
                pos["avg"] = (pos["qty"] * pos["avg"] + qty * fill) / total
                pos["qty"] = total
                kind = TRADE_ADD
            else:
                pos = {
                    "qty": qty, "avg": fill,
                    "opened_at": now, "regime": self._last_regime_name,
                }
                self._dry_book[symbol] = pos
                kind = TRADE_OPEN
            remaining = pos["qty"]
        else:
            pos = self._dry_book.get(symbol)
            if not pos:
                return                      # nothing simulated to sell
            qty          = min(qty, pos["qty"])
            basis        = qty * pos["avg"]
            realised     = (fill - pos["avg"]) * qty
            realised_pct = realised / basis if basis > 0 else 0.0
            self._dry_realised_today += realised
            remaining = pos["qty"] - qty
            if remaining <= 1e-6:
                remaining = 0.0
                kind = TRADE_CLOSE
                self._dry_book.pop(symbol, None)
            else:
                kind = TRADE_REDUCE
                pos["qty"] = remaining

        opened_at = pos.get("opened_at") if isinstance(pos, dict) else None
        self._on_trade_event(TradeEvent(
            kind              = kind,
            symbol            = symbol,
            side              = side,
            qty               = qty,
            price             = fill,
            notional          = qty * fill,
            position_qty      = remaining,
            avg_entry_price   = float(pos.get("avg", fill)),
            realised_pl       = realised,
            realised_pl_pct   = realised_pct,
            realised_pl_today = self._dry_realised_today,
            stop_price        = getattr(rec, "stop_price", None),
            regime_at_entry   = pos.get("regime") if isinstance(pos, dict) else None,
            holding_seconds   = (
                (now - opened_at).total_seconds() if opened_at else 0.0
            ),
            timestamp         = now,
        ))

    def _on_trade_event(self, event) -> None:
        """
        PositionTracker lifecycle callback — one call per position-changing fill.

        Pushes the Telegram alert (opened / increased / reduced / closed with
        realised P&L) and records the same line in the operator event buffer,
        so a stop that fires broker-side while the loop is idle still shows up
        on both surfaces.  Never raises: this runs on the trade-update thread.
        """
        try:
            kind   = str(getattr(event, "kind", "?"))
            symbol = str(getattr(event, "symbol", "?"))
            qty    = float(getattr(event, "qty",   0.0) or 0.0)
            price  = float(getattr(event, "price", 0.0) or 0.0)
            pnl    = float(getattr(event, "realised_pl", 0.0) or 0.0)

            # One ORDER, one trade against the daily budget — not one per
            # fill.  Charging per fill let the venue set the price of a trade:
            # on 2026-09-14 six entry orders arrived as 25 partial fills and
            # exhausted a 20/day budget that had barely been spent, blocking
            # every new entry for the rest of the session.
            #
            # Still charged on fills rather than at submission, so the two
            # properties this replaced are kept: an order that expires unfilled
            # costs nothing, and a broker-side stop-out — which carries no
            # order id of ours — is counted as the trade it is.
            order_id = getattr(event, "order_id", None)
            if order_id is None or order_id not in self._charged_orders:
                self._daily_trades += 1
                if order_id is not None:
                    self._charged_orders.add(order_id)

            # A close at or through the tracked stop is a stop-out: the
            # re-entry rules (strategy.stops) are judged from its session.
            stop = float(getattr(event, "stop_price", 0.0) or 0.0)
            if kind == "CLOSE" and stop > 0 and price <= stop * (1.0 + _STOP_FILL_TOLERANCE):
                self._stop_outs[symbol] = (
                    _ny_session(getattr(event, "timestamp", None) or utcnow()), price,
                )
                logger.info("Stop-out recorded: %s @ %.2f (stop %.2f)", symbol, price, stop)
            elif kind == "OPEN":
                self._stop_outs.pop(symbol, None)

            detail = f"{kind} {symbol} qty={qty:.4f} @ {price:,.2f}"
            if kind in ("CLOSE", "REDUCE"):
                pct = float(getattr(event, "realised_pl_pct", 0.0) or 0.0)
                detail += f"  P&L {pnl:+,.2f} ({pct:+.2%})"
            self._record_event("position", detail)
            logger.info("POSITION %s", detail)
            self._append_trade_log(event)

            self.telegram.notify_trade_event(event, dry_run=self.dry_run)
        except Exception as exc:
            logger.error("Trade-event handling failed: %s", exc)

    def _append_trade_log(self, event) -> None:
        """
        Append every fill to logs/fill_log.jsonl, and a realised one to
        logs/trade_log.jsonl.

        The operator event buffer holds 50 entries and formats P&L into prose,
        so a win rate, a profit factor or a per-regime cut could only ever be
        eyeballed off the last few lines.  This writes the same fill as fields,
        append-only, which is what /api/trades aggregates.

        Only CLOSE and REDUCE reach the trade log: those are the fills that
        realise P&L.  The fill log takes all four kinds, entries included, so
        the dashboard's price chart can mark where the bot bought as well as
        where it sold.  ``regime_at_entry`` is carried from the position, so the result is
        attributed to the regime that chose the trade rather than to whatever
        regime happened to be current when the stop fired.

        Best-effort, like every other monitoring write: this runs on the
        broker's trade-update thread and must never raise into it.
        """
        try:
            from monitoring.web_dashboard import append_fill, append_trade

            ts    = getattr(event, "timestamp", None)
            kind  = str(getattr(event, "kind", "") or "")
            stamp = ts.isoformat() if ts else utcnow().isoformat()
            append_fill({
                "timestamp":   stamp,
                "kind":        kind,
                "symbol":      str(getattr(event, "symbol", "") or ""),
                "side":        str(getattr(event, "side", "") or ""),
                "qty":         float(getattr(event, "qty", 0.0) or 0.0),
                "price":       float(getattr(event, "price", 0.0) or 0.0),
                "realised_pl": float(getattr(event, "realised_pl", 0.0) or 0.0),
                "mode":        self._mode_label(),
            })
            if kind not in ("CLOSE", "REDUCE"):
                return
            append_trade({
                "timestamp":       stamp,
                "kind":            kind,
                "symbol":          str(getattr(event, "symbol", "") or ""),
                "side":            str(getattr(event, "side", "") or ""),
                "qty":             float(getattr(event, "qty", 0.0) or 0.0),
                "price":           float(getattr(event, "price", 0.0) or 0.0),
                "avg_entry_price": float(getattr(event, "avg_entry_price", 0.0) or 0.0),
                "notional":        float(getattr(event, "notional", 0.0) or 0.0),
                "realised_pl":     float(getattr(event, "realised_pl", 0.0) or 0.0),
                "realised_pl_pct": float(getattr(event, "realised_pl_pct", 0.0) or 0.0),
                "position_qty":    float(getattr(event, "position_qty", 0.0) or 0.0),
                "regime_at_entry": getattr(event, "regime_at_entry", None) or "UNKNOWN",
                "holding_seconds": float(getattr(event, "holding_seconds", 0.0) or 0.0),
                "mode":            self._mode_label(),
            })
        except Exception as exc:
            logger.debug("Trade log append failed: %s", exc)

    def _record_event(self, kind: str, text: str) -> None:
        """Append an operator-visible event to the ring buffer (never raises)."""
        try:
            self._recent_events.append({
                "time": utcnow().isoformat(timespec="seconds"),
                "kind": kind,
                "text": text,
            })
        except Exception:
            pass

    def _mode_label(self) -> str:
        """DRY-RUN / PAPER / LIVE — the label shown on every monitoring surface."""
        if self.dry_run:
            return "DRY-RUN"
        return "PAPER" if self._broker_cfg.get("paper_trading", True) else "LIVE"

    def _drawdown_block(self, nav: float) -> dict:
        """
        Current drawdowns vs the configured circuit-breaker limits.

        Uses PositionTracker.build_portfolio_state() so the numbers match
        exactly what the CircuitBreaker itself evaluates; falls back to the
        locally tracked equity baselines if that call is unavailable.
        """
        risk = self._risk_cfg if isinstance(getattr(self, "_risk_cfg", None), dict) else {}
        limits = {
            "daily_limit_pct":  float(risk.get("daily_dd_halt",    0.03)),
            "weekly_limit_pct": float(risk.get("weekly_dd_halt",   0.07)),
            "peak_limit_pct":   float(risk.get("max_dd_from_peak", 0.10)),
        }
        daily = weekly = peak = 0.0
        try:
            port = self.position_tracker.build_portfolio_state(
                circuit_breaker = self.circuit_breaker,
                daily_trades    = self._daily_trades,
                regime_name     = self._last_regime_name,
            )
            daily, weekly, peak = (
                float(port.daily_pnl), float(port.weekly_pnl), float(port.drawdown_from_peak),
            )
        except Exception:
            if self._daily_open_equity > 0:
                daily = (nav - self._daily_open_equity) / self._daily_open_equity
            if self._weekly_open_equity > 0:
                weekly = (nav - self._weekly_open_equity) / self._weekly_open_equity
            if self._peak_equity > 0:
                peak = (nav - self._peak_equity) / self._peak_equity
        return {
            "daily_pct":  min(0.0, daily),
            "weekly_pct": min(0.0, weekly),
            "peak_pct":   min(0.0, peak),
            **limits,
        }

    def _sync_equity_baselines(self) -> None:
        """
        Mirror PositionTracker's equity baselines into this object's copies.

        The tracker owns these three numbers: it seeds them from the broker's
        own account equity on the first sync, rolls the daily and weekly ones
        at the session boundary, and build_portfolio_state() feeds the
        CircuitBreaker from them.  LiveTrader kept its own copies, published
        them in the snapshot and used them as the fallback in
        _drawdown_block() — but nothing ever assigned them.  So the snapshot
        reported ``0.0`` for all three (it still did after a 100k session with
        a real peak), and the ``> 0`` guards in the fallback could never fire:
        the drawdowns came back 0.0, which reads as "nothing wrong", at the
        one moment it is certainly not true — build_portfolio_state() having
        just raised is precisely why the fallback is being used.

        Only a positive value overwrites, so a baseline restored from the
        snapshot survives until the tracker has actually seeded its own on
        the first sync.
        """
        tracker = getattr(self, "position_tracker", None)
        if tracker is None:
            return
        for attr in ("_daily_open_equity", "_weekly_open_equity", "_peak_equity"):
            try:
                value = float(getattr(tracker, attr, 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
            if value > 0:
                setattr(self, attr, value)

    def _positions_detail(self, metrics) -> List[dict]:
        """Per-position rows for the web dashboard (prices, stop, weight).

        Also carries what each position is waiting for, because "when does
        this sell?" was a question the panel could not answer: ``stop_price``
        is the price that closes it out, ``trim_above_price`` the price at
        which it is trimmed back toward target, and ``closing_next`` says it
        is already queued for the excess-position close-out.
        """
        rows: List[dict] = []
        if not metrics or not metrics.positions:
            return rows
        nav = float(getattr(metrics, "total_nav", 0.0) or 0.0)
        closing_next = set(self._excess_close_candidates(metrics.positions))
        for sym, pos in metrics.positions.items():
            try:
                market_value = float(getattr(pos, "market_value", 0.0) or 0.0)
                stop         = getattr(pos, "stop_price", None)
                price        = float(getattr(pos, "current_price", 0.0) or 0.0)
                qty          = float(getattr(pos, "qty", 0.0) or 0.0)
                target       = self._last_targets.get(str(sym))
                rows.append({
                    "symbol":            str(sym),
                    "qty":               qty,
                    "avg_entry_price":   float(getattr(pos, "avg_entry_price",   0.0) or 0.0),
                    "current_price":     price,
                    "market_value":      market_value,
                    "unrealised_pl":     float(getattr(pos, "unrealised_pl",     0.0) or 0.0),
                    "unrealised_pl_pct": float(getattr(pos, "unrealised_pl_pct", 0.0) or 0.0),
                    "stop_price":        float(stop) if stop is not None else None,
                    "weight_pct":        market_value / nav if nav > 1 else 0.0,
                    "regime_at_entry":   str(getattr(pos, "regime_at_entry", "?") or "?"),
                    "holding_bars":      int(getattr(pos, "holding_bars", 0) or 0),
                    "target_value":      target,
                    "trim_above_price":  self._trim_above_price(target, qty),
                    "closing_next":      str(sym) in closing_next or str(sym) in self._closing,
                })
            except Exception:
                continue
        return rows

    def _trim_above_price(
        self,
        target_value: Optional[float],
        qty:          float,
    ) -> Optional[float]:
        """Price above which the position gets trimmed back toward target.

        The executor trims when the position sits further than
        ``rebalance_threshold`` above what it should be worth::

            (held − target) / held ≥ threshold   ⟺   held ≥ target / (1 − threshold)

        so dividing that notional by the share count gives the price the
        operator can actually watch for.  A result at or below the current
        price means the trim is already due at the next bar.

        Returns None when there is nothing to compute it from — no target
        decided yet (the bot has not evaluated this symbol since it started),
        or no shares.
        """
        if not target_value or target_value <= 0 or qty <= 0:
            return None
        if not 0 < self._rebalance_threshold < 1:
            return None
        return target_value / ((1.0 - self._rebalance_threshold) * qty)

    def _realised_today(self, metrics) -> float:
        """Realised P&L booked so far today.

        The number no surface showed.  The dashboard's headline figure is
        ``pnl_today``, which is *unrealised* — what the open book is worth on
        paper — so money the bot had actually banked was visible only as a
        P&L fragment inside individual event lines, and never as a total.

        In dry-run the fills are simulated, so the tracker never sees them and
        the simulated tally is the only truthful source.
        """
        if self.dry_run:
            return float(self._dry_realised_today or 0.0)
        return self._realised_before_restart + float(
            getattr(metrics, "realised_pl_today", 0.0) or 0.0
        )

    def _save_snapshot_now(self) -> None:
        # Publish the baselines as they are now, not as they were at startup:
        # every other path that changes them is on a timer, and the snapshot
        # is also written from the CLI, where no timer has ever run.
        self._sync_equity_baselines()
        metrics = None
        try:
            metrics = self.position_tracker.get_metrics() if self.position_tracker else None
        except Exception:
            pass

        nav  = float(metrics.total_nav if metrics else 0.0)
        unpl = float(metrics.unrealised_pl if metrics else 0.0)
        rs   = self._current_regime_state
        cb_level = "NONE"
        try:
            if self.circuit_breaker:
                cb_level = str(self.circuit_breaker.level.value)
        except Exception:
            pass

        state = {
            "saved_at":           utcnow().isoformat(),
            "session_start":      self._session_start.isoformat(),
            "current_regime":     self._last_regime_name,
            "daily_trades":       self._daily_trades,
            "trading_date":       str(datetime.date.today()),
            "daily_open_equity":  self._daily_open_equity,
            "weekly_open_equity": self._weekly_open_equity,
            "peak_equity":        self._peak_equity,
            "last_train_date":    str(self._last_train_date) if self._last_train_date else None,
            "regime_history":     self._regime_history[-50:],   # last 50 changes
            "dry_run":            self.dry_run,
            "total_nav":          nav,
            "open_positions":     list(metrics.positions.keys()) if metrics else [],

            # ── Additive fields for the web dashboard / JSON API ─────────────
            # Every key above keeps its original name and meaning: --dashboard
            # and session recovery read the snapshot with .get() defaults, so
            # older readers ignore everything below.
            "mode":               self._mode_label(),
            "cb_level":           cb_level,
            "signals_paused":     self._signals_paused,
            "bar_count":          self._bar_count,
            "last_bar_time":      str(self._last_bar_ts) if self._last_bar_ts is not None else None,
            "max_daily_trades":   int(self._risk_cfg.get("max_daily_trades", 20))
                                  if isinstance(getattr(self, "_risk_cfg", None), dict) else 20,
            "pnl_today":          unpl,
            "pnl_pct":            unpl / nav if nav > 1 else 0.0,
            "realised_today":     self._realised_today(metrics),
            "cash":               float(getattr(metrics, "cash", 0.0) or 0.0) if metrics else 0.0,
            "gross_exposure":     float(getattr(metrics, "gross_long_exposure", 0.0) or 0.0)
                                  if metrics else 0.0,
            "leverage":           float(getattr(metrics, "leverage", 0.0) or 0.0) if metrics else 0.0,
            "regime_prob":        float(getattr(rs, "probability", 0.0) or 0.0),
            "regime_stability_bars": int(getattr(rs, "consecutive_bars", 0) or 0),
            "regime_flicker_count":  self._flicker_count(),
            "regime_flicker_window": int(self._hmm_cfg.get("flicker_window", 20)),
            "drawdowns":          self._drawdown_block(nav),
            "stop_outs":          {s: [str(d.date()), float(px)]
                                   for s, (d, px) in self._stop_outs.items()},
            "positions_detail":   self._positions_detail(metrics),
            "recent_events":      list(self._recent_events),
            "news":               self._news_block(),
        }
        _save_snapshot(state)
        self._append_state_history(state)
        self._save_bars_now()

    def _save_bars_now(self) -> None:
        """
        Export the tail of every bar buffer to state_bars.json.

        Feeds the web dashboard's OHLC candles.  Read-only over the buffers
        and fully guarded: a failure here must never interrupt the loop.
        """
        try:
            symbols: Dict[str, List[dict]] = {}
            for sym, buf in self._bar_buffers.items():
                rows = []
                for bar in list(buf)[-_BARS_KEEP:]:
                    try:
                        rows.append({
                            "timestamp": str(bar.get("timestamp")),
                            "open":      float(bar.get("open",   0.0) or 0.0),
                            "high":      float(bar.get("high",   0.0) or 0.0),
                            "low":       float(bar.get("low",    0.0) or 0.0),
                            "close":     float(bar.get("close",  0.0) or 0.0),
                            "volume":    float(bar.get("volume", 0.0) or 0.0),
                        })
                    except (TypeError, ValueError):
                        continue
                if rows:
                    symbols[str(sym)] = rows
            if not symbols:
                return
            _save_bars({
                "saved_at":  utcnow().isoformat(),
                "timeframe": str(self._broker_cfg.get("timeframe", "1Day")),
                "primary":   self.symbols[0] if self.symbols else None,
                "symbols":   symbols,
            })
        except Exception as exc:
            logger.debug("Bar export failed: %s", exc)

    def _flicker_count(self) -> int:
        try:
            return int(self.hmm_engine.get_regime_flicker_rate()) if self.hmm_engine else 0
        except Exception:
            return 0

    def _hmm_age_days(self) -> float:
        """Days since the regime model was last fitted.

        The panel colours this red past _HMM_MAX_AGE_DAYS, which only means
        something if the number moves: it was hard-coded to 0.0, so a model
        that had not been retrained in a fortnight still read "today".
        An unknown training date reads as stale, not as fresh.
        """
        if self._last_train_date is None:
            return float(_HMM_MAX_AGE_DAYS)
        return float((datetime.date.today() - self._last_train_date).days)

    def _append_state_history(self, state: dict) -> None:
        """
        Append one point to logs/state_history.jsonl for the web equity curve.

        Best-effort: a failure here must never interrupt the trading loop.
        """
        try:
            from monitoring.web_dashboard import append_history
            append_history({
                "timestamp": state["saved_at"],
                "nav":       state["total_nav"],
                "regime":    state["current_regime"],
                "cb_level":  state["cb_level"],
            })
        except Exception as exc:
            logger.debug("State history append failed: %s", exc)

    def _print_system_state(self) -> None:
        metrics = self.position_tracker.get_metrics() if self.position_tracker else None
        cb_lvl  = self.circuit_breaker.level.value if self.circuit_breaker else "N/A"
        n_pos   = len(metrics.positions) if metrics else 0
        nav     = metrics.total_nav if metrics else 0.0
        logger.info(
            "═══ System state ═══\n"
            "  Symbols       : %s\n"
            "  Mode          : %s\n"
            "  HMM states    : %d\n"
            "  Last regime   : %s\n"
            "  NAV           : $%.2f\n"
            "  Open positions: %d\n"
            "  Circuit breaker: %s",
            self.symbols,
            "DRY-RUN" if self.dry_run else
            ("PAPER" if self._broker_cfg.get("paper_trading", True) else "LIVE"),
            self.hmm_fit_result.n_states if self.hmm_fit_result else 0,
            self._last_regime_name,
            nav, n_pos, cb_lvl,
        )

    def _telegram_notify_system_online(self) -> None:
        """Build and send the system-online Telegram message."""
        try:
            metrics  = self.position_tracker.get_metrics() if self.position_tracker else None
            nav      = metrics.total_nav if metrics else 0.0
            pos      = list(metrics.positions.keys()) if metrics else []
            n_states = self.hmm_fit_result.n_states if self.hmm_fit_result else 0
            mode     = (
                "DRY-RUN" if self.dry_run
                else ("PAPER" if self._broker_cfg.get("paper_trading", True) else "LIVE")
            )
            self.telegram.notify_system_online(
                nav       = nav,
                regime    = self._last_regime_name,
                positions = pos,
                n_states  = n_states,
                mode      = mode,
                symbols   = self.symbols,
            )
        except Exception as exc:
            logger.debug("Telegram system-online notify failed: %s", exc)

    def _get_bot_state(self) -> dict:
        """
        Full state dict consumed by Telegram command handlers and daily summary.

        Keys used by commands
        ---------------------
        nav, pnl_today, pnl_pct, regime, regime_prob, regime_history,
        cb_level, mode, signals_paused, daily_trades, dry_run,
        positions (list[str]), positions_detail (list[dict])
        """
        metrics = None
        try:
            metrics = self.position_tracker.get_metrics() if self.position_tracker else None
        except Exception:
            pass

        nav    = metrics.total_nav     if metrics else 0.0
        unpl   = metrics.unrealised_pl if metrics else 0.0
        pnl_pct = unpl / nav if nav > 1 else 0.0

        # Circuit-breaker level
        cb_level = "NORMAL"
        try:
            if self.circuit_breaker:
                cb_level = str(self.circuit_breaker.level.value)
        except Exception:
            pass

        mode = self._mode_label()

        # Current regime probability
        regime_prob = 0.0
        try:
            if self._current_regime_state:
                regime_prob = float(self._current_regime_state.probability)
        except Exception:
            pass

        # Detailed positions for /positions command
        positions_detail: list = []
        positions_keys:   list = []
        try:
            if metrics and metrics.positions:
                for sym, pos in metrics.positions.items():
                    positions_keys.append(sym)
                    entry = {
                        "symbol":            sym,
                        "qty":               float(getattr(pos, "qty",              0.0)),
                        "unrealised_pl":     float(getattr(pos, "unrealised_pl",    0.0)),
                        "unrealised_pl_pct": float(getattr(pos, "unrealised_pl_pct", 0.0)),
                        "regime_at_entry":   str(getattr(pos, "regime_at_entry",   "?")),
                    }
                    positions_detail.append(entry)
        except Exception:
            pass

        return {
            "nav":              nav,
            "pnl_today":        unpl,
            "pnl_pct":          pnl_pct,
            "realised_today":   self._realised_today(metrics),
            "regime":           self._last_regime_name,
            "regime_prob":      regime_prob,
            "regime_history":   self._regime_history[-10:],
            "cb_level":         cb_level,
            "mode":             mode,
            "signals_paused":   self._signals_paused,
            "daily_trades":     self._daily_trades,
            "dry_run":          self.dry_run,
            "positions":        positions_keys,
            "positions_detail": positions_detail,
            "news":             self._news_block(),
        }

    def _pause_signals(self) -> None:
        """Suspend signal generation (called by /pause Telegram command)."""
        self._signals_paused = True
        logger.warning("Signal generation PAUSED via Telegram /pause command.")

    def _resume_signals(self) -> None:
        """Re-enable signal generation (called by /resume Telegram command)."""
        self._signals_paused = False
        logger.info("Signal generation RESUMED via Telegram /resume command.")

    def _print_session_summary(self) -> None:
        duration = utcnow() - self._session_start
        metrics  = None
        try:
            metrics = self.position_tracker.get_metrics() if self.position_tracker else None
        except Exception:
            pass
        nav    = metrics.total_nav  if metrics else 0.0
        unpl   = metrics.unrealised_pl if metrics else 0.0
        logger.info(
            "═══ Session summary ═══\n"
            "  Duration     : %s\n"
            "  Bars processed: %d\n"
            "  Daily trades : %d\n"
            "  Final NAV    : $%.2f\n"
            "  Unrealised P&L: $%.2f\n"
            "  Final regime : %s",
            str(duration).split(".")[0],
            self._bar_count,
            self._daily_trades,
            nav, unpl,
            self._last_regime_name,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Mode entry points
# ═══════════════════════════════════════════════════════════════════════════════

def run_live(config: dict, args: argparse.Namespace) -> None:
    """
    Full live / paper trading loop.

    Validates env vars → startup → install signal handlers →
    block on main loop → shutdown on KeyboardInterrupt / SIGTERM.
    """
    paper = config.get("broker", {}).get("paper_trading", True)

    # Validate required env vars
    missing = [v for v in ("ALPACA_API_KEY", "ALPACA_SECRET_KEY") if not os.environ.get(v)]
    if missing:
        logger.error(
            "Missing environment variables: %s\n"
            "Copy .env.example to .env and fill in your credentials.",
            missing,
        )
        sys.exit(1)

    trader = LiveTrader(
        config  = config,
        dry_run = args.dry_run,
        verbose = args.verbose,
    )
    trader.install_signal_handlers()

    try:
        trader.startup()
        trader.run()
    except SystemExit:
        raise
    except KeyboardInterrupt:
        pass
    except Exception:
        import traceback as _tb
        tb_str = _tb.format_exc()
        logger.exception("Fatal error in live loop — saving state.")
        trader._save_snapshot_now()
        try:
            trader.telegram.notify_error(
                error_type    = type(sys.exc_info()[1]).__name__,
                message       = str(sys.exc_info()[1]),
                traceback_str = tb_str,
            )
        except Exception:
            pass
        raise
    finally:
        trader.shutdown()


def run_train_only(config: dict, args: argparse.Namespace) -> None:
    """Train (or retrain) the HMM from historical data and exit."""
    symbols = config["broker"]["symbols"]
    logger.info("train-only mode: symbols=%s", symbols)

    from data.feature_engineering import FeatureEngineer
    from core.hmm_engine           import HMMEngine

    feature_eng = FeatureEngineer(config)
    hmm         = HMMEngine(config.get("hmm", {}))
    min_bars    = config.get("hmm", {}).get("min_train_bars", 252)
    primary     = symbols[0]

    bars = _load_bars([primary], args.start, args.end, config, verbose=args.verbose)
    sym_bars = _bars_for_symbol(bars, primary)

    if len(sym_bars) < min_bars:
        logger.error("Need ≥ %d bars; got %d.", min_bars, len(sym_bars))
        sys.exit(1)

    fs = feature_eng.build_features(sym_bars, symbol=primary)
    X  = fs.df[feature_eng.HMM_FEATURES].dropna()

    logger.info("Fitting HMM: %d bars × %d features …", len(X), len(X.columns))
    result = hmm.fit(X, feature_names=feature_eng.HMM_FEATURES)

    save_path = _model_save_path()
    hmm.save_model(save_path)

    logger.info(
        "✅  Training complete: n_states=%d  BIC=%.2f  saved=%s",
        result.n_states, result.bic, save_path,
    )
    for ri in result.regime_infos:
        logger.info(
            "  state=%d  label=%-14s  vol=%.4f  ret=%.4f  tier=%s",
            ri.regime_id,
            getattr(ri.regime_name, "value", str(ri.regime_name)),
            ri.expected_volatility,
            ri.expected_return,
            ri.vol_regime.value,
        )


def run_dashboard(config: dict, args: argparse.Namespace) -> None:
    """
    Attach to a running instance by polling state_snapshot.json.

    Falls back to a simple log-style print if monitoring.dashboard is a stub.
    """
    logger.info("Dashboard mode — polling %s (Ctrl+C to exit)", _SNAPSHOT_PATH)
    try:
        from monitoring.dashboard import Dashboard
        dash = Dashboard(config)
        while True:
            snap = _load_snapshot()
            if snap:
                dash.render_snapshot(snap)
            time.sleep(_DASHBOARD_POLL)
    except (ImportError, NotImplementedError):
        _fallback_dashboard_loop()
    except KeyboardInterrupt:
        pass


def _fallback_dashboard_loop() -> None:
    """Simple snapshot pretty-printer when monitoring.dashboard is a stub."""
    import shutil
    cols = shutil.get_terminal_size().columns
    try:
        while True:
            snap = _load_snapshot()
            if snap:
                print("─" * cols)
                print(f"  regime-trader  |  {snap.get('saved_at','?')[:19]} UTC")
                print("─" * cols)
                print(f"  Regime        : {snap.get('current_regime','?')}")
                print(f"  NAV           : ${snap.get('total_nav',0):>12,.2f}")
                print(f"  Positions     : {snap.get('open_positions',[])}")
                print(f"  Daily trades  : {snap.get('daily_trades',0)}")
                print(f"  Peak equity   : ${snap.get('peak_equity',0):>12,.2f}")
                print(f"  Mode          : {'DRY-RUN' if snap.get('dry_run') else 'TRADING'}")
                print()
            else:
                print(f"  Waiting for state snapshot at {_SNAPSHOT_PATH} …")
            time.sleep(_DASHBOARD_POLL)
    except KeyboardInterrupt:
        pass


def run_web_dashboard_mode(config: dict, args: argparse.Namespace) -> None:
    """
    Serve the browser dashboard + JSON API in this process.

    Reads state_snapshot.json only — it never touches the trading loop, so it
    starts (and stays up) whether or not a bot is running.
    """
    try:
        from monitoring.web_dashboard import run_web_dashboard
    except ImportError as exc:
        print(
            f"ERROR: web dashboard unavailable: {exc}\n"
            f"Install the dependencies with:  pip install -r requirements.txt",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        run_web_dashboard(
            config,
            host = getattr(args, "host", None),
            port = getattr(args, "port", None),
        )
    except ValueError as exc:          # unsafe host / missing token
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
    except ImportError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        pass


def _print_risk_events(events: "pd.DataFrame") -> None:
    """Summarise the stop-outs and circuit-breaker halts a back-test played."""
    stops   = events[events["type"] == "stop"]
    breaker = events[events["type"] == "breaker"]
    print("\n── Simulated risk events ──")
    if len(stops):
        pnl = stops["pnl_pct"].dropna()
        print(f"  Stop-outs        : {len(stops)}  (gap fills {int(stops['gap'].sum())})"
              f"   avg P&L {pnl.mean():+.2%}   in profit {(pnl > 0).mean():.0%}")
    if len(breaker):
        by_level = breaker["level"].value_counts().to_dict()
        print(f"  Breaker halts    : {len(breaker)}  {by_level}")


def _refuse_trend_core(config: dict, what: str) -> bool:
    """The walk-forward back-tester and the stress suite simulate the HMM pipeline."""
    mode = str((config.get("strategy") or {}).get("mode", "regime")).lower()
    if mode != "trend_core":
        return False
    logger.error(
        "%s simulates the regime pipeline, not strategy.mode trend_core — its numbers "
        "would belong to another strategy.  Use: python tools/trend_core_backtest.py "
        "--config <this profile>", what,
    )
    return True


def run_backtest(config: dict, args: argparse.Namespace) -> None:
    """Walk-forward backtester with optional benchmark comparison."""
    if _refuse_trend_core(config, "--backtest"):
        return
    from backtest.backtester  import Backtester
    from backtest.performance import PerformanceAnalyzer

    symbols = config["broker"]["symbols"]
    logger.info("Backtest: symbols=%s  start=%s  end=%s  compare=%s",
                symbols, args.start, args.end, args.compare)

    bars = _load_bars(symbols, args.start, args.end, config, verbose=args.verbose)

    min_req    = config["backtest"]["train_window"] + config["backtest"]["test_window"]
    primary    = _bars_for_symbol(bars, symbols[0])
    primary_n  = len(primary) if not primary.empty else len(bars)
    if primary_n < min_req:
        logger.error("Need ≥ %d bars; got %d.", min_req, primary_n)
        sys.exit(1)

    logger.info("Loaded %d bars for %s.", primary_n, symbols[0])

    backtester = Backtester(config, symbols)
    result     = backtester.run(bars, verbose=args.verbose, run_benchmarks=args.compare)

    perf     = PerformanceAnalyzer(config)
    nav_s    = result.combined_nav
    regime_s = (
        result.regime_history.set_index("timestamp")["regime"]
        if not result.regime_history.empty else None
    )
    perf_obj = perf.analyze(nav_series=nav_s, trade_log=result.all_trades,
                            regime_series=regime_s)
    perf.print_summary(perf_obj)

    if args.compare and result.benchmark_results:
        perf.print_benchmark_comparison(result.benchmark_results)

    events = result.metadata.get("events")
    if events is not None and len(events):
        _print_risk_events(events)

    if args.export:
        out = Path(args.export)
        out.mkdir(parents=True, exist_ok=True)
        if events is not None and len(events):
            events.to_csv(out / "events.csv", index=False)
        perf.export_csv(nav_s, result.all_trades, result.regime_history, str(out))
        logger.info("Results exported to %s", out.resolve())

    # NOTE: --backtest and --stress-test are mutually exclusive CLI modes;
    # to stress-test, run `python main.py --stress-test` separately.
    logger.info("Backtest complete.")


def run_stress(config: dict, args: argparse.Namespace) -> None:
    """Comprehensive stress-test suite."""
    if _refuse_trend_core(config, "--stress-test"):
        return
    from backtest.stress_test import StressTester

    symbols  = config["broker"]["symbols"]
    bars     = _load_bars(symbols, args.start, args.end, config, verbose=args.verbose)
    if isinstance(bars.index, pd.MultiIndex):
        bars = _bars_for_symbol(bars, symbols[0]).sort_index()

    tester   = StressTester(config, symbols)
    scenario = (args.scenario or "all").upper()
    logger.info("Stress test: scenario=%s  symbols=%s", scenario, symbols)

    if scenario == "ALL":
        print("\n═══ REGIME-TRADER — COMPREHENSIVE STRESS TEST SUITE ═══\n")
        results = tester.run_all_stress_tests(bars, verbose=args.verbose)
        tester.print_all_reports(results)
        print("\n── Named Scenarios ──")
        for label, res in tester.run_all_scenarios(bars).items():
            print(f"  {label:<26}  max_dd={res.max_drawdown:>+.2%}"
                  f"  triggers={len(res.risk_triggers_hit)}")
    elif scenario == "CRASH_INJECTION_MC":
        print(tester.run_crash_injection_montecarlo(bars, n_sims=args.n_sims,
                                                     verbose=args.verbose).summary())
    elif scenario == "GAP_RISK":
        print(tester.run_gap_risk_test(bars, verbose=args.verbose).summary())
    elif scenario == "MISCLASSIFICATION":
        print(tester.run_misclassification_test(bars, verbose=args.verbose).summary())
    elif scenario in tester.SCENARIOS:
        res = tester.run_scenario(bars, scenario, verbose=args.verbose)
        print(f"\nScenario : {res.scenario.label}")
        print(f"  Max DD        : {res.max_drawdown:>+.2%}")
        print(f"  DD duration   : {res.drawdown_duration_days} bars")
        print(f"  Recovery      : {res.recovery_days or 'N/A'} bars")
        print(f"  Risk triggers : {res.risk_triggers_hit or 'None'}")
    else:
        logger.error("Unknown scenario '%s'.", args.scenario)
        sys.exit(1)

    if args.export:
        Path(args.export).mkdir(parents=True, exist_ok=True)
        logger.info("Stress export to %s (summary above)", args.export)

    logger.info("Stress test complete.")


# ═══════════════════════════════════════════════════════════════════════════════
# Logging setup
# ═══════════════════════════════════════════════════════════════════════════════

def _setup_logging(verbose: bool) -> logging.Logger:
    """Configure logging; use monitoring.logger if available."""
    level = logging.DEBUG if verbose else logging.INFO
    try:
        from monitoring.logger import configure_root_logging, get_logger
        # Root handlers make module-level loggers (broker.order_executor,
        # data.market_data, …) visible in console and logs/main.log.
        configure_root_logging(level)
        return get_logger("main", level=level)
    except (ImportError, NotImplementedError):
        pass

    logging.basicConfig(
        level   = level,
        format  = "%(asctime)s  %(levelname)-8s  %(name)-20s  %(message)s",
        datefmt = "%Y-%m-%d %H:%M:%S",
        handlers = [logging.StreamHandler(sys.stdout)],
    )
    # Reduce noise from third-party libraries
    for noisy in ("urllib3", "websocket", "alpaca", "hpack", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    return logging.getLogger("regime-trader")


# ═══════════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    """
    Application entry point.

    1. Load .env (API keys / secrets).
    2. Parse CLI arguments.
    3. Configure logging.
    4. Load + validate settings.yaml.
    5. Apply --symbols override.
    6. Live-trading confirmation gate (when paper_trading=false).
    7. Dispatch to the appropriate mode.
    """
    # Force UTF-8 stdout/stderr so Rich box-drawing chars work on Windows cp1252
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    load_dotenv()

    parser = build_arg_parser()
    args   = parser.parse_args()

    # ── Logging ───────────────────────────────────────────────────────────────
    global logger
    logger = _setup_logging(args.verbose)
    logger.info("─── regime-trader starting ───")

    # ── Config ────────────────────────────────────────────────────────────────
    try:
        config = load_config(args.config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    # ── Symbol override ───────────────────────────────────────────────────────
    if args.symbols:
        config["broker"]["symbols"] = [s.upper() for s in args.symbols]
        logger.info("Symbol override: %s", config["broker"]["symbols"])

    # ── Offline modes (no broker connection needed) ───────────────────────────
    if args.backtest:
        try:
            run_backtest(config, args)
        except KeyboardInterrupt:
            logger.info("Backtest interrupted.")
        logger.info("─── regime-trader exiting ───")
        return

    if args.stress_test:
        try:
            run_stress(config, args)
        except KeyboardInterrupt:
            logger.info("Stress test interrupted.")
        logger.info("─── regime-trader exiting ───")
        return

    if args.dashboard:
        run_dashboard(config, args)
        logger.info("─── regime-trader exiting ───")
        return

    if getattr(args, "web_dashboard", False):
        run_web_dashboard_mode(config, args)
        logger.info("─── regime-trader exiting ───")
        return

    if args.train_only:
        try:
            run_train_only(config, args)
        except Exception as exc:
            logger.exception("train-only failed: %s", exc)
            sys.exit(1)
        logger.info("─── regime-trader exiting ───")
        return

    # ── Live mode — safety gate for real-money trading ────────────────────────
    paper = config.get("broker", {}).get("paper_trading", True)
    if not paper and not args.dry_run:
        logger.warning(
            "⚠️  LIVE TRADING MODE — paper_trading=false in settings.yaml"
        )
        try:
            ans = input("\nType 'CONFIRM LIVE' to proceed with real-money trading: ")
        except (EOFError, KeyboardInterrupt):
            ans = ""
        if ans.strip() != "CONFIRM LIVE":
            print("Aborted — set paper_trading: true or type the confirmation string.")
            sys.exit(0)

    # ── Live loop ─────────────────────────────────────────────────────────────
    try:
        run_live(config, args)
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    except Exception:
        logger.exception("Fatal unhandled error.")
        sys.exit(1)

    logger.info("─── regime-trader exiting ───")


if __name__ == "__main__":
    main()
