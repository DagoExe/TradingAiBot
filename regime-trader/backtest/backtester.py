"""
backtest/backtester.py
======================
Allocation-based walk-forward backtester.

This is NOT a trade-entry/exit simulator.
It sets a target portfolio ALLOCATION each bar based on the detected
volatility regime and rebalances when allocation changes >10 %.
This mirrors how real systematic strategies are deployed.

LIVE-EQUIVALENT RISK CAPS
-------------------------
Raw strategy allocations (95 % / 60 %, 1.25× leverage) are passed through
the same RiskManager sizing rules the live pipeline applies before any
order: per-signal 1%-risk sizing, regime max, 15 % single-position cap,
overnight gap-risk cap, and the 80 % gross-exposure limit.  The simulated
equity curve therefore reflects the allocations the live system would
actually trade, not the theoretical strategy targets.
(Not simulated: max_concurrent, correlation/sector checks, buying power.)

Walk-forward design
-------------------
IS  = 252 bars (1 year)  — HMM training + BIC model selection
OOS = 126 bars (6 months) — out-of-sample evaluation
Step = 126 bars (non-overlapping OOS windows)

Fold N:
  train [start, start + IS)
  test  [start + IS, start + IS + OOS)

For each OOS bar t:
  1. Features are computed on ALL bars 0…t  (no look-ahead bias)
  2. HMM forward algorithm → filtered regime state
  3. Strategy signal → target_allocation
  4. If |target − current| > 10 % → schedule rebalance at bar t+1 open
  5. Mark to market at bar t close

Fill delay (critical anti-look-ahead measure)
---------------------------------------------
Signal generated at bar N close → executed at bar N+1 open.
Never trade on the same bar where the signal was produced.

Allocation arithmetic (single-symbol example)
---------------------------------------------
equity         = cash + shares × current_price
target_shares  = int(equity × target_allocation / current_price)
delta          = target_shares − current_shares
cash          -= delta × fill_price   (includes slippage)
shares         = target_shares

For leverage > 1.0 (e.g., 1.25× LowVolBull):
  target_shares × price > equity  →  cash goes negative (margin).
  equity = cash + shares × price is still correct.
  Alpaca supports 2× overnight leverage.

Multi-symbol portfolio
----------------------
``backtest.sizing: pooled`` (default): per-symbol allocation =
target_allocation / n_symbols — the per-signal sizes are summed, capped
once at the exposure limit and split equally.

``backtest.sizing: per_symbol``: each symbol's signal goes through the live
``RiskManager.validate_signal`` in symbol order, against the simulated book
(heat cap with the session's planned slots, exposure / sector / correlation
limits, first come first served as live), and each position is traded on
its own 10 % drift the way ``OrderExecutor.execute_signal`` does.  A buy
whose stop the open has already crossed is skipped, as live skips it.

HMM is trained on the PRIMARY symbol (symbols[0] or configurable).
The regime signal is applied uniformly to all symbols.

News / event filter
-------------------
With ``news.enabled`` the per-symbol sizing asks ``core.news_filter`` about
every signal before it is validated — the call the live session planner makes
— reading the disk cache only (``data/cache/news/``; fill it with
``tools/news_cache.py``).  ``news.enforce: false`` only logs what the filter
would have stopped (``BacktestResult.metadata["filter_log"]``): the run is
then the unfiltered one, bar for bar.  Pooled sizing never sees the filter.

Null regime sources
-------------------
``hmm.regime_source: constant | shuffled`` replace the regime with a null
(see backtest/regime_nulls.py): one tier on every bar, or the model's own
out-of-sample path with its runs in a seeded random order.  Everything else
— symbols, signals, sizing, stops — is the same, so the difference to the
``hmm`` run is what the regime's timing is worth.  The fitted paths are kept
on the instance, so re-running with another ``set_shuffle_seed`` does not
refit the HMM.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Optional

import numpy as np
import pandas as pd

from backtest.regime_nulls import (
    NULL_SOURCES,
    RegimeStep,
    ReplayEngine,
    constant_regime,
    shuffled_steps,
)
from core.hmm_engine import HMMEngine, build_regime_engine
from core.news_filter import EntryFilter, entry_blocked
from core.regime_strategies import (
    Direction,
    StopPolicy,
    StrategyOrchestrator,
    profit_trail_stop,
    ratchet_stop,
)
from core.risk_manager import (
    CircuitBreaker,
    CircuitBreakerLevel,
    PortfolioState,
    Position,
    RiskManager,
    plan_slots,
)
from data.feature_engineering import FeatureEngineer

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Internal data containers
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BacktestConfig:
    """Resolved backtest parameters (from settings.yaml ``backtest`` section)."""

    slippage_pct:    float = 0.0005
    initial_capital: float = 100_000.0
    train_window:    int   = 252
    test_window:     int   = 126
    step_size:       int   = 126
    # Bars skipped before the first training window so its features have their
    # indicator history behind them (SMA-200 + 252-bar z-score first go valid
    # at bar ~162).  Without it every IS window loses ~160 of its 252 bars.
    feature_warmup:  int   = 170
    risk_free_rate:  float = 0.045
    rebalance_threshold: float = 0.10
    commission:      float = 0.0         # Alpaca is commission-free
    # Opt-in realism.  Off, the simulation only follows the allocation model;
    # on, it also plays the protective stops and the drawdown circuit breaker.
    simulate_stops:           bool = False
    simulate_circuit_breaker: bool = False
    # Bars the book stays flat after a HALT_ALL (live: until the operator
    # deletes the lock file after a manual review).
    halt_all_resume_bars:     int  = 21
    # "pooled": one total allocation split equally across the symbols.
    # "per_symbol": every symbol sized and traded through the live risk rules.
    sizing:                   str  = "pooled"
    # Flat fee charged on every SELL fill, in account currency.  0 = off.
    # Alpaca takes no commission but passes the regulatory fees on, rounded
    # up to the cent: nothing on a 100k book, a visible drag on a 200 one.
    sell_fee_usd:             float = 0.0


@dataclass
class SimulationState:
    """Mutable portfolio state threaded through the OOS simulation."""

    equity:           float
    cash:             float
    positions:        dict            # symbol → float (shares)
    current_allocation: float         # last committed target allocation
    pending_rebalance: bool
    pending_allocation: float
    peak_equity:      float
    daily_open_equity: float
    # Per-symbol protective-stop bookkeeping (used when simulate_stops is on)
    entry_prices:     dict = field(default_factory=dict)   # symbol → avg entry
    stops:            dict = field(default_factory=dict)   # symbol → live stop price
    stopped:          set  = field(default_factory=set)    # flat after a stop-out, awaiting re-entry
    pending_stops:    dict = field(default_factory=dict)   # symbol → stop for the pending rebalance
    reentry:          dict = field(default_factory=dict)   # symbol → stop for a pending single-name re-entry
    reentry_alloc:    float = 0.0                          # per-symbol allocation for those re-entries
    bar:              int  = 0                             # index of the bar being simulated
    entry_bars:       dict = field(default_factory=dict)   # symbol → bar the position was opened on
    stop_outs:        dict = field(default_factory=dict)   # symbol → (bar, fill price) of its last stop-out
    pending_blocked:  set  = field(default_factory=set)    # names the pending rebalance must not buy
    pending_orders:   dict = field(default_factory=dict)   # per_symbol: symbol → (NAV fraction, stop)


@dataclass
class FoldIndices:
    """Absolute integer indices into the primary-symbol bar array."""

    fold_id:     int
    train_start: int
    train_end:   int    # exclusive upper bound
    test_start:  int
    test_end:    int    # exclusive upper bound


# Public dataclasses (re-exported for callers)

@dataclass
class FoldResult:
    """Results for a single walk-forward fold."""

    fold_id:           int
    train_start:       pd.Timestamp
    train_end:         pd.Timestamp
    test_start:        pd.Timestamp
    test_end:          pd.Timestamp
    nav_series:        pd.Series           # daily NAV during test period
    regime_series:     pd.Series           # daily regime labels
    trade_log:         pd.DataFrame        # one row per rebalance event
    n_states_selected: int
    bic:               float
    performance:       Optional[dict] = None
    exposure_series:   Optional[pd.Series] = None      # gross exposure / NAV at each close
    regime_detail:     Optional[pd.DataFrame] = None   # per bar: strategy tier, state, posterior


@dataclass
class BacktestResult:
    """Aggregated results across all walk-forward folds."""

    folds:            list[FoldResult]
    combined_nav:     pd.Series             # stitched OOS equity curve
    performance:      dict                  # from PerformanceAnalyzer
    regime_breakdown: pd.DataFrame
    all_trades:       pd.DataFrame
    regime_history:   pd.DataFrame
    metadata:         dict = field(default_factory=dict)
    benchmark_results: Optional[dict] = None


class _SimCircuitBreaker(CircuitBreaker):
    """The live circuit breaker, minus the lock file it would write on HALT_ALL."""

    def _write_halt_lock_file(self, portfolio_state) -> None:   # noqa: D401
        return None


class _MirrorBreaker:
    """
    Stands in for the RiskManager's own breaker in ``per_symbol`` sizing.

    The simulation runs the real breaker itself (halts, liquidation, resume);
    validate_signal only needs to know the level so that REDUCE halves the
    size and forces 1.0× leverage exactly as it does live.
    """

    def __init__(self) -> None:
        self.level = CircuitBreakerLevel.NONE

    @property
    def is_halted(self) -> bool:
        return False                 # the simulation never asks for orders while halted

    @property
    def is_reducing(self) -> bool:
        return self.level in (CircuitBreakerLevel.REDUCE_DAILY, CircuitBreakerLevel.REDUCE_WEEKLY)

    def update(self, portfolio_state):   # noqa: D401 - the simulation feeds the real one
        return None

    def is_lock_file_present(self) -> bool:
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Backtester
# ─────────────────────────────────────────────────────────────────────────────

class Backtester:
    """
    Walk-forward allocation backtester.

    Parameters
    ----------
    config  : dict   Full settings dict.
    symbols : list[str]   Symbol universe.
    """

    def __init__(self, config: dict, symbols: list[str]) -> None:
        self.config  = config
        self.symbols = symbols

        raw_cfg = config.get("backtest", {})
        self._bt_config = BacktestConfig(
            slippage_pct         = raw_cfg.get("slippage_pct",    0.0005),
            initial_capital      = raw_cfg.get("initial_capital", 100_000.0),
            train_window         = raw_cfg.get("train_window",    252),
            test_window          = raw_cfg.get("test_window",     126),
            step_size            = raw_cfg.get("step_size",       126),
            feature_warmup       = raw_cfg.get("feature_warmup",  170),
            risk_free_rate      = raw_cfg.get("risk_free_rate",  0.045),
            rebalance_threshold  = config.get("strategy", {}).get(
                "rebalance_threshold", 0.10
            ),
            simulate_stops           = bool(raw_cfg.get("simulate_stops", False)),
            simulate_circuit_breaker = bool(raw_cfg.get("simulate_circuit_breaker", False)),
            halt_all_resume_bars     = int(raw_cfg.get("halt_all_resume_bars", 21)),
            sizing                   = str(raw_cfg.get("sizing", "pooled")).lower(),
            sell_fee_usd             = max(0.0, float(raw_cfg.get("sell_fee_usd", 0.0) or 0.0)),
        )
        if self._bt_config.sizing not in ("pooled", "per_symbol"):
            raise ValueError(
                f"backtest.sizing must be 'pooled' or 'per_symbol', got {self._bt_config.sizing!r}"
            )
        self._trailing_cfg = config.get("strategy", {}).get("trailing_stop", {}) or {}
        self._stop_policy  = StopPolicy.from_config(config)
        self._risk_cfg     = config.get("risk", {}) or {}
        # Running state shared across folds: all-time equity peak and a log of
        # stop-outs / breaker events (exposed on BacktestResult.metadata).
        self._peak_equity: float = self._bt_config.initial_capital
        self._halt_left:   int   = 0          # bars a HALT_ALL still has to run (spans folds)
        self._events: list[dict] = []
        # Every simulated fill (BacktestResult.metadata["fills"]): what the
        # run traded, what it paid in slippage and fees, and which fills
        # opened a position — the raw material for cost and turnover figures.
        self._fills:  list[dict] = []
        # A no-margin profile (risk.max_leverage 1.0) can only spend its cash;
        # a margin one has Reg-T's 2× overnight buying power.
        self._bp_mult = 2.0 if float(self._risk_cfg.get("max_leverage", 1.25)) > 1.0 else 1.0
        # News / event filter (news.*): the live planner's own EntryFilter,
        # over the disk cache.  None while news.enabled is false.  It acts
        # through RiskManager.validate_signal, so only per-symbol sizing has it.
        self._entry_filter = EntryFilter.from_config(config)
        self._filter_log: list[dict] = []
        if self._entry_filter is not None and self._bt_config.sizing != "per_symbol":
            logger.warning("news.enabled needs backtest.sizing: per_symbol — the filter is ignored")
            self._entry_filter = None

        # Same switch the live executor reads: fractional lots to 3 dp, else whole shares.
        self._fractional = bool(config.get("broker", {}).get("fractional_shares", False))

        self._feature_engineer = FeatureEngineer(config)
        # Same RiskManager as live — used to cap simulated allocations with
        # the live per-signal sizing rules (1% risk, regime max, 15% single
        # position, overnight gap cap) plus the gross-exposure limit.
        self._risk_manager  = RiskManager(config)
        self._max_exposure  = float(config.get("risk", {}).get("max_exposure", 0.80))
        # per_symbol sizing: a second RiskManager that validates every signal
        # the way live does; its breaker only mirrors the simulated one.
        self._live_risk = None
        if self._bt_config.sizing == "per_symbol":
            self._live_risk = RiskManager(config)
            self._live_risk._circuit_breaker = _MirrorBreaker()
        self._sizing = self._bt_config.sizing      # this run's; see run()
        # Regime source.  The null ones (constant / shuffled) are back-test only.
        hmm_cfg = config.get("hmm", {}) or {}
        self._regime_source = str(hmm_cfg.get("regime_source", "hmm")).lower()
        self._shuffle_seed  = int(hmm_cfg.get("shuffle_seed", 0) or 0)
        self._constant_tier = str(hmm_cfg.get("constant_tier", "mid")).lower()
        if self._regime_source == "constant":
            constant_regime(self._constant_tier)          # validates the tier
        # shuffled: fold → (fit result, model path, tiers), reused by later runs on the same bars
        self._paths: dict = {}
        self._paths_key = None
        self._oos_exposure: Optional[pd.Series] = None
        self._oos_detail:   Optional[pd.DataFrame] = None
        self._sectors       = dict(config.get("broker", {}).get("sectors", {}) or {})
        self._min_order_usd = float(config.get("broker", {}).get("min_order_usd", 100.0))
        # Lazily import to avoid circular dependency at module level
        self._perf_analyzer = None

    def set_shuffle_seed(self, seed: int) -> None:
        """Seed of the run order for ``regime_source: shuffled`` (the fitted paths are kept)."""
        self._shuffle_seed = int(seed)

    # ─────────────────────────────────────────────────────────────────────────
    # Main entry point
    # ─────────────────────────────────────────────────────────────────────────

    def run(
        self,
        bars:      pd.DataFrame,
        benchmark: Optional[pd.Series] = None,
        verbose:   bool = True,
        run_benchmarks: bool = False,
    ) -> BacktestResult:
        """
        Execute the full walk-forward backtest.

        Parameters
        ----------
        bars            : pd.DataFrame
            OHLCV data.  Either a simple timestamp-indexed DataFrame (single
            symbol) or a ``(symbol, timestamp)`` multi-index DataFrame.
        benchmark       : pd.Series, optional
            External benchmark NAV series for comparison.
        verbose         : bool
        run_benchmarks  : bool
            If True, automatically run buy-and-hold, SMA200, and random
            benchmarks and include them in the result.

        Returns
        -------
        BacktestResult
        """
        from backtest.performance import PerformanceAnalyzer

        bars_by_sym = self._normalize_bars(bars)
        self._validate_bars(bars_by_sym)

        # One series copied to every symbol (the stress tests do this) cannot be
        # sized per symbol: the copies are 100 % correlated and the live
        # correlation check would admit exactly one of them.
        self._sizing = self._bt_config.sizing
        if (self._sizing == "per_symbol" and len(self.symbols) > 1
                and not isinstance(bars.index, pd.MultiIndex)):
            logger.warning(
                "per_symbol sizing needs one series per symbol; this one is copied to "
                "%d symbols — sizing pooled for this run", len(self.symbols),
            )
            self._sizing = "pooled"

        primary  = bars_by_sym[self.symbols[0]]
        data_key = (tuple(self.symbols), len(primary), primary.index[0], primary.index[-1],
                    float(primary["close"].sum()))
        if data_key != self._paths_key:          # other bars: the kept paths do not apply
            self._paths, self._paths_key = {}, data_key
        if self._live_risk is not None:
            # A fresh one per run: its duplicate-order guard remembers the last
            # order time per symbol, and a second run's bars start BEFORE the
            # first run's last ones — every entry would read as a duplicate.
            self._live_risk = RiskManager(self.config)
            self._live_risk._circuit_breaker = _MirrorBreaker()

        fold_indices = self._build_folds(bars_by_sym)
        if not fold_indices:
            raise ValueError(
                f"Not enough data for walk-forward. Need ≥ "
                f"{self._bt_config.train_window + self._bt_config.test_window} bars; "
                f"got {len(bars_by_sym[self.symbols[0]])}."
            )

        logger.info(
            "Backtester.run: symbols=%s  folds=%d  IS=%d bars  OOS=%d bars",
            self.symbols, len(fold_indices),
            self._bt_config.train_window, self._bt_config.test_window,
        )

        fold_results: list[FoldResult] = []
        current_nav   = self._bt_config.initial_capital
        self._peak_equity = current_nav
        self._halt_left   = 0
        self._events      = []
        self._fills       = []
        self._filter_log  = []

        for fi in fold_indices:
            if verbose:
                primary = bars_by_sym[self.symbols[0]]
                logger.info(
                    "  Fold %d/%d  IS: %s → %s  OOS: %s → %s",
                    fi.fold_id + 1, len(fold_indices),
                    primary.index[fi.train_start].date(),
                    primary.index[fi.train_end - 1].date(),
                    primary.index[fi.test_start].date(),
                    primary.index[fi.test_end - 1].date(),
                )

            result = self.run_single_fold(
                bars_by_sym, fi, fi.fold_id, current_nav
            )
            fold_results.append(result)
            current_nav = float(result.nav_series.iloc[-1]) if not result.nav_series.empty else current_nav

        combined_nav   = self._stitch_nav_series(fold_results)
        expo_parts     = [f.exposure_series for f in fold_results if f.exposure_series is not None]
        exposure       = pd.concat(expo_parts).sort_index() if expo_parts else pd.Series(dtype=float)
        detail_parts   = [f.regime_detail for f in fold_results if f.regime_detail is not None]
        regime_detail  = pd.concat(detail_parts, ignore_index=True) if detail_parts else pd.DataFrame()
        all_trades     = self._concat_trade_logs(fold_results)
        regime_history = self._concat_regime_history(fold_results)

        self._perf_analyzer = PerformanceAnalyzer(self.config)
        performance = self._perf_analyzer.analyze(
            nav_series    = combined_nav,
            trade_log     = all_trades,
            regime_series = regime_history["regime"] if not regime_history.empty else None,
            benchmark     = benchmark,
        )

        # Regime breakdown table
        regime_breakdown = self._perf_analyzer.regime_breakdown(
            returns = combined_nav.pct_change().dropna(),
            regimes = regime_history.set_index("timestamp")["regime"].reindex(
                combined_nav.index
            ).ffill() if not regime_history.empty else pd.Series(dtype=str),
        ) if not regime_history.empty else pd.DataFrame()

        bench_results = None
        if run_benchmarks:
            bench_results = self._run_benchmarks(bars_by_sym, combined_nav)

        result = BacktestResult(
            folds            = fold_results,
            combined_nav     = combined_nav,
            performance      = performance.__dict__ if hasattr(performance, "__dict__")
                               else vars(performance),
            regime_breakdown = regime_breakdown,
            all_trades       = all_trades,
            regime_history   = regime_history,
            benchmark_results = bench_results,
            metadata         = {
                "n_folds":        len(fold_results),
                "symbols":        self.symbols,
                "train_window":   self._bt_config.train_window,
                "test_window":    self._bt_config.test_window,
                "initial_capital": self._bt_config.initial_capital,
                "simulate_stops":           self._bt_config.simulate_stops,
                "simulate_circuit_breaker": self._bt_config.simulate_circuit_breaker,
                "events": pd.DataFrame(self._events),
                "fills":  pd.DataFrame(self._fills),
                "filter_log": pd.DataFrame(self._filter_log),
                "exposure": exposure,
                "regimes":  regime_detail,
                "regime_source": self._regime_source,
            },
        )

        if verbose:
            self._perf_analyzer.print_summary(performance)
            if bench_results:
                self._perf_analyzer.print_benchmark_comparison(bench_results)

        return result

    # ─────────────────────────────────────────────────────────────────────────
    # Single fold
    # ─────────────────────────────────────────────────────────────────────────

    def run_single_fold(
        self,
        bars_by_sym:  dict[str, pd.DataFrame],
        fold_indices: FoldIndices,
        fold_id:      int = 0,
        start_nav:    float = 100_000.0,
    ) -> FoldResult:
        """
        Execute one IS/OOS fold.

        Parameters
        ----------
        bars_by_sym  : dict[str, pd.DataFrame]   Full history per symbol.
        fold_indices : FoldIndices
        fold_id      : int
        start_nav    : float   Starting equity for this fold.

        Returns
        -------
        FoldResult
        """
        primary_sym  = self.symbols[0]
        primary_bars = bars_by_sym[primary_sym]

        if self._regime_source in NULL_SOURCES:
            return self._null_fold(bars_by_sym, fold_indices, fold_id, start_nav)

        # ── IS: train HMM ────────────────────────────────────────────────────
        is_feats   = self._is_features(primary_bars, fold_indices)

        engine = build_regime_engine(self.config.get("hmm", {}))

        fit_result = None
        try:
            if len(is_feats) >= self.config.get("hmm", {}).get("min_train_bars", 80):
                fit_result = engine.fit(is_feats)
            else:
                logger.warning("Fold %d: only %d valid feature bars — using 3-state fallback.",
                               fold_id, len(is_feats))
                fallback_cfg = {**self.config.get("hmm", {}),
                                "n_candidates": [3], "n_init": 3, "min_train_bars": 20}
                engine2 = build_regime_engine(fallback_cfg)
                fit_result = engine2.fit(is_feats)
                engine = engine2
        except Exception as exc:
            logger.error("Fold %d: HMM fit failed: %s", fold_id, exc)
            return self._empty_fold_result(fold_id, fold_indices, primary_bars, start_nav)

        orchestrator = StrategyOrchestrator(
            self.config, fit_result.regime_infos, self.symbols
        )

        # ── OOS: bar-by-bar simulation ────────────────────────────────────────
        nav_series, regime_series, trade_log = self._run_oos_simulation(
            bars_by_sym, fold_indices, engine, orchestrator, start_nav
        )

        return self._fold_result(primary_bars, fold_indices, fold_id, nav_series,
                                 regime_series, trade_log, fit_result.n_states, fit_result.bic)

    def _fold_result(self, primary_bars, fi, fold_id, nav_series, regime_series, trade_log,
                     n_states, bic) -> FoldResult:
        te = fi.test_end - 1
        return FoldResult(
            fold_id           = fold_id,
            train_start       = primary_bars.index[fi.train_start],
            train_end         = primary_bars.index[fi.train_end - 1],
            test_start        = primary_bars.index[fi.test_start],
            test_end          = primary_bars.index[min(te, len(primary_bars) - 1)],
            nav_series        = nav_series,
            regime_series     = regime_series,
            trade_log         = trade_log,
            n_states_selected = n_states,
            bic               = bic,
            exposure_series   = self._oos_exposure,
            regime_detail     = self._oos_detail,
        )

    def _null_fold(
        self,
        bars_by_sym:  dict[str, pd.DataFrame],
        fi:           FoldIndices,
        fold_id:      int,
        start_nav:    float,
    ) -> FoldResult:
        """
        One fold under a null regime source: the same simulation, fed a
        prepared regime path through :class:`ReplayEngine`.

        ``constant`` — every bar in ``hmm.constant_tier``.
        ``shuffled`` — the HMM fitted exactly as for ``hmm``, its OOS path
        computed bar by bar as the simulation would (kept for later seeds),
        and the runs of that path permuted with ``(shuffle_seed, fold)``.
        """
        primary_bars = bars_by_sym[self.symbols[0]]
        n_bars       = fi.test_end - fi.test_start
        if self._regime_source == "constant":
            infos, step   = constant_regime(self._constant_tier)
            orchestrator  = StrategyOrchestrator(self.config, infos, self.symbols)
            engine        = ReplayEngine([step] * n_bars)
            n_states, bic = 1, float("nan")
        else:
            key = (fold_id, fi.train_start, fi.test_start, fi.test_end)
            if key not in self._paths:
                self._paths[key] = self._model_path(primary_bars, fi, fold_id)
            fit_result, steps, tiers = self._paths[key]
            if fit_result is None:
                return self._empty_fold_result(fold_id, fi, primary_bars, start_nav)
            orchestrator  = StrategyOrchestrator(self.config, fit_result.regime_infos, self.symbols)
            engine        = ReplayEngine(shuffled_steps(steps, tiers, self._shuffle_seed, fold_id))
            n_states, bic = fit_result.n_states, fit_result.bic

        nav_series, regime_series, trade_log = self._run_oos_simulation(
            bars_by_sym, fi, engine, orchestrator, start_nav
        )
        return self._fold_result(primary_bars, fi, fold_id, nav_series, regime_series,
                                 trade_log, n_states, bic)

    def _model_path(self, primary_bars: pd.DataFrame, fi: FoldIndices, fold_id: int):
        """
        Fit the HMM on the fold's IS window as :meth:`run_single_fold` does and
        walk it over the OOS bars as :meth:`_run_oos_simulation` does (features
        on all history up to the bar, forward update, flicker read after it).
        Returns ``(fit_result, steps, tiers)``; ``fit_result`` None if the fit failed.
        """
        hmm_cfg  = {**self.config.get("hmm", {}), "regime_source": "hmm"}
        is_feats = self._is_features(primary_bars, fi)
        engine   = build_regime_engine(hmm_cfg)
        try:
            if len(is_feats) >= hmm_cfg.get("min_train_bars", 80):
                fit_result = engine.fit(is_feats)
            else:
                engine = build_regime_engine({**hmm_cfg, "n_candidates": [3], "n_init": 3,
                                              "min_train_bars": 20})
                fit_result = engine.fit(is_feats)
        except Exception as exc:
            logger.error("Fold %d: HMM fit failed: %s", fold_id, exc)
            return None, [], []
        orchestrator = StrategyOrchestrator(self.config, fit_result.regime_infos, self.symbols)

        engine._last_log_alpha = None
        engine._stability_filter.reset()
        steps: list[Optional[RegimeStep]] = []
        for t in range(fi.test_start, fi.test_end):
            feats = self._feature_engineer.build_hmm_features(primary_bars.iloc[: t + 1])
            if feats.empty:
                steps.append(None)
                continue
            try:
                state = engine.update_regime_online(
                    feats.iloc[-1].values.astype(np.float64), primary_bars.index[t])
            except Exception:
                steps.append(None)
                continue
            steps.append(RegimeStep(state=state, flickering=bool(engine.is_flickering()),
                                    flicker_rate=float(engine.get_regime_flicker_rate() or 0.0)))
        tiers = [orchestrator.strategy_for(s.state.state_id).vol_tier if s else None for s in steps]
        return fit_result, steps, tiers

    def _is_features(
        self,
        primary_bars: pd.DataFrame,
        fi:           FoldIndices,
    ) -> pd.DataFrame:
        """
        HMM features for the IS window, built like the OOS ones.

        The features are computed on the history up to ``train_end`` and only
        then cut to the training window.  Computing them on the window alone
        wastes its first ~160 bars on indicator warm-up (leaving ~91 of 252)
        and trains the HMM on features scaled differently from the ones it
        sees out of sample, where they are built from the whole history.
        Every feature is causal, so row t never depends on a bar after t and
        nothing after ``train_end`` is touched.
        """
        feats = self._feature_engineer.build_hmm_features(
            primary_bars.iloc[: fi.train_end]
        )
        return feats.loc[feats.index >= primary_bars.index[fi.train_start]]

    # ─────────────────────────────────────────────────────────────────────────
    # OOS bar-by-bar simulation
    # ─────────────────────────────────────────────────────────────────────────

    def _run_oos_simulation(
        self,
        bars_by_sym:  dict[str, pd.DataFrame],
        fi:           FoldIndices,
        engine:       HMMEngine,
        orchestrator: StrategyOrchestrator,
        start_nav:    float,
    ) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
        """
        Walk through the OOS window one bar at a time.

        Strict causal ordering:
          • Bar t close → compute features + regime + signal (pending)
          • Bar t+1 open → execute pending rebalance
          • Bar t+1 close → mark to market

        With ``backtest.simulate_stops`` the bar also plays the protective
        stops (filled at the stop, or at the open on a gap) and ratchets them
        at the close; a stopped name re-enters at the next open while its
        signal is still LONG, as the live executor would.

        With ``backtest.simulate_circuit_breaker`` the live CircuitBreaker
        judges the close: REDUCE halves the target, a HALT liquidates the book
        and blocks trading until its scope ends (day / week; HALT_ALL waits
        ``halt_all_resume_bars`` and restarts from a fresh equity peak, the
        stand-in for the operator deleting the lock file).  A halt exits at
        the breaker threshold, not at the close (a gap through it fills at
        the open): daily bars cannot see the intraday path, so the loss is
        capped where the breaker would have fired.

        Parameters
        ----------
        bars_by_sym  : dict   Full history per symbol.
        fi           : FoldIndices
        engine       : HMMEngine   Fitted on IS data.
        orchestrator : StrategyOrchestrator
        start_nav    : float

        Returns
        -------
        tuple[pd.Series, pd.Series, pd.DataFrame]
            (nav_series, regime_series, trade_log)
        """
        primary_sym  = self.symbols[0]
        primary_bars = bars_by_sym[primary_sym]
        cfg          = self._bt_config
        sim_stops    = cfg.simulate_stops
        sim_cb       = cfg.simulate_circuit_breaker

        # Reset engine's online state for fresh OOS inference
        engine._last_log_alpha = None
        engine._stability_filter.reset()

        state = SimulationState(
            equity            = start_nav,
            cash              = start_nav,
            positions         = {sym: 0.0 for sym in self.symbols},
            current_allocation= 0.0,
            pending_rebalance = False,
            pending_allocation= 0.0,
            peak_equity       = max(start_nav, self._peak_equity) if sim_cb else start_nav,
            daily_open_equity = start_nav,
        )

        nav_records:    list[dict] = []
        regime_records: list[dict] = []
        trade_records:  list[dict] = []
        replay = getattr(engine, "replays", False)

        risk_cfg   = self._risk_cfg
        breaker    = _SimCircuitBreaker(risk_cfg) if sim_cb else None
        halt_left  = self._halt_left if sim_cb else 0      # bars of HALT_ALL still to serve
        prev_date  = None
        prev_week  = None
        day_open_eq  = start_nav
        week_open_eq = start_nav
        last_equity  = start_nav

        if halt_left > 0:       # a HALT_ALL from the previous fold is still in force
            breaker.update(SimpleNamespace(
                daily_pnl=0.0, weekly_pnl=0.0, drawdown_from_peak=-1.0, timestamp=None,
                positions={}, equity=start_nav, regime_name=None,
            ))

        for t in range(fi.test_start, fi.test_end):
            ts = primary_bars.index[t]
            state.bar = t

            # ── Session rollover: daily / weekly breaker resets ───────────────
            if sim_cb:
                day, week = ts.date(), ts.date().isocalendar()[:2]
                if prev_date is not None and day != prev_date:
                    day_open_eq = last_equity
                    breaker.reset_daily(ts)
                    if week != prev_week:
                        week_open_eq = last_equity
                        breaker.reset_weekly(ts)
                prev_date, prev_week = day, week
                if halt_left > 0:
                    halt_left -= 1
                    if halt_left == 0:   # the operator has reviewed and restarts the bot
                        breaker = _SimCircuitBreaker(risk_cfg)
                        state.peak_equity = self._peak_equity = last_equity   # fresh peak

            # ── Current bar's prices ──────────────────────────────────────────
            open_prices:  dict[str, float] = {}
            close_prices: dict[str, float] = {}
            low_prices:   dict[str, float] = {}
            for sym in self.symbols:
                sb = bars_by_sym[sym]
                if t < len(sb):
                    open_prices[sym]  = float(sb.iloc[t]["open"])
                    close_prices[sym] = float(sb.iloc[t]["close"])
                    low_prices[sym]   = float(sb.iloc[t]["low"])
                else:
                    open_prices[sym] = close_prices[sym] = low_prices[sym] = float(sb.iloc[-1]["close"])

            halted = sim_cb and breaker.is_halted

            # ── Execute pending orders at this bar's OPEN ─────────────────────
            if not halted:
                if state.pending_rebalance:
                    trade_rec = self._execute_rebalance(
                        state, open_prices, state.pending_allocation, ts,
                        stops=state.pending_stops, skip=state.pending_blocked,
                    )
                    if trade_rec:
                        trade_records.append(trade_rec)
                    state.pending_rebalance = False
                    state.pending_stops = {}
                    state.pending_blocked = set()
                if state.pending_orders:
                    trade_rec = self._execute_orders(state, open_prices, ts)
                    if trade_rec:
                        trade_records.append(trade_rec)
                if state.reentry:
                    trade_rec = self._execute_reentries(state, open_prices, ts)
                    if trade_rec:
                        trade_records.append(trade_rec)

            open_equity = state.cash + sum(
                state.positions[sym] * open_prices[sym] for sym in self.symbols
            )

            # ── Protective stops fire intraday ────────────────────────────────
            if sim_stops:
                self._check_stops(state, ts, open_prices, low_prices, fi.fold_id)

            # ── Mark to market at CLOSE ───────────────────────────────────────
            equity = state.cash + sum(
                state.positions[sym] * close_prices[sym] for sym in self.symbols
            )

            # ── Circuit breaker judges the close ──────────────────────────────
            reduce_mult = 1.0
            if sim_cb:
                peak_now = max(state.peak_equity, equity)
                prev_level = breaker.level
                breaker.update(SimpleNamespace(
                    daily_pnl          = equity / day_open_eq - 1.0 if day_open_eq > 0 else 0.0,
                    weekly_pnl         = equity / week_open_eq - 1.0 if week_open_eq > 0 else 0.0,
                    drawdown_from_peak = equity / peak_now - 1.0 if peak_now > 0 else 0.0,
                    timestamp          = ts,
                    positions          = {s: q for s, q in state.positions.items() if q > 1e-9},
                    equity             = equity,
                    regime_name        = None,
                ))
                if breaker.is_halted and any(q > 1e-9 for q in state.positions.values()):
                    floor = {
                        "HALT_DAILY":  day_open_eq  * (1.0 - float(risk_cfg.get("daily_dd_halt", 0.03))),
                        "HALT_WEEKLY": week_open_eq * (1.0 - float(risk_cfg.get("weekly_dd_halt", 0.07))),
                        "HALT_ALL":    peak_now     * (1.0 - float(risk_cfg.get("max_dd_from_peak", 0.10))),
                    }[breaker.level.value]
                    exit_equity = max(equity, min(floor, open_equity))
                    equity = self._liquidate(
                        state, close_prices, exit_equity, ts, breaker.level.value, fi.fold_id
                    )
                if breaker.level.value == "HALT_ALL" and prev_level.value != "HALT_ALL":
                    halt_left = max(1, cfg.halt_all_resume_bars)
                reduce_mult = 0.5 if breaker.is_reducing else 1.0
                halted = breaker.is_halted

            state.equity      = equity
            state.peak_equity = max(state.peak_equity, equity)
            if sim_cb:
                self._peak_equity = max(self._peak_equity, state.peak_equity)
            last_equity = equity
            gross   = sum(state.positions[s] * close_prices[s] for s in self.symbols)
            nav_rec = {"timestamp": ts, "nav": equity,
                       "exposure": gross / equity if equity > 0 else 0.0}

            if halted:
                nav_records.append(nav_rec)
                continue

            if replay:
                # ── Null regime source: the prepared path, no features ────────
                regime_state = engine.state_at(t - fi.test_start, ts)
                if regime_state is None:
                    nav_records.append(nav_rec)
                    continue
            else:
                # ── Feature computation on ALL history up to bar t ────────────
                history = primary_bars.iloc[: t + 1]
                hmm_feats = self._feature_engineer.build_hmm_features(history)

                if hmm_feats.empty:
                    nav_records.append(nav_rec)
                    continue

                # ── Online regime inference (forward algorithm) ───────────────
                try:
                    obs = hmm_feats.iloc[-1].values.astype(np.float64)
                    regime_state = engine.update_regime_online(obs, ts)
                except Exception as exc:
                    logger.debug("Regime inference error at bar %d: %s", t, exc)
                    nav_records.append(nav_rec)
                    continue

            # ── Strategy signal ───────────────────────────────────────────────
            # Pass OHLCV slices (not full history — strategies only need recent bars)
            lookback = 210
            current_bars = {
                sym: bars_by_sym[sym].iloc[max(0, t - lookback): t + 1]
                for sym in self.symbols
            }

            signals = orchestrator.generate_signals(
                self.symbols, current_bars, regime_state,
                engine.is_flickering(),
            )
            sig_by_sym   = {sig.symbol: sig for sig in signals}
            # Flat names a recent stop-out still keeps out (strategy.stops).
            blocked      = self._reentry_blocked(state, sig_by_sym, close_prices) if sim_stops else set()

            if sim_stops:
                self._ratchet_stops(state, sig_by_sym, close_prices)

            if self._sizing == "per_symbol":
                flicker = (engine.get_regime_flicker_rate()
                           if hasattr(engine, "get_regime_flicker_rate") else 0.0)
                self._plan_per_symbol(
                    state, signals, close_prices, bars_by_sym, ts,
                    breaker.level if sim_cb else CircuitBreakerLevel.NONE,
                    float(flicker or 0.0), blocked,
                )
                target_alloc = None
            else:
                target_alloc = self._risk_capped_allocation(signals) * reduce_mult

            # ── Rebalance check (10 % threshold) ─────────────────────────────
            if target_alloc is None:
                pass                                   # per_symbol: orders already queued
            elif abs(target_alloc - state.current_allocation) > self._bt_config.rebalance_threshold:
                state.pending_rebalance  = True
                state.pending_allocation = target_alloc
                state.current_allocation = target_alloc
                state.pending_stops = {
                    sym: sig.stop_loss for sym, sig in sig_by_sym.items()
                }
                state.pending_blocked = blocked
            elif sim_stops and state.stopped and target_alloc > 0:
                # A stopped name is flat while its signal still says LONG: the
                # live executor buys it back at the next open (no drift gate
                # applies to a position that no longer exists) — unless the
                # re-entry rules still hold it back.
                for sym in list(state.stopped):
                    sig = sig_by_sym.get(sym)
                    if (sig is not None and sig.direction == Direction.LONG
                            and state.positions[sym] <= 1e-9 and sym not in blocked):
                        state.reentry[sym] = sig.stop_loss
                state.reentry_alloc = target_alloc / len(self.symbols)

            nav_records.append(nav_rec)
            regime_records.append({
                "timestamp":  ts,
                "regime":     str(getattr(regime_state.label, "value",
                                         regime_state.label)),
                "probability": regime_state.probability,
                "confirmed":  regime_state.is_confirmed,
                "vol_tier":   str(getattr(regime_state.vol_regime, "value",
                                         regime_state.vol_regime)),
                # the tier the strategy trades (the one that sizes the book)
                "tier":       str((signals[0].metadata or {}).get("vol_tier", "")) if signals else "",
                "state_id":   getattr(regime_state, "state_id", None),
                "uncertain":  any((s.metadata or {}).get("uncertainty_mode", False) for s in signals),
            })

        self._halt_left = halt_left if sim_cb else 0

        # The next fold starts flat, from this fold's last NAV: whatever is
        # still held is let go at the last close, for nothing.  That has
        # always been so; it is now WRITTEN DOWN (kind "fold"), because
        # without it the fills log shows a position bought in one fold and
        # bought again in the next with no sale between.  It is not a trade:
        # no slippage, no fee, and the cost figures leave it out.
        if nav_records:
            for sym in self.symbols:
                qty = state.positions.get(sym, 0.0)
                if qty > 1e-9:
                    self._fills.append({
                        "timestamp": ts, "symbol": sym, "side": "sell", "qty": qty,
                        "price": close_prices[sym], "notional": qty * close_prices[sym],
                        "slippage": 0.0, "fee": 0.0, "kind": "fold", "opens": False,
                    })

        nav_series = pd.Series(
            [r["nav"] for r in nav_records],
            index=pd.DatetimeIndex([r["timestamp"] for r in nav_records]),
            name="nav",
        )
        # Read by _fold_result (the return value stays a 3-tuple for callers).
        self._oos_exposure = pd.Series(
            [r.get("exposure", np.nan) for r in nav_records], index=nav_series.index, name="exposure",
        )
        self._oos_detail = pd.DataFrame(
            [{k: r.get(k) for k in ("timestamp", "tier", "state_id", "probability", "uncertain")}
             for r in regime_records]
        ) if regime_records else None
        regime_series = pd.Series(
            [r["regime"] for r in regime_records],
            index=pd.DatetimeIndex([r["timestamp"] for r in regime_records]),
            name="regime",
        ) if regime_records else pd.Series(dtype=str)

        trade_df = pd.DataFrame(trade_records) if trade_records else pd.DataFrame(
            columns=["timestamp", "target_alloc", "n_symbols_traded",
                     "total_cost", "equity_before"]
        )

        return nav_series, regime_series, trade_df

    def _reentry_blocked(
        self,
        state:      SimulationState,
        sig_by_sym: dict,
        closes:     dict,
    ) -> set:
        """
        Flat names whose last stop-out still keeps them out, judged on this
        close by :meth:`StopPolicy.reentry_allowed` — the rule the live loop
        applies before buying a stopped name back.
        """
        policy = self._stop_policy
        if not policy.gates_reentry:
            return set()
        blocked = set()
        for sym, (bar, fill) in state.stop_outs.items():
            if state.positions.get(sym, 0.0) > 1e-9:
                continue
            sig   = sig_by_sym.get(sym)
            ema50 = float((sig.metadata or {}).get("ema50", float("nan"))) if sig else float("nan")
            if not policy.reentry_allowed(state.bar - bar, closes[sym], ema50, fill):
                blocked.add(sym)
        return blocked

    def _plan_per_symbol(
        self,
        state:       SimulationState,
        signals:     list,
        closes:      dict,
        bars_by_sym: dict,
        ts:          pd.Timestamp,
        cb_level:    CircuitBreakerLevel,
        flicker:     float,
        blocked:     set,
    ) -> None:
        """
        ``per_symbol`` sizing: queue tomorrow's orders the way the live loop
        would place them today.

        The session plan fixes the slots the heat cap divides its budget by
        (correlation-refused names left out, as ``LiveTrader._plan_session``
        does).  Each signal then goes through ``RiskManager.validate_signal``
        in symbol order against the simulated book, which is updated with
        every approval so the next symbol sees the exposure already taken —
        live's first-come order.  An approved target is queued only if it
        moves the position by the rebalance threshold (opening from flat
        always does), as ``OrderExecutor.execute_signal`` gates it.
        """
        rm      = self._live_risk
        rm._circuit_breaker.level = cb_level
        equity  = state.equity
        t       = state.bar
        hist    = {s: bars_by_sym[s]["close"].iloc[max(0, t - 80): t + 1] for s in self.symbols}
        book    = {
            s: Position(symbol=s, shares=q, entry_price=state.entry_prices.get(s, closes[s]),
                        stop_loss=state.stops.get(s, 0.0), current_price=closes[s],
                        entry_time=ts, sector=self._sectors.get(s))
            for s, q in state.positions.items() if q > 1e-9
        }
        if self._entry_filter is not None and self._sizing == "per_symbol":
            # Decided on this bar's close for the next session — what the
            # live planner asks at that session's first poll.
            self._filter_log.extend(self._entry_filter.annotate(signals, ts, held=list(book)))
        wanted  = [sg.symbol for sg in signals
                   if sg.direction == Direction.LONG and float(sg.position_size_pct or 0) > 0
                   and not (sg.symbol in blocked and sg.symbol not in book)
                   and not (entry_blocked(sg) and sg.symbol not in book)]
        planned, _ = plan_slots(wanted, list(book), hist, rm.correlation_reject)

        gross = sum(p.current_value for p in book.values())
        port  = PortfolioState(
            equity=equity, cash=state.cash,
            buying_power=max(0.0, self._bp_mult * equity - gross),
            positions=book, daily_pnl=0.0, weekly_pnl=0.0, peak_equity=state.peak_equity,
            daily_open_equity=equity, weekly_open_equity=equity, drawdown_from_peak=0.0,
            circuit_breaker_status=cb_level, flicker_rate=flicker, daily_trades_count=0,
            timestamp=ts, price_history=hist, planned_slots=len(planned),
        )
        thr = self._bt_config.rebalance_threshold
        rm_log = logging.getLogger("core.risk_manager")
        prev_level = rm_log.level
        rm_log.setLevel(logging.WARNING)        # one approval line per symbol per bar is noise here
        try:
            for sig in signals:
                sym  = sig.symbol
                held = state.positions.get(sym, 0.0)
                if sym in blocked and held <= 1e-9:
                    continue
                sig.metadata.setdefault("sector", self._sectors.get(sym))
                decision = rm.validate_signal(sig, port)
                if not decision.approved:
                    continue
                final = decision.modified_signal or sig
                frac  = (float(final.position_size_pct) * float(final.leverage)
                         if final.direction == Direction.LONG else 0.0)
                current = held * closes[sym]
                if current > self._min_order_usd and abs(frac * equity - current) / current < thr:
                    continue
                state.pending_orders[sym] = (frac, final.stop_loss)
                shares = frac * equity / closes[sym] if closes[sym] > 0 else 0.0
                if shares > 1e-9:
                    book[sym] = Position(symbol=sym, shares=shares,
                                         entry_price=state.entry_prices.get(sym, closes[sym]),
                                         stop_loss=final.stop_loss, current_price=closes[sym],
                                         entry_time=ts, sector=self._sectors.get(sym))
                else:
                    book.pop(sym, None)
                gross = sum(p.current_value for p in book.values())
                port.buying_power = max(0.0, self._bp_mult * equity - gross)
        finally:
            rm_log.setLevel(prev_level)

    def _execute_orders(
        self,
        state:       SimulationState,
        open_prices: dict,
        ts:          pd.Timestamp,
    ) -> Optional[dict]:
        """
        ``per_symbol`` sizing: fill the queued per-symbol targets at the open.
        A buy whose stop the open already sits at or below is skipped — live
        drops a signal whose stop the market has gapped through.
        """
        slip   = self._bt_config.slippage_pct
        equity = state.cash + sum(state.positions[s] * open_prices[s] for s in self.symbols)
        total, n, alloc = 0.0, 0, 0.0
        for sym, (frac, stop) in state.pending_orders.items():
            price = open_prices.get(sym, 0.0)
            if price <= 0:
                continue
            held   = state.positions[sym]
            target = self._shares_for(equity * frac, price)
            delta  = target - (held if self._fractional else int(held))
            if delta > 0 and stop is not None and price <= stop:
                continue
            if abs(delta) < 1e-9:
                continue
            fill = price * (1.0 + slip) if delta > 0 else price * (1.0 - slip)
            state.cash -= delta * fill
            state.positions[sym] = target
            state.cash -= self._fill(ts, sym, delta, price, fill, "order", held)
            total += abs(delta * fill)
            alloc += frac
            n     += 1
            if self._bt_config.simulate_stops:
                self._track_entry(state, sym, held, target, fill, stop)
        state.pending_orders.clear()
        if n == 0:
            return None
        return {"timestamp": ts, "target_alloc": alloc, "n_symbols_traded": n,
                "total_cost": total, "equity_before": equity}

    def _execute_reentries(
        self,
        state:       SimulationState,
        open_prices: dict,
        ts:          pd.Timestamp,
    ) -> Optional[dict]:
        """Buy back the names a stop took out, each to its slice of the current target."""
        slip, total_cost, n = self._bt_config.slippage_pct, 0.0, 0
        equity = state.cash + sum(state.positions[s] * open_prices[s] for s in self.symbols)
        for sym, stop in list(state.reentry.items()):
            price = open_prices.get(sym, 0.0)
            shares = self._shares_for(equity * state.reentry_alloc, price)
            if price <= 0 or shares <= 1e-9:
                continue
            fill = price * (1.0 + slip)
            state.cash -= shares * fill
            old = state.positions[sym]
            state.positions[sym] = old + shares
            self._fill(ts, sym, shares, price, fill, "reentry", old)
            total_cost += shares * fill
            n += 1
            self._track_entry(state, sym, old, old + shares, fill, stop)
        state.reentry.clear()
        if n == 0:
            return None
        return {
            "timestamp": ts, "target_alloc": state.reentry_alloc * len(self.symbols),
            "n_symbols_traded": n, "total_cost": total_cost, "equity_before": equity,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Live-equivalent risk capping
    # ─────────────────────────────────────────────────────────────────────────

    def _risk_capped_allocation(self, signals: list) -> float:
        """
        Total portfolio allocation after applying the LIVE RiskManager rules.

        Per signal (identical to validate_signal steps 5-6, via
        RiskManager.compute_risk_capped_size):
          size_i = min(1%·entry/|entry−stop|, regime max, 15% single-position,
                       gap-risk cap)
        Notional per symbol = size_i × leverage_i.

        Then the gross-exposure limit is applied the same way live does:
        gross exposure is measured on NOTIONALS (size × leverage, i.e. the
        market value the positions actually carry) and scaled down
        proportionally when it exceeds ``risk.max_exposure`` scaled by the
        regime's ``risk.regime_exposure_mult`` (RiskManager.exposure_cap).

        NOT simulated (as live checks that depend on runtime state):
        max_concurrent, correlation, sector, buying power, spread, dedup.

        Returns
        -------
        float   Total target allocation as a fraction of NAV, ≤ max_exposure.
        """
        if not signals:
            return 0.0

        total_notional = 0.0
        cap            = self._max_exposure
        for sig in signals:
            if sig.direction != Direction.LONG:
                continue
            size = self._risk_manager.compute_risk_capped_size(sig)
            # Live clamps requested leverage to the configured ceiling
            # (RiskManager._compute_allowed_leverage); do the same here.
            leverage = sig.leverage
            if leverage > 1.0:
                leverage = min(leverage, self._risk_manager.leverage_ceiling)
            total_notional += size * leverage
            # All signals of a bar share one regime, hence one vol tier.
            cap = min(cap, self._risk_manager.exposure_cap(sig))

        if total_notional <= 0:
            return 0.0
        if total_notional > cap > 0:
            total_notional = cap
        return float(total_notional)

    # ─────────────────────────────────────────────────────────────────────────
    # Rebalance execution
    # ─────────────────────────────────────────────────────────────────────────

    # ─────────────────────────────────────────────────────────────────────────
    # Protective stops (simulate_stops)
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _track_entry(
        state:      SimulationState,
        sym:        str,
        old_shares: float,
        new_shares: float,
        fill:       float,
        stop:       Optional[float],
    ) -> None:
        """Keep entry price and stop in step with a position change."""
        if new_shares <= 1e-9:
            for book in (state.entry_prices, state.stops, state.entry_bars):
                book.pop(sym, None)
            return
        if new_shares > old_shares:
            prev = state.entry_prices.get(sym)
            if prev is None or old_shares <= 1e-9:
                state.entry_prices[sym] = fill
                state.entry_bars[sym]   = state.bar
            else:   # add-on: volume-weighted average entry
                state.entry_prices[sym] = (
                    prev * old_shares + fill * (new_shares - old_shares)
                ) / new_shares
            if stop is not None:
                state.stops[sym] = max(state.stops.get(sym, 0.0), stop)
            state.stop_outs.pop(sym, None)
        state.stopped.discard(sym)

    def _profit_trail(
        self,
        entry:         float,
        price:         float,
        atr:           float,
        tier:          str,
        strategy_stop: float,
    ) -> float:
        """The profit trail the live ratchet applies (price-anchored, tighter stop wins)."""
        return profit_trail_stop(entry, price, atr, tier, strategy_stop, self._trailing_cfg)

    def _ratchet_stops(
        self,
        state:       SimulationState,
        sig_by_sym:  dict,
        closes:      dict,
    ) -> None:
        """
        At the bar close, tighten each held position's stop to the active
        strategy's stop (plus profit trail) through the same
        :func:`ratchet_stop` the live loop calls.  The signal was generated
        on this close, so ``sig.stop_loss`` is the strategy's ``stop_from``
        at this price.  A stop only ever moves up; it applies from the next bar.
        """
        for sym, qty in state.positions.items():
            if qty <= 1e-9:
                continue
            sig = sig_by_sym.get(sym)
            if sig is None:
                continue
            current  = state.stops.get(sym, 0.0)
            proposed = ratchet_stop(
                current, sig.stop_loss,
                entry        = state.entry_prices.get(sym, 0.0),
                price        = closes[sym],
                atr          = float((sig.metadata or {}).get("atr", 0.0) or 0.0),
                tier         = str((sig.metadata or {}).get("vol_tier", "")),
                trailing_cfg = self._trailing_cfg,
                policy       = self._stop_policy,
                bars_held    = state.bar - state.entry_bars.get(sym, state.bar),
            )
            if proposed > current:
                state.stops[sym] = proposed

    def _check_stops(
        self,
        state:       SimulationState,
        ts:          pd.Timestamp,
        open_prices: dict,
        low_prices:  dict,
        fold_id:     int,
    ) -> int:
        """
        Fill any stop the bar's low touched.  A gap through the stop fills at
        the open, otherwise at the stop price; selling pays the usual slippage.
        Returns the number of stop-outs.
        """
        slip = self._bt_config.slippage_pct
        hit  = 0
        for sym in self.symbols:
            qty, stop = state.positions[sym], state.stops.get(sym)
            if qty <= 1e-9 or stop is None or low_prices[sym] > stop:
                continue
            fill  = min(open_prices[sym], stop)
            px    = fill * (1.0 - slip)
            entry = state.entry_prices.get(sym, float("nan"))
            state.cash += qty * px
            state.cash -= self._fill(ts, sym, -qty, fill, px, "stop", qty)
            state.positions[sym] = 0.0
            state.entry_prices.pop(sym, None)
            state.stops.pop(sym, None)
            state.entry_bars.pop(sym, None)
            state.stopped.add(sym)
            state.stop_outs[sym] = (state.bar, fill)
            self._events.append({
                "timestamp": ts, "fold": fold_id, "type": "stop", "symbol": sym,
                "level": "", "price": px, "entry": entry,
                "pnl_pct": (px / entry - 1.0) if entry == entry and entry > 0 else float("nan"),
                "gap": open_prices[sym] < stop,
            })
            hit += 1
        return hit

    def _liquidate(
        self,
        state:       SimulationState,
        closes:      dict,
        exit_equity: float,
        ts:          pd.Timestamp,
        level:       str,
        fold_id:     int,
    ) -> float:
        """Close every position at ``exit_equity`` (slippage on the shares sold). Returns the new equity."""
        slip   = self._bt_config.slippage_pct
        market = sum(state.positions[s] * closes[s] for s in self.symbols)
        # Each name leaves at its share of what the book fetches at the exit.
        scale  = (exit_equity - state.cash) / market if market > 0 else 1.0
        fees   = 0.0
        for s in self.symbols:
            qty = state.positions[s]
            if qty > 1e-9:
                ref   = closes[s] * scale
                fees += self._fill(ts, s, -qty, ref, ref - closes[s] * slip, "breaker", qty)
        state.cash = exit_equity - market * slip - fees
        for s in self.symbols:
            state.positions[s] = 0.0
        for book in (state.entry_prices, state.stops, state.pending_stops, state.reentry,
                     state.entry_bars):
            book.clear()
        state.stopped.clear()
        state.pending_orders.clear()
        state.pending_rebalance  = False
        state.current_allocation = 0.0
        self._events.append({
            "timestamp": ts, "fold": fold_id, "type": "breaker", "symbol": "ALL",
            "level": level, "price": float("nan"), "entry": float("nan"),
            "pnl_pct": float("nan"), "gap": False,
        })
        return state.cash

    def _fill(
        self,
        ts:    pd.Timestamp,
        sym:   str,
        delta: float,
        ref:   float,
        price: float,
        kind:  str,
        held:  float,
    ) -> float:
        """
        Log one simulated fill and return the fee it costs (the caller takes
        it out of the cash).

        ``delta`` is the signed share change (a buy is positive), ``ref`` the
        price before slippage and ``price`` the one paid or received, ``held``
        the shares before the fill.  The fee is ``backtest.sell_fee_usd`` on a
        sell, nothing on a buy.
        """
        fee = self._bt_config.sell_fee_usd if delta < 0 else 0.0
        self._fills.append({
            "timestamp": ts, "symbol": sym, "side": "buy" if delta > 0 else "sell",
            "qty": abs(delta), "price": price, "notional": abs(delta) * price,
            "slippage": abs(delta) * abs(price - ref), "fee": fee, "kind": kind,
            "opens": bool(delta > 0 and held <= 1e-9),
        })
        return fee

    def _shares_for(self, value: float, price: float) -> float:
        """Shares that ``value`` buys at ``price``: 3 dp when fractional, else truncated."""
        if price <= 0:
            return 0.0
        raw = value / price
        return round(raw, 3) if self._fractional else float(int(raw))

    def _execute_rebalance(
        self,
        state:            SimulationState,
        open_prices:      dict[str, float],
        target_allocation: float,
        timestamp:        pd.Timestamp,
        stops:            Optional[dict] = None,
        skip:             Optional[set]  = None,
    ) -> Optional[dict]:
        """
        Execute a portfolio rebalance at ``open_prices``.

        Allocation arithmetic (from spec)::

            equity          = cash + shares × current_price
            target_shares   = int(equity × per_sym_alloc / price)
            delta           = target_shares − current_shares
            cash           -= delta × fill_price    (slippage applied)
            shares          = target_shares

        Leverage > 1.0 makes cash negative (margin).

        Parameters
        ----------
        state            : SimulationState   Modified in place.
        open_prices      : dict[str, float]
        target_allocation: float   Total portfolio allocation (e.g., 1.1875).
        timestamp        : pd.Timestamp

        Returns
        -------
        dict | None   Trade record; None if no shares changed.
        """
        n_syms       = len(self.symbols)
        per_sym_alloc = target_allocation / n_syms if n_syms > 0 else 0.0

        equity_snapshot = state.cash + sum(
            state.positions[sym] * open_prices[sym] for sym in self.symbols
        )

        total_cost = 0.0
        n_traded   = 0

        for sym in self.symbols:
            price = open_prices.get(sym, 1.0)
            if price <= 0:
                continue
            if skip and sym in skip and state.positions[sym] <= 1e-9:
                continue                     # still held back after its stop-out

            target_value  = equity_snapshot * per_sym_alloc
            target_shares = self._shares_for(target_value, price)
            delta_shares  = target_shares - (
                state.positions[sym] if self._fractional else int(state.positions[sym])
            )

            if abs(delta_shares) < 1e-9:
                continue

            # Slippage: buyer pays more, seller receives less
            slip = self._bt_config.slippage_pct
            fill_price = price * (1.0 + slip) if delta_shares > 0 else price * (1.0 - slip)

            cost = delta_shares * fill_price
            state.cash           -= cost
            old_shares            = state.positions[sym]
            state.positions[sym]  = target_shares
            state.cash           -= self._fill(timestamp, sym, delta_shares, price, fill_price,
                                               "rebalance", old_shares)
            total_cost           += abs(cost)
            n_traded             += 1
            if self._bt_config.simulate_stops:
                self._track_entry(state, sym, old_shares, target_shares, fill_price,
                                  (stops or {}).get(sym))

        if n_traded == 0:
            return None

        return {
            "timestamp":       timestamp,
            "target_alloc":    target_allocation,
            "n_symbols_traded": n_traded,
            "total_cost":      total_cost,
            "equity_before":   equity_snapshot,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Fold construction
    # ─────────────────────────────────────────────────────────────────────────

    def _build_folds(
        self, bars_by_sym: dict[str, pd.DataFrame]
    ) -> list[FoldIndices]:
        """
        Generate non-overlapping walk-forward folds.

        For each fold the test window immediately follows the train window
        with no gap or overlap.

        Parameters
        ----------
        bars_by_sym : dict[str, pd.DataFrame]

        Returns
        -------
        list[FoldIndices]
        """
        primary_bars = bars_by_sym[self.symbols[0]]
        n = len(primary_bars)

        train_w = self._bt_config.train_window
        test_w  = self._bt_config.test_window
        step    = self._bt_config.step_size

        folds: list[FoldIndices] = []
        # Leave room for indicator warm-up before the first training window,
        # but never so much that the data no longer fits a single fold.
        start = min(self._bt_config.feature_warmup, max(0, n - train_w - test_w))
        fold_id = 0

        while start + train_w + test_w <= n:
            train_end = start + train_w
            test_end  = min(start + train_w + test_w, n)

            folds.append(FoldIndices(
                fold_id     = fold_id,
                train_start = start,
                train_end   = train_end,
                test_start  = train_end,
                test_end    = test_end,
            ))
            start   += step
            fold_id += 1

        return folds

    # ─────────────────────────────────────────────────────────────────────────
    # NAV stitching
    # ─────────────────────────────────────────────────────────────────────────

    def _stitch_nav_series(self, folds: list[FoldResult]) -> pd.Series:
        """
        Concatenate fold NAV series into a continuous equity curve.

        Each fold's NAV is already scaled from the previous fold's ending
        NAV (start_nav is passed in), so simple concatenation suffices.

        Parameters
        ----------
        folds : list[FoldResult]

        Returns
        -------
        pd.Series   Continuous OOS equity curve indexed by timestamp.
        """
        parts = [f.nav_series for f in folds if not f.nav_series.empty]
        if not parts:
            return pd.Series(
                [self._bt_config.initial_capital],
                index=pd.DatetimeIndex([pd.Timestamp.now()]),
                name="nav",
            )
        return pd.concat(parts).sort_index()

    # ─────────────────────────────────────────────────────────────────────────
    # Benchmark runner
    # ─────────────────────────────────────────────────────────────────────────

    def _run_benchmarks(
        self,
        bars_by_sym: dict[str, pd.DataFrame],
        strategy_nav: pd.Series,
    ) -> dict:
        """
        Compute buy-and-hold, SMA-200, and random benchmarks.

        Parameters
        ----------
        bars_by_sym  : dict
        strategy_nav : pd.Series   Strategy equity curve for date alignment.

        Returns
        -------
        dict   Keys: "buy_and_hold", "sma200", "random_mean", "random_std".
        """
        from backtest.performance import PerformanceAnalyzer
        perf = PerformanceAnalyzer(self.config)

        primary_bars = bars_by_sym[self.symbols[0]]
        # Align to strategy NAV dates
        aligned_bars = primary_bars.reindex(strategy_nav.index, method="ffill").dropna()

        bh   = self._buy_and_hold_nav(aligned_bars)
        sma  = self._sma200_nav(aligned_bars)
        rnd  = self._random_nav_montecarlo(aligned_bars, n_sims=100, strategy_nav=strategy_nav)

        return {
            "buy_and_hold": perf.analyze(bh),
            "sma200":       perf.analyze(sma),
            "random_mean":  rnd["mean_nav"],
            "random_sharpe_mean": rnd["mean_sharpe"],
            "random_sharpe_std":  rnd["std_sharpe"],
        }

    def _buy_and_hold_nav(self, bars: pd.DataFrame) -> pd.Series:
        """100 % long from first bar; no rebalancing."""
        close  = bars["close"]
        shares = self._bt_config.initial_capital / float(close.iloc[0])
        return (close * shares).rename("nav")

    def _sma200_nav(self, bars: pd.DataFrame) -> pd.Series:
        """
        Long when close > 200-bar SMA, cash otherwise.
        Fill delay: signal at t → execute at t+1.
        """
        close  = bars["close"]
        sma200 = close.rolling(200, min_periods=200).mean()

        cash   = self._bt_config.initial_capital
        shares = 0.0
        nav    = []

        for t in range(len(close)):
            c = float(close.iloc[t])

            # Execute pending trade at open ≈ close[t-1] (simplified)
            if t >= 200:
                prev_above = float(close.iloc[t - 1]) > float(sma200.iloc[t - 1])
                if prev_above and shares == 0:
                    shares = cash / c
                    cash   = 0.0
                elif not prev_above and shares > 0:
                    cash   = shares * c
                    shares = 0.0

            nav.append(cash + shares * c)

        return pd.Series(nav, index=bars.index, name="nav")

    def _random_nav_montecarlo(
        self,
        bars:         pd.DataFrame,
        n_sims:       int,
        strategy_nav: pd.Series,
    ) -> dict:
        """
        100 × random-allocation Monte Carlo.

        Each simulation allocates randomly (0.6–1.25) at the same
        rebalance FREQUENCY as the strategy, with the same slippage.
        """
        from backtest.performance import PerformanceAnalyzer
        perf   = PerformanceAnalyzer(self.config)
        close  = bars["close"]
        n_bars = len(close)

        # Estimate strategy rebalance frequency
        ret = strategy_nav.pct_change().dropna()
        n_rebalances = max(1, int(n_bars / 10))   # fallback: ~10 bars between rebal

        sharpes: list[float] = []
        all_navs: list[pd.Series] = []
        rng = np.random.default_rng(seed=0)

        for sim in range(n_sims):
            cash   = self._bt_config.initial_capital
            shares = 0.0
            nav    = []
            alloc  = 1.0

            # Random rebalance bars
            rebal_bars = sorted(rng.choice(n_bars, size=n_rebalances, replace=False))
            rebal_set  = set(rebal_bars)

            for t in range(n_bars):
                c = float(close.iloc[t])
                if t in rebal_set:
                    alloc   = float(rng.uniform(0.6, 1.25))
                    equity  = cash + shares * c
                    fill    = c * (1 + self._bt_config.slippage_pct)
                    target  = self._shares_for(equity * alloc, fill)
                    delta   = target - (shares if self._fractional else int(shares))
                    cash   -= delta * fill
                    shares  = target

                nav.append(cash + shares * c)

            nav_series = pd.Series(nav, index=bars.index, name=f"sim_{sim}")
            all_navs.append(nav_series)
            sharpes.append(perf.sharpe(
                nav_series.pct_change().dropna(),
                self._bt_config.risk_free_rate,
            ))

        stacked = pd.concat(all_navs, axis=1)
        return {
            "mean_nav":    stacked.mean(axis=1),
            "mean_sharpe": float(np.mean(sharpes)),
            "std_sharpe":  float(np.std(sharpes)),
            "all_sharpes": sharpes,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _normalize_bars(
        self, bars: pd.DataFrame
    ) -> dict[str, pd.DataFrame]:
        """
        Convert any bar format to ``{symbol: single-sym DataFrame}``.

        Handles:
        * Multi-index ``(symbol, timestamp)`` DataFrame.
        * Single-index timestamp DataFrame → assumes ``symbols[0]``.

        Parameters
        ----------
        bars : pd.DataFrame

        Returns
        -------
        dict[str, pd.DataFrame]
        """
        if isinstance(bars.index, pd.MultiIndex):
            result = {}
            for sym in self.symbols:
                try:
                    sym_bars = bars.xs(sym, level="symbol").sort_index()
                    result[sym] = sym_bars
                except KeyError:
                    logger.warning("Symbol %s not found in multi-index bars.", sym)
            return result
        else:
            # Single-symbol: apply to first symbol, replicate for others
            return {sym: bars.sort_index() for sym in self.symbols}

    def _validate_bars(self, bars_by_sym: dict[str, pd.DataFrame]) -> None:
        """Raise ValueError if bars are insufficient."""
        min_required = self._bt_config.train_window + self._bt_config.test_window
        for sym, df in bars_by_sym.items():
            if len(df) < min_required:
                raise ValueError(
                    f"Symbol {sym}: need ≥ {min_required} bars; got {len(df)}."
                )

    def _empty_fold_result(
        self,
        fold_id:      int,
        fi:           FoldIndices,
        primary_bars: pd.DataFrame,
        start_nav:    Optional[float] = None,
    ) -> FoldResult:
        """
        Return an empty (flat-NAV) fold result on HMM training failure.

        The flat NAV continues from ``start_nav`` — the previous fold's
        ending equity — so a failed fold doesn't teleport the equity curve
        back to initial_capital and corrupt Sharpe / drawdown stats.
        """
        start_ts = primary_bars.index[fi.train_start]
        end_ts   = primary_bars.index[min(fi.test_end - 1, len(primary_bars) - 1)]
        cap      = start_nav if start_nav is not None else self._bt_config.initial_capital
        nav      = pd.Series(
            [cap] * (fi.test_end - fi.test_start),
            index=primary_bars.index[fi.test_start: fi.test_end],
            name="nav",
        )
        return FoldResult(
            fold_id=fold_id, train_start=start_ts, train_end=start_ts,
            test_start=primary_bars.index[fi.test_start],
            test_end=end_ts,
            nav_series=nav,
            regime_series=pd.Series(dtype=str),
            trade_log=pd.DataFrame(),
            n_states_selected=0, bic=np.inf,
        )

    def _concat_trade_logs(self, folds: list[FoldResult]) -> pd.DataFrame:
        logs = [f.trade_log for f in folds if not f.trade_log.empty]
        return pd.concat(logs, ignore_index=True) if logs else pd.DataFrame()

    def _concat_regime_history(self, folds: list[FoldResult]) -> pd.DataFrame:
        parts = []
        for f in folds:
            if not f.regime_series.empty:
                df = f.regime_series.reset_index()
                df.columns = ["timestamp", "regime"]
                parts.append(df)
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    # ─────────────────────────────────────────────────────────────────────────
    # Public helpers for testing
    # ─────────────────────────────────────────────────────────────────────────

    def _apply_slippage(self, price: float, side: str) -> float:
        """Apply slippage to a fill price."""
        slip = self._bt_config.slippage_pct
        return price * (1.0 + slip) if side == "buy" else price * (1.0 - slip)
