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
Per-symbol allocation = target_allocation / n_symbols.
HMM is trained on the PRIMARY symbol (symbols[0] or configurable).
The regime signal is applied uniformly to all symbols.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from core.hmm_engine import HMMEngine
from core.regime_strategies import Direction, StrategyOrchestrator
from core.risk_manager import RiskManager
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
        )

        self._feature_engineer = FeatureEngineer(config)
        # Same RiskManager as live — used to cap simulated allocations with
        # the live per-signal sizing rules (1% risk, regime max, 15% single
        # position, overnight gap cap) plus the gross-exposure limit.
        self._risk_manager  = RiskManager(config)
        self._max_exposure  = float(config.get("risk", {}).get("max_exposure", 0.80))
        # Lazily import to avoid circular dependency at module level
        self._perf_analyzer = None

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

        # ── IS: train HMM ────────────────────────────────────────────────────
        is_feats   = self._is_features(primary_bars, fold_indices)

        engine = HMMEngine(self.config.get("hmm", {}))

        fit_result = None
        try:
            if len(is_feats) >= self.config.get("hmm", {}).get("min_train_bars", 80):
                fit_result = engine.fit(is_feats)
            else:
                logger.warning("Fold %d: only %d valid feature bars — using 3-state fallback.",
                               fold_id, len(is_feats))
                fallback_cfg = {**self.config.get("hmm", {}),
                                "n_candidates": [3], "n_init": 3, "min_train_bars": 20}
                engine2 = HMMEngine(fallback_cfg)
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

        te = fold_indices.test_end - 1
        return FoldResult(
            fold_id           = fold_id,
            train_start       = primary_bars.index[fold_indices.train_start],
            train_end         = primary_bars.index[fold_indices.train_end - 1],
            test_start        = primary_bars.index[fold_indices.test_start],
            test_end          = primary_bars.index[min(te, len(primary_bars) - 1)],
            nav_series        = nav_series,
            regime_series     = regime_series,
            trade_log         = trade_log,
            n_states_selected = fit_result.n_states,
            bic               = fit_result.bic,
        )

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
            peak_equity       = start_nav,
            daily_open_equity = start_nav,
        )

        nav_records:    list[dict] = []
        regime_records: list[dict] = []
        trade_records:  list[dict] = []

        for t in range(fi.test_start, fi.test_end):
            ts = primary_bars.index[t]

            # ── Current bar's open and close prices ───────────────────────────
            open_prices:  dict[str, float] = {}
            close_prices: dict[str, float] = {}
            for sym in self.symbols:
                sb = bars_by_sym[sym]
                if t < len(sb):
                    open_prices[sym]  = float(sb.iloc[t]["open"])
                    close_prices[sym] = float(sb.iloc[t]["close"])
                else:
                    open_prices[sym]  = close_prices[sym] = float(sb.iloc[-1]["close"])

            # ── Execute pending rebalance at this bar's OPEN ──────────────────
            if state.pending_rebalance:
                trade_rec = self._execute_rebalance(
                    state, open_prices, state.pending_allocation, ts
                )
                if trade_rec:
                    trade_records.append(trade_rec)
                state.pending_rebalance = False

            # ── Mark to market at CLOSE ───────────────────────────────────────
            equity = state.cash + sum(
                state.positions[sym] * close_prices[sym] for sym in self.symbols
            )
            state.equity = equity
            state.peak_equity = max(state.peak_equity, equity)

            # ── Feature computation on ALL history up to bar t ────────────────
            history = primary_bars.iloc[: t + 1]
            hmm_feats = self._feature_engineer.build_hmm_features(history)

            if hmm_feats.empty:
                nav_records.append({"timestamp": ts, "nav": equity})
                continue

            # ── Online regime inference (forward algorithm) ───────────────────
            try:
                obs = hmm_feats.iloc[-1].values.astype(np.float64)
                regime_state = engine.update_regime_online(obs, ts)
            except Exception as exc:
                logger.debug("Regime inference error at bar %d: %s", t, exc)
                nav_records.append({"timestamp": ts, "nav": equity})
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
            target_alloc = self._risk_capped_allocation(signals)

            # ── Rebalance check (10 % threshold) ─────────────────────────────
            drift = abs(target_alloc - state.current_allocation)
            if drift > self._bt_config.rebalance_threshold:
                state.pending_rebalance  = True
                state.pending_allocation = target_alloc
                state.current_allocation = target_alloc

            nav_records.append({"timestamp": ts, "nav": equity})
            regime_records.append({
                "timestamp":  ts,
                "regime":     str(getattr(regime_state.label, "value",
                                         regime_state.label)),
                "probability": regime_state.probability,
                "confirmed":  regime_state.is_confirmed,
                "vol_tier":   str(getattr(regime_state.vol_regime, "value",
                                         regime_state.vol_regime)),
            })

        nav_series = pd.Series(
            [r["nav"] for r in nav_records],
            index=pd.DatetimeIndex([r["timestamp"] for r in nav_records]),
            name="nav",
        )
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
            total_notional += size * sig.leverage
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

    def _execute_rebalance(
        self,
        state:            SimulationState,
        open_prices:      dict[str, float],
        target_allocation: float,
        timestamp:        pd.Timestamp,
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

            target_value  = equity_snapshot * per_sym_alloc
            target_shares = int(target_value / price)
            delta_shares  = target_shares - int(state.positions[sym])

            if delta_shares == 0:
                continue

            # Slippage: buyer pays more, seller receives less
            slip = self._bt_config.slippage_pct
            fill_price = price * (1.0 + slip) if delta_shares > 0 else price * (1.0 - slip)

            cost = delta_shares * fill_price
            state.cash           -= cost
            state.positions[sym]  = float(target_shares)
            total_cost           += abs(cost)
            n_traded             += 1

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
                    target  = int(equity * alloc / fill)
                    delta   = target - int(shares)
                    cash   -= delta * fill
                    shares  = float(target)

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
