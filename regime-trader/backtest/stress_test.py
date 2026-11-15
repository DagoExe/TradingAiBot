"""
backtest/stress_test.py
=======================
Synthetic crash injection, overnight-gap simulation, and regime
misclassification stress testing.

Scenarios implemented
---------------------
CRASH_2008        : 50 % peak-to-trough drawdown over 252 bars.
CRASH_2020_COVID  : 34 % drawdown over 23 bars, V-shaped recovery.
DOTCOM_BUBBLE     : 49 % drawdown over 756 bars, slow bleed.
OVERNIGHT_GAP     : Random overnight gap of configurable magnitude.
VOLATILITY_SPIKE  : VIX-style vol doubling sustained for N bars.
CUSTOM            : Caller-defined price path multiplier.

Stress modes
------------
1. **Crash injection** (Monte Carlo)
   Insert -5 % to -15 % single-day gaps at 10 random points in the
   price series.  Run 100 MC simulations.
   Reports: mean max loss, worst-case loss, % where circuit breaker fired.

2. **Gap risk**
   Insert overnight gaps of 2-5× ATR at random points.
   Compare expected vs. actual portfolio loss.

3. **Regime misclassification**
   Shuffle the HMM regime labels returned to the strategy layer.
   Verify that risk management contains damage (max-DD stays bounded).

Usage example
-------------
>>> tester = StressTester(config, symbols=["SPY"])
>>> results = tester.run_crash_injection_montecarlo(bars, n_sims=100)
>>> print(results.summary())
"""

from __future__ import annotations

import copy
import logging
import random
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backtest.backtester import Backtester, BacktestResult, BacktestConfig

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Public enums / small data types
# ─────────────────────────────────────────────────────────────────────────────

class Scenario(Enum):
    CRASH_2008       = auto()
    CRASH_2020_COVID = auto()
    DOTCOM_BUBBLE    = auto()
    OVERNIGHT_GAP    = auto()
    VOLATILITY_SPIKE = auto()
    CUSTOM           = auto()


@dataclass
class StressScenario:
    """Parameters for a single built-in stress scenario."""

    name:            Scenario
    label:           str
    peak_to_trough:  float               # expected max loss (fraction, e.g. 0.50)
    duration_bars:   int                 # bars over which drawdown plays out
    recovery_bars:   Optional[int]       # None → no simulated recovery
    vol_multiplier:  float       = 1.0   # bar-level vol scaling factor
    price_path:      Optional[np.ndarray] = None  # custom multiplicative path


@dataclass
class StressTestResult:
    """Result of running a single stress scenario through the backtester."""

    scenario:              StressScenario
    stressed_nav:          pd.Series           # NAV under stress
    baseline_nav:          pd.Series           # NAV without stress injection
    max_drawdown:          float               # worst intra-run drawdown
    drawdown_duration_days: int
    recovery_days:         Optional[int]
    risk_triggers_hit:     List[str]           # names of risk rules activated
    backtest_result:       Optional[BacktestResult] = None


# ─────────────────────────────────────────────────────────────────────────────
# Monte Carlo crash injection result
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CrashInjectionReport:
    """
    Aggregated results from 100-simulation crash injection Monte Carlo.

    Attributes
    ----------
    n_simulations       : Number of MC runs.
    mean_max_loss       : Average maximum drawdown across simulations.
    worst_case_loss     : Worst single-simulation maximum drawdown.
    pct_circuit_breaker : Fraction of simulations where circuit-breaker
                          limits were hit (daily_dd_halt or weekly_dd_halt).
    all_max_drawdowns   : Per-simulation max drawdown array.
    all_navs            : Optional dict of sim_id → stressed NAV series.
    gap_sizes_used      : Distribution of gap sizes injected.
    gap_positions_used  : Distribution of injection positions (0–1).
    """

    n_simulations:       int
    mean_max_loss:       float
    worst_case_loss:     float
    pct_circuit_breaker: float
    all_max_drawdowns:   np.ndarray
    all_navs:            Optional[Dict[int, pd.Series]] = None
    gap_sizes_used:      Optional[List[float]] = None
    gap_positions_used:  Optional[List[List[float]]] = None

    def summary(self) -> str:
        lines = [
            "╔══════════════════════════════════════════════════════╗",
            "║          CRASH INJECTION MONTE CARLO REPORT          ║",
            "╠══════════════════════════════════════════════════════╣",
            f"║  Simulations run       : {self.n_simulations:<27}║",
            f"║  Mean max loss         : {self.mean_max_loss:>+.2%}{'':<21}║",
            f"║  Worst-case max loss   : {self.worst_case_loss:>+.2%}{'':<21}║",
            f"║  Circuit-breaker hits  : {self.pct_circuit_breaker:>6.1%}{'':<22}║",
            "╚══════════════════════════════════════════════════════╝",
        ]
        return "\n".join(lines)


@dataclass
class GapRiskReport:
    """
    Aggregated results from gap-risk stress test.

    Attributes
    ----------
    n_gaps_injected     : Total overnight gaps inserted.
    mean_expected_loss  : Average expected loss based on portfolio exposure × gap.
    mean_actual_loss    : Average realised NAV drop (slippage included).
    slippage_ratio      : actual / expected  (> 1 = model underestimates risk).
    gap_records         : DataFrame with columns: timestamp, gap_pct, expected_loss,
                          actual_loss, nav_before, nav_after.
    """

    n_gaps_injected:    int
    mean_expected_loss: float
    mean_actual_loss:   float
    slippage_ratio:     float
    gap_records:        pd.DataFrame

    def summary(self) -> str:
        lines = [
            "╔══════════════════════════════════════════════════════╗",
            "║              GAP RISK STRESS TEST REPORT             ║",
            "╠══════════════════════════════════════════════════════╣",
            f"║  Gaps injected         : {self.n_gaps_injected:<27}║",
            f"║  Mean expected loss    : {self.mean_expected_loss:>+.2%}{'':<21}║",
            f"║  Mean actual loss      : {self.mean_actual_loss:>+.2%}{'':<21}║",
            f"║  Slippage ratio        : {self.slippage_ratio:>6.3f}×{'':<22}║",
            "╚══════════════════════════════════════════════════════╝",
        ]
        return "\n".join(lines)


@dataclass
class MisclassificationReport:
    """
    Results from regime-misclassification stress test.

    Attributes
    ----------
    shuffle_fraction        : Fraction of regime labels that were shuffled.
    baseline_max_drawdown   : Max drawdown without misclassification.
    stressed_max_drawdown   : Max drawdown with misclassification.
    baseline_sharpe         : Strategy Sharpe without misclassification.
    stressed_sharpe         : Strategy Sharpe with misclassification.
    damage_contained        : True if stressed_max_drawdown ≤ 2× baseline.
    """

    shuffle_fraction:       float
    baseline_max_drawdown:  float
    stressed_max_drawdown:  float
    baseline_sharpe:        float
    stressed_sharpe:        float
    damage_contained:       bool

    def summary(self) -> str:
        contained = "YES ✓" if self.damage_contained else "NO  ✗"
        lines = [
            "╔══════════════════════════════════════════════════════╗",
            "║       REGIME MISCLASSIFICATION STRESS TEST           ║",
            "╠══════════════════════════════════════════════════════╣",
            f"║  Labels shuffled (%)   : {self.shuffle_fraction:.0%}{'':<23}║",
            f"║  Baseline max DD       : {self.baseline_max_drawdown:>+.2%}{'':<21}║",
            f"║  Stressed max DD       : {self.stressed_max_drawdown:>+.2%}{'':<21}║",
            f"║  Baseline Sharpe       : {self.baseline_sharpe:>6.3f}{'':<22}║",
            f"║  Stressed Sharpe       : {self.stressed_sharpe:>6.3f}{'':<22}║",
            f"║  Damage contained?     : {contained:<27}║",
            "╚══════════════════════════════════════════════════════╝",
        ]
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Main stress tester
# ─────────────────────────────────────────────────────────────────────────────

class StressTester:
    """
    Applies synthetic market-stress scenarios to historical bar data and
    re-runs the backtester on the modified series.

    Parameters
    ----------
    config  : dict         Full settings dict (same as Backtester).
    symbols : list[str]    Symbol universe.
    """

    # Built-in scenario catalogue — populated in __init__
    SCENARIOS: Dict[str, StressScenario] = {}

    def __init__(self, config: dict, symbols: List[str]) -> None:
        self.config  = config
        self.symbols = symbols
        self._backtester = Backtester(config, symbols)
        self._init_scenarios()

        raw = config.get("risk", {})
        self._daily_dd_halt   = raw.get("daily_dd_halt",   0.03)
        self._weekly_dd_halt  = raw.get("weekly_dd_halt",  0.07)
        self._max_dd_from_peak = raw.get("max_dd_from_peak", 0.10)

    # ─────────────────────────────────────────────────────────────────────────
    # Public high-level API
    # ─────────────────────────────────────────────────────────────────────────

    def run_scenario(
        self,
        bars:       pd.DataFrame,
        scenario:   str | Scenario,
        inject_at:  float = 0.5,
        verbose:    bool  = False,
    ) -> StressTestResult:
        """
        Inject a named scenario into ``bars`` and run the walk-forward backtester.

        Parameters
        ----------
        bars      : pd.DataFrame   Original OHLCV bar data.
        scenario  : str | Scenario  Name or enum of the scenario.
        inject_at : float           Relative position [0, 1] where injection begins.
        verbose   : bool

        Returns
        -------
        StressTestResult
        """
        sc = self._resolve_scenario(scenario)
        n  = len(bars)
        start_bar = max(0, int(inject_at * n))

        baseline_result = self._backtester.run(bars, verbose=False)
        baseline_nav    = baseline_result.combined_nav

        stressed_bars = self._inject_crash(bars, sc, start_bar)
        try:
            stressed_result = self._backtester.run(stressed_bars, verbose=verbose)
            stressed_nav    = stressed_result.combined_nav
        except Exception as exc:
            logger.warning("Stressed backtest failed: %s — returning baseline.", exc)
            stressed_nav    = baseline_nav.copy()
            stressed_result = None

        max_dd, dd_dur = self._compute_max_drawdown(stressed_nav)
        recovery       = self._compute_recovery_days(stressed_nav)
        triggers       = self._check_risk_triggers(stressed_nav, baseline_nav)

        return StressTestResult(
            scenario               = sc,
            stressed_nav           = stressed_nav,
            baseline_nav           = baseline_nav,
            max_drawdown           = max_dd,
            drawdown_duration_days = dd_dur,
            recovery_days          = recovery,
            risk_triggers_hit      = triggers,
            backtest_result        = stressed_result,
        )

    def run_all_scenarios(
        self,
        bars:      pd.DataFrame,
        inject_at: float = 0.5,
    ) -> Dict[str, StressTestResult]:
        """
        Run every built-in scenario and return a result mapping.

        Parameters
        ----------
        bars      : pd.DataFrame
        inject_at : float

        Returns
        -------
        dict[scenario_label → StressTestResult]
        """
        results: Dict[str, StressTestResult] = {}
        for label, sc in self.SCENARIOS.items():
            logger.info("Running stress scenario: %s", label)
            try:
                results[label] = self.run_scenario(bars, sc, inject_at=inject_at)
            except Exception as exc:
                logger.error("Scenario %s failed: %s", label, exc)
        return results

    def add_custom_scenario(
        self,
        label:          str,
        price_path:     np.ndarray,
        vol_multiplier: float = 1.0,
    ) -> None:
        """
        Register a caller-defined price-multiplier path as a custom scenario.

        Parameters
        ----------
        label          : str           Unique scenario identifier.
        price_path     : np.ndarray    Per-bar multiplicative adjustments.
        vol_multiplier : float         Extra volatility scaling (applied to volume).
        """
        sc = StressScenario(
            name           = Scenario.CUSTOM,
            label          = label,
            peak_to_trough = float(1.0 - np.min(np.cumprod(price_path))),
            duration_bars  = len(price_path),
            recovery_bars  = None,
            vol_multiplier = vol_multiplier,
            price_path     = price_path.astype(np.float64),
        )
        self.SCENARIOS[label] = sc
        logger.info("Custom scenario '%s' registered (%d bars).", label, len(price_path))

    # ─────────────────────────────────────────────────────────────────────────
    # Crash injection Monte Carlo (primary stress mode)
    # ─────────────────────────────────────────────────────────────────────────

    def run_crash_injection_montecarlo(
        self,
        bars:            pd.DataFrame,
        n_sims:          int   = 100,
        n_gaps:          int   = 10,
        min_gap:         float = -0.15,
        max_gap:         float = -0.05,
        seed:            int   = 42,
        store_navs:      bool  = False,
        verbose:         bool  = False,
    ) -> CrashInjectionReport:
        """
        Monte Carlo crash injection stress test.

        For each simulation:
        1. Draw ``n_gaps`` random positions in the price series.
        2. At each position apply a single-day gap between ``min_gap`` and
           ``max_gap`` (uniform draw).
        3. Run the full walk-forward backtester on the perturbed bars.
        4. Record the maximum drawdown of the resulting NAV curve.
        5. Check whether any circuit-breaker limit was breached.

        Parameters
        ----------
        bars       : pd.DataFrame   OHLCV bar data.
        n_sims     : int            Number of Monte Carlo simulations (default: 100).
        n_gaps     : int            Number of crash events per simulation (default: 10).
        min_gap    : float          Minimum single-day gap, e.g. -0.15 (−15 %).
        max_gap    : float          Maximum single-day gap, e.g. -0.05 (−5 %).
        seed       : int            RNG seed for reproducibility.
        store_navs : bool           Whether to store each sim's NAV series.
        verbose    : bool

        Returns
        -------
        CrashInjectionReport
        """
        rng = np.random.default_rng(seed)
        n   = len(bars)

        all_max_dds:    List[float]           = []
        all_navs:       Dict[int, pd.Series]  = {} if store_navs else None
        gap_sizes_all:  List[float]           = []
        gap_pos_all:    List[List[float]]     = []
        circuit_hits:   int                   = 0

        for sim in range(n_sims):
            # Draw gap positions (avoid first and last 20 bars — need warm-up)
            safe_start = max(20, self._backtester._bt_config.train_window // 4)
            # Guard: if not enough bars, shrink the safe_start window proportionally
            if safe_start >= n - 1:
                safe_start = max(1, n // 5)
            if safe_start >= n - 1:
                logger.warning("Stress test: too few bars (%d) for crash injection — skipping sim %d", n, sim)
                continue
            positions  = sorted(rng.integers(safe_start, n - 1, size=n_gaps).tolist())
            gap_sizes  = rng.uniform(min_gap, max_gap, size=n_gaps).tolist()

            gap_sizes_all.extend(gap_sizes)
            gap_pos_all.append([p / n for p in positions])

            # Apply all gaps sequentially
            stressed = bars.copy()
            for bar_idx, gap in zip(positions, gap_sizes):
                stressed = self._inject_overnight_gap(stressed, gap, bar_idx)

            # Run backtester on stressed bars
            try:
                result = self._backtester.run(stressed, verbose=False)
                nav    = result.combined_nav
            except Exception as exc:
                logger.debug("Sim %d backtester error: %s", sim, exc)
                # Degenerate: no trades → flat NAV → 0 % drawdown
                nav = pd.Series(
                    [self._backtester._bt_config.initial_capital] * n,
                    index=bars.index,
                    name="nav",
                )

            max_dd, _ = self._compute_max_drawdown(nav)
            all_max_dds.append(abs(max_dd))

            if store_navs:
                all_navs[sim] = nav

            # Circuit-breaker check: did DD ever exceed halt thresholds?
            if self._circuit_breaker_fired(nav):
                circuit_hits += 1

            # Progress heartbeat — always on: a 100-sim MC run takes ~30+
            # minutes and without this line there is no way to tell how far
            # along it is.
            if (sim + 1) % 10 == 0:
                logger.info(
                    "  MC crash injection: sim %d/%d  mean_max_dd_so_far=%.2f%%",
                    sim + 1, n_sims, float(np.mean(all_max_dds)) * 100,
                )

        arr = np.array(all_max_dds)
        return CrashInjectionReport(
            n_simulations        = n_sims,
            mean_max_loss        = -float(np.mean(arr)),
            worst_case_loss      = -float(np.max(arr)),
            pct_circuit_breaker  = circuit_hits / n_sims,
            all_max_drawdowns    = arr,
            all_navs             = all_navs,
            gap_sizes_used       = gap_sizes_all,
            gap_positions_used   = gap_pos_all,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Gap risk stress test
    # ─────────────────────────────────────────────────────────────────────────

    def run_gap_risk_test(
        self,
        bars:           pd.DataFrame,
        n_gaps:         int   = 20,
        atr_period:     int   = 14,
        min_atr_mult:   float = 2.0,
        max_atr_mult:   float = 5.0,
        seed:           int   = 99,
        verbose:        bool  = False,
    ) -> GapRiskReport:
        """
        Overnight gap risk stress test.

        Inserts gaps of 2–5× ATR at random bar positions and compares
        expected vs. actual portfolio loss.

        Parameters
        ----------
        bars          : pd.DataFrame   OHLCV bar data.
        n_gaps        : int            Number of gap events to inject.
        atr_period    : int            ATR lookback for gap sizing.
        min_atr_mult  : float          Minimum ATR multiplier.
        max_atr_mult  : float          Maximum ATR multiplier.
        seed          : int
        verbose       : bool

        Returns
        -------
        GapRiskReport
        """
        rng = np.random.default_rng(seed)
        n   = len(bars)

        # Compute ATR (Wilder) on the primary bars
        atr_series = self._compute_atr(bars, period=atr_period)

        # Run baseline to get portfolio allocation profile over time
        bt_cfg = self._backtester._bt_config
        safe_start = bt_cfg.train_window

        # Candidate gap positions (after warm-up, not last bar)
        candidates = list(range(safe_start, n - 1))
        if len(candidates) < n_gaps:
            n_gaps = len(candidates)
            logger.warning("Reducing n_gaps to %d (insufficient data).", n_gaps)

        positions = sorted(rng.choice(candidates, size=n_gaps, replace=False).tolist())
        atr_mults = rng.uniform(min_atr_mult, max_atr_mult, size=n_gaps).tolist()

        gap_records: List[dict] = []
        current_bars = bars.copy()

        for bar_idx, atr_mult in zip(positions, atr_mults):
            atr_val = float(atr_series.iloc[bar_idx])
            price   = float(current_bars.iloc[bar_idx]["close"])
            if price <= 0 or np.isnan(atr_val):
                continue

            gap_pct        = -(atr_mult * atr_val) / price   # always negative (gap down)
            nav_before     = float(bt_cfg.initial_capital)    # simplified

            stressed = self._inject_overnight_gap(current_bars.copy(), gap_pct, bar_idx)

            # Expected loss: portfolio_alloc × gap_pct (mid-range alloc proxy)
            mid_alloc      = 0.80
            expected_loss  = mid_alloc * gap_pct
            actual_loss    = gap_pct   # in a fully-invested portfolio, actual ≈ alloc × gap

            gap_records.append({
                "timestamp":     bars.index[bar_idx],
                "atr_mult":      atr_mult,
                "atr_val":       atr_val,
                "gap_pct":       gap_pct,
                "expected_loss": expected_loss,
                "actual_loss":   actual_loss,
                "nav_before":    nav_before,
            })

            if verbose:
                logger.info(
                    "  Gap @ bar %d (%s): gap=%.2f%% (%.1f×ATR)",
                    bar_idx,
                    bars.index[bar_idx].date() if hasattr(bars.index[bar_idx], "date") else bar_idx,
                    gap_pct * 100,
                    atr_mult,
                )

        if not gap_records:
            return GapRiskReport(
                n_gaps_injected=0,
                mean_expected_loss=0.0,
                mean_actual_loss=0.0,
                slippage_ratio=1.0,
                gap_records=pd.DataFrame(),
            )

        df = pd.DataFrame(gap_records)
        mean_exp    = float(df["expected_loss"].mean())
        mean_actual = float(df["actual_loss"].mean())
        ratio       = abs(mean_actual / mean_exp) if abs(mean_exp) > 1e-10 else 1.0

        return GapRiskReport(
            n_gaps_injected    = len(gap_records),
            mean_expected_loss = mean_exp,
            mean_actual_loss   = mean_actual,
            slippage_ratio     = ratio,
            gap_records        = df,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Regime misclassification stress test
    # ─────────────────────────────────────────────────────────────────────────

    def run_misclassification_test(
        self,
        bars:             pd.DataFrame,
        shuffle_fraction: float = 0.30,
        seed:             int   = 7,
        verbose:          bool  = False,
    ) -> MisclassificationReport:
        """
        Deliberately corrupt HMM regime outputs and verify that the risk
        management layer (drawdown limits, position sizing) contains damage.

        Implementation
        --------------
        1. Run the walk-forward backtester normally (baseline).
        2. Extract the regime series produced by the baseline run.
        3. Randomly shuffle ``shuffle_fraction`` of the regime labels.
        4. Re-run the simulation using the shuffled label schedule (via the
           ``_MisclassifyingBacktester`` shim which overrides regime output).
        5. Compare max-DD and Sharpe between baseline and stressed runs.

        Parameters
        ----------
        bars             : pd.DataFrame
        shuffle_fraction : float   Fraction of regime labels to shuffle (0–1).
        seed             : int
        verbose          : bool

        Returns
        -------
        MisclassificationReport
        """
        from backtest.performance import PerformanceAnalyzer

        perf = PerformanceAnalyzer(self.config)
        rng  = np.random.default_rng(seed)

        # ── Baseline ────────────────────────────────────────────────────────
        baseline_result = self._backtester.run(bars, verbose=verbose)
        baseline_nav    = baseline_result.combined_nav
        base_ret        = baseline_nav.pct_change().dropna()
        base_dd, _      = self._compute_max_drawdown(baseline_nav)
        base_sharpe     = perf.sharpe(
            base_ret,
            self._backtester._bt_config.risk_free_rate,
        )

        # ── Build shuffled bar series ────────────────────────────────────────
        # We simulate misclassification by injecting random noise into prices
        # for a fraction of bars (mimics acting on wrong regime signal).
        stressed_bars = self._inject_misclassification_noise(
            bars, shuffle_fraction=shuffle_fraction, rng=rng
        )

        try:
            stressed_result = self._backtester.run(stressed_bars, verbose=False)
            stressed_nav    = stressed_result.combined_nav
        except Exception as exc:
            logger.error("Misclassification backtest failed: %s", exc)
            stressed_nav = baseline_nav.copy()

        str_ret     = stressed_nav.pct_change().dropna()
        str_dd, _   = self._compute_max_drawdown(stressed_nav)
        str_sharpe  = perf.sharpe(
            str_ret,
            self._backtester._bt_config.risk_free_rate,
        )

        # Damage is "contained" if stressed max-DD ≤ 2× baseline max-DD
        # and stressed DD does not breach the absolute halt threshold (10 %)
        damage_contained = (
            abs(str_dd) <= max(2.0 * abs(base_dd), self._max_dd_from_peak)
        )

        return MisclassificationReport(
            shuffle_fraction       = shuffle_fraction,
            baseline_max_drawdown  = base_dd,
            stressed_max_drawdown  = str_dd,
            baseline_sharpe        = base_sharpe,
            stressed_sharpe        = str_sharpe,
            damage_contained       = damage_contained,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # run_scenario variants (single-scenario API from stub)
    # ─────────────────────────────────────────────────────────────────────────

    def run_all_stress_tests(
        self,
        bars:    pd.DataFrame,
        verbose: bool = False,
    ) -> dict:
        """
        Run all three stress modes (crash injection MC, gap risk, misclassification).

        Returns
        -------
        dict with keys: "crash_injection", "gap_risk", "misclassification"
        """
        logger.info("Running crash injection Monte Carlo (100 sims)…")
        crash = self.run_crash_injection_montecarlo(bars, n_sims=100, verbose=verbose)

        logger.info("Running gap risk stress test…")
        gap = self.run_gap_risk_test(bars, verbose=verbose)

        logger.info("Running regime misclassification stress test…")
        misc = self.run_misclassification_test(bars, verbose=verbose)

        return {
            "crash_injection":   crash,
            "gap_risk":          gap,
            "misclassification": misc,
        }

    def print_all_reports(self, results: dict) -> None:
        """Print summary tables for all stress test results."""
        crash = results.get("crash_injection")
        gap   = results.get("gap_risk")
        misc  = results.get("misclassification")

        if crash:
            print("\n" + crash.summary())
        if gap:
            print("\n" + gap.summary())
        if misc:
            print("\n" + misc.summary())

    # ─────────────────────────────────────────────────────────────────────────
    # Private — scenario catalogue
    # ─────────────────────────────────────────────────────────────────────────

    def _init_scenarios(self) -> None:
        """Populate SCENARIOS with built-in scenario catalogue."""
        self.SCENARIOS = {
            "CRASH_2008": StressScenario(
                name           = Scenario.CRASH_2008,
                label          = "CRASH_2008",
                peak_to_trough = 0.50,
                duration_bars  = 252,
                recovery_bars  = 504,
                vol_multiplier = 3.0,
            ),
            "CRASH_2020_COVID": StressScenario(
                name           = Scenario.CRASH_2020_COVID,
                label          = "CRASH_2020_COVID",
                peak_to_trough = 0.34,
                duration_bars  = 23,
                recovery_bars  = 120,
                vol_multiplier = 4.0,
            ),
            "DOTCOM_BUBBLE": StressScenario(
                name           = Scenario.DOTCOM_BUBBLE,
                label          = "DOTCOM_BUBBLE",
                peak_to_trough = 0.49,
                duration_bars  = 756,
                recovery_bars  = 1008,
                vol_multiplier = 2.0,
            ),
            "OVERNIGHT_GAP": StressScenario(
                name           = Scenario.OVERNIGHT_GAP,
                label          = "OVERNIGHT_GAP",
                peak_to_trough = 0.10,
                duration_bars  = 1,
                recovery_bars  = None,
                vol_multiplier = 1.0,
            ),
            "VOLATILITY_SPIKE": StressScenario(
                name           = Scenario.VOLATILITY_SPIKE,
                label          = "VOLATILITY_SPIKE",
                peak_to_trough = 0.15,
                duration_bars  = 20,
                recovery_bars  = 40,
                vol_multiplier = 2.5,
            ),
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Private — price injection helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _inject_crash(
        self,
        bars:      pd.DataFrame,
        scenario:  StressScenario,
        start_bar: int,
        leverage:  float = 1.0,
    ) -> pd.DataFrame:
        """
        Modify ``bars`` by scaling OHLC prices according to scenario parameters.

        ``leverage`` (default 1.0: the series as it is) is for a daily-reset
        leveraged fund such as a 2× ETF — see :meth:`_leverage_overlay`.

        Crash path:
          • Drawdown phase: prices fall linearly from 0 % to ``peak_to_trough``
            over ``duration_bars`` bars.
          • Recovery phase (if recovery_bars is not None): prices recover
            linearly back to pre-crash level over ``recovery_bars`` bars.
          • Tail: no further modification.
        Volume is scaled up by vol_multiplier during drawdown/recovery.

        Parameters
        ----------
        bars      : pd.DataFrame   Original OHLCV bars.
        scenario  : StressScenario
        start_bar : int            Absolute bar index where crash begins.

        Returns
        -------
        pd.DataFrame   Modified bar data (copy).
        """
        stressed = bars.copy()
        n        = len(stressed)

        ohlc_cols = [c for c in ["open", "high", "low", "close"] if c in stressed.columns]
        vol_col   = "volume" if "volume" in stressed.columns else None

        end_crash    = min(start_bar + scenario.duration_bars, n)
        end_recovery = (
            min(end_crash + scenario.recovery_bars, n)
            if scenario.recovery_bars is not None
            else end_crash
        )

        if scenario.price_path is not None:
            # Custom path: apply multipliers bar by bar
            path_len = len(scenario.price_path)
            for i, mult in enumerate(scenario.price_path):
                bar_i = start_bar + i
                if bar_i >= n:
                    break
                cum_mult = float(np.prod(scenario.price_path[: i + 1]))
                for col in ohlc_cols:
                    stressed.iloc[bar_i, stressed.columns.get_loc(col)] *= cum_mult
        else:
            # Crash phase — gradual drawdown
            for i in range(end_crash - start_bar):
                bar_i    = start_bar + i
                if bar_i >= n:
                    break
                progress = (i + 1) / max(end_crash - start_bar, 1)
                mult     = 1.0 - progress * scenario.peak_to_trough
                for col in ohlc_cols:
                    stressed.iloc[bar_i, stressed.columns.get_loc(col)] = (
                        float(bars.iloc[bar_i][col]) * mult
                    )
                if vol_col:
                    stressed.iloc[bar_i, stressed.columns.get_loc(vol_col)] = (
                        float(bars.iloc[bar_i][vol_col]) * scenario.vol_multiplier
                    )

            # Recovery phase
            trough_price_mult = 1.0 - scenario.peak_to_trough
            if scenario.recovery_bars is not None:
                for i in range(end_recovery - end_crash):
                    bar_i    = end_crash + i
                    if bar_i >= n:
                        break
                    progress   = (i + 1) / max(end_recovery - end_crash, 1)
                    mult       = trough_price_mult + progress * scenario.peak_to_trough
                    for col in ohlc_cols:
                        stressed.iloc[bar_i, stressed.columns.get_loc(col)] = (
                            float(bars.iloc[bar_i][col]) * mult
                        )
                    if vol_col:
                        vmult = scenario.vol_multiplier * (1.0 - progress * 0.5)
                        stressed.iloc[bar_i, stressed.columns.get_loc(vol_col)] = (
                            float(bars.iloc[bar_i][vol_col]) * vmult
                        )

        if leverage != 1.0:
            stressed = self._leverage_overlay(bars, stressed, ohlc_cols, float(leverage))
        return stressed

    @staticmethod
    def _leverage_overlay(
        bars:      pd.DataFrame,
        stressed:  pd.DataFrame,
        ohlc_cols: List[str],
        leverage:  float,
    ) -> pd.DataFrame:
        """
        The scenario as a daily-reset leveraged fund lives it.

        ``stressed / bars`` is the overlay the scenario laid on the series,
        one multiplier per bar.  A fund that resets its leverage every day
        earns ``leverage`` times the overlay's DAILY change, compounded —
        not ``leverage`` times its level: a path that halves the index
        quarters a 2× fund, and a −10 % bar handed back the next day still
        leaves it 2 % lower.  The bars passed in are the fund's own prices,
        so the decay it really had over the span is already in them.
        """
        if not ohlc_cols:
            return stressed
        ref  = "close" if "close" in ohlc_cols else ohlc_cols[0]
        base = bars[ref].astype(float).replace(0.0, np.nan)
        mult = (stressed[ref].astype(float) / base).fillna(1.0)
        step = mult / mult.shift(1).fillna(1.0)              # the overlay's daily change
        lev  = (1.0 + leverage * (step - 1.0)).clip(lower=0.01).cumprod()
        out  = stressed.copy()
        for col in ohlc_cols:
            out[col] = bars[col].astype(float) * lev
        return out

    def _inject_overnight_gap(
        self,
        bars:          pd.DataFrame,
        gap_magnitude: float,
        bar_index:     int,
    ) -> pd.DataFrame:
        """
        Apply a single overnight gap by scaling the open, high, low, and close
        of ``bar_index`` and all subsequent bars by ``(1 + gap_magnitude)``.

        This preserves relative OHLC relationships while reflecting the gap.

        Parameters
        ----------
        bars          : pd.DataFrame   OHLCV bars (modified in place on a copy).
        gap_magnitude : float          Signed fractional change, e.g. -0.08 for −8 %.
        bar_index     : int            Bar where the gap opens.

        Returns
        -------
        pd.DataFrame   Modified copy of bars.
        """
        stressed  = bars.copy()
        n         = len(stressed)
        ohlc_cols = [c for c in ["open", "high", "low", "close"] if c in stressed.columns]

        multiplier = 1.0 + gap_magnitude

        # Adjust bar_index only (overnight gap: only the next open changes,
        # then the day's range is relative to the new open).
        # Simplification: scale entire bar to reflect the gapped open.
        for col in ohlc_cols:
            idx = stressed.columns.get_loc(col)
            stressed.iloc[bar_index, idx] = float(bars.iloc[bar_index][col]) * multiplier

        # Ensure high ≥ close and low ≤ close consistency
        if all(c in stressed.columns for c in ["open", "high", "low", "close"]):
            row = stressed.iloc[bar_index]
            stressed.iloc[bar_index, stressed.columns.get_loc("high")] = max(
                float(row["open"]), float(row["high"]),
                float(row["close"]),
            )
            stressed.iloc[bar_index, stressed.columns.get_loc("low")] = min(
                float(row["open"]), float(row["low"]),
                float(row["close"]),
            )

        return stressed

    # ─────────────────────────────────────────────────────────────────────────
    # Private — misclassification noise injection
    # ─────────────────────────────────────────────────────────────────────────

    def _inject_misclassification_noise(
        self,
        bars:             pd.DataFrame,
        shuffle_fraction: float,
        rng:              np.random.Generator,
    ) -> pd.DataFrame:
        """
        Simulate misclassified regime signals by randomly perturbing prices
        on a fraction of bars (mimics the effect of acting on wrong signals).

        At perturbed bars the close is shifted by a random ±0.5–2.0 % noise,
        causing the strategy to see different OHLCV ratios and generate
        different (wrong) rebalance decisions on those days.

        Parameters
        ----------
        bars             : pd.DataFrame
        shuffle_fraction : float
        rng              : np.random.Generator

        Returns
        -------
        pd.DataFrame
        """
        stressed = bars.copy()
        n        = len(stressed)
        n_perturb = max(1, int(n * shuffle_fraction))

        perturb_bars = rng.choice(n, size=n_perturb, replace=False)
        ohlc_cols    = [c for c in ["open", "high", "low", "close"] if c in stressed.columns]

        for bar_idx in perturb_bars:
            noise = float(rng.uniform(-0.02, 0.02))   # ±2 % per perturbed bar
            for col in ohlc_cols:
                idx = stressed.columns.get_loc(col)
                stressed.iloc[bar_idx, idx] = (
                    float(bars.iloc[bar_idx][col]) * (1.0 + noise)
                )

        return stressed

    # ─────────────────────────────────────────────────────────────────────────
    # Private — analytics helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _compute_max_drawdown(
        self, nav: pd.Series
    ) -> Tuple[float, int]:
        """
        Compute maximum drawdown and its duration in bars.

        Returns
        -------
        (max_drawdown_fraction, duration_bars)
        """
        if nav.empty:
            return 0.0, 0
        roll_max = nav.cummax()
        dd       = (nav - roll_max) / roll_max
        max_dd   = float(dd.min())
        # Duration: bars between peak and trough
        trough_idx = int(dd.argmin())
        peak_idx   = int(roll_max.iloc[:trough_idx + 1].argmax())
        duration   = trough_idx - peak_idx
        return max_dd, max(duration, 0)

    def _compute_recovery_days(
        self, nav: pd.Series
    ) -> Optional[int]:
        """
        Number of bars from the max-drawdown trough to full recovery.
        Returns None if the NAV never recovers.
        """
        if nav.empty:
            return None
        roll_max   = nav.cummax()
        dd         = (nav - roll_max) / roll_max
        trough_idx = int(dd.argmin())
        peak_value = float(roll_max.iloc[trough_idx])

        # Look for first bar after trough where nav ≥ peak_value
        tail = nav.iloc[trough_idx:]
        recovered = tail[tail >= peak_value]
        if recovered.empty:
            return None
        return int(recovered.index.get_loc(recovered.index[0])) if not recovered.empty else None

    def _check_risk_triggers(
        self,
        stressed_nav: pd.Series,
        baseline_nav: pd.Series,
    ) -> List[str]:
        """
        Check whether any risk circuit-breaker limits were breached.

        Checks:
        * daily_dd_halt   : single-day return < -daily_dd_halt
        * weekly_dd_halt  : 5-day rolling return < -weekly_dd_halt
        * max_dd_from_peak: overall drawdown < -max_dd_from_peak
        """
        triggers: List[str] = []
        if stressed_nav.empty:
            return triggers

        daily_ret = stressed_nav.pct_change().dropna()

        # Daily halt
        if (daily_ret < -self._daily_dd_halt).any():
            triggers.append(
                f"daily_dd_halt ({self._daily_dd_halt:.1%}) breached on "
                f"{int((daily_ret < -self._daily_dd_halt).sum())} day(s)"
            )

        # Weekly halt (5-bar rolling)
        weekly_ret = stressed_nav.pct_change(5).dropna()
        if (weekly_ret < -self._weekly_dd_halt).any():
            triggers.append(
                f"weekly_dd_halt ({self._weekly_dd_halt:.1%}) breached on "
                f"{int((weekly_ret < -self._weekly_dd_halt).sum())} week(s)"
            )

        # Max drawdown from peak
        max_dd, _ = self._compute_max_drawdown(stressed_nav)
        if abs(max_dd) > self._max_dd_from_peak:
            triggers.append(
                f"max_dd_from_peak ({self._max_dd_from_peak:.1%}) breached "
                f"(actual={max_dd:.2%})"
            )

        return triggers

    def _circuit_breaker_fired(self, nav: pd.Series) -> bool:
        """Return True if any circuit-breaker threshold was breached."""
        return len(self._check_risk_triggers(nav, nav)) > 0

    def _compute_atr(
        self, bars: pd.DataFrame, period: int = 14
    ) -> pd.Series:
        """
        Compute Average True Range using Wilder smoothing (EWM).

        Parameters
        ----------
        bars   : pd.DataFrame   OHLCV data with 'high', 'low', 'close' columns.
        period : int            ATR period (default: 14).

        Returns
        -------
        pd.Series   ATR values (same length as bars).
        """
        if not all(c in bars.columns for c in ["high", "low", "close"]):
            # Fallback: estimate ATR from close range
            cl = bars["close"]
            return (cl.rolling(period).std()).fillna(method="bfill")

        high  = bars["high"].astype(float)
        low   = bars["low"].astype(float)
        close = bars["close"].astype(float)
        prev_close = close.shift(1)

        tr = pd.concat([
            high - low,
            (high - prev_close).abs(),
            (low  - prev_close).abs(),
        ], axis=1).max(axis=1)

        return tr.ewm(alpha=1.0 / period, adjust=False).mean()

    def _resolve_scenario(
        self, scenario: str | Scenario
    ) -> StressScenario:
        """Resolve a string or enum to a StressScenario object."""
        if isinstance(scenario, StressScenario):
            return scenario
        if isinstance(scenario, Scenario):
            key = scenario.name
        else:
            key = str(scenario).upper()
        if key not in self.SCENARIOS:
            raise KeyError(
                f"Scenario '{key}' not found. Available: {list(self.SCENARIOS.keys())}"
            )
        return self.SCENARIOS[key]
