"""
core/signal_generator.py
========================
Combines HMM regime output, trend filter, and strategy rules into
actionable rebalancing signals.

NOTE — NOT part of the live loop
--------------------------------
The live pipeline in ``main.py`` calls
:class:`~core.regime_strategies.StrategyOrchestrator` directly and
validates each per-symbol signal through
:class:`~core.risk_manager.RiskManager`.  This module is an OPTIONAL
portfolio-level wrapper (single Signal with target weights + action);
callers must supply ``bars_by_symbol`` for the strategies to size from.

Pipeline
--------
1. Receive latest feature DataFrame from the data layer.
2. Query :class:`~core.hmm_engine.HMMEngine` for the current regime.
3. Compute the trend filter (moving-average crossover or similar).
4. Pass regime + trend to :class:`~core.regime_strategies.RegimeStrategies`
   to obtain target weights.
5. Apply uncertainty scaling if HMM posterior < ``min_confidence``.
6. Check against :class:`~core.risk_manager.RiskManager` before emitting
   the final signal.

The generator emits a :class:`Signal` object which the order executor
can act on directly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

import pandas as pd

from core.hmm_engine import HMMEngine, VolRegime, RegimeState
from core.regime_strategies import RegimeStrategies, AllocationResult
from core.risk_manager import RiskManager

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------

class SignalAction(Enum):
    """High-level action derived from the regime / allocation decision."""

    REBALANCE = auto()    # Weights differ enough to warrant trading
    HOLD = auto()         # Within rebalance_threshold; no trades needed
    REDUCE = auto()       # Risk-manager triggered half-size mode
    HALT = auto()         # Risk-manager halted all trading


@dataclass
class Signal:
    """A complete rebalancing signal ready for the order executor."""

    action: SignalAction
    target_weights: pd.Series               # symbol → target weight
    target_leverage: float
    regime: VolRegime
    regime_state: RegimeState
    trend_confirmed: bool
    posterior_confidence: float
    notes: str = ""
    timestamp: Optional[pd.Timestamp] = None


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

class SignalGenerator:
    """
    Orchestrates the full signal-generation pipeline.

    Parameters
    ----------
    hmm_engine  : HMMEngine
    strategies  : RegimeStrategies
    risk_manager: RiskManager
    config      : dict
        Top-level config dict (all sections); relevant keys are
        ``hmm.min_confidence`` and ``strategy.rebalance_threshold``.
    """

    def __init__(
        self,
        hmm_engine: HMMEngine,
        strategies: RegimeStrategies,
        risk_manager: RiskManager,
        config: dict,
    ) -> None:
        self.hmm_engine   = hmm_engine
        self.strategies   = strategies
        self.risk_manager = risk_manager
        self.config       = config

        strat_cfg = config.get("strategy", {})
        hmm_cfg   = config.get("hmm", {})

        self._rebalance_threshold: float = strat_cfg.get("rebalance_threshold", 0.10)
        self._min_confidence:      float = hmm_cfg.get("min_confidence", 0.55)
        self._trend_window:        int   = strat_cfg.get("trend_ma_window", 200)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        features: pd.DataFrame,
        current_weights: Optional[pd.Series] = None,
        current_positions: Optional[dict[str, float]] = None,
        bars_by_symbol: Optional[dict[str, pd.DataFrame]] = None,
    ) -> Signal:
        """
        Run the full signal pipeline and return a :class:`Signal`.

        Parameters
        ----------
        features          : pd.DataFrame
            Rolling feature window (latest bar last).
        current_weights   : pd.Series, optional
            Live portfolio weights; used for rebalance-threshold check.
        current_positions : dict, optional
            symbol → notional value for risk checks.
        bars_by_symbol    : dict[str, pd.DataFrame], optional
            Per-symbol OHLCV bars for the strategy layer.  REQUIRED for
            non-zero target weights: without bars every strategy returns
            None and the allocation degenerates to all-cash HOLD.

        Returns
        -------
        Signal
        """
        # ── Step 1: HMM regime prediction ─────────────────────────────
        try:
            regime_states = self.hmm_engine.predict_regime_filtered(features)
            regime_state  = regime_states[-1]
        except Exception as exc:
            logger.warning("HMM prediction failed: %s — holding current regime.", exc)
            # Return a HOLD signal rather than crashing
            return Signal(
                action             = SignalAction.HOLD,
                target_weights     = current_weights if current_weights is not None
                                     else pd.Series(dtype=float),
                target_leverage    = 1.0,
                regime             = VolRegime.MID,
                regime_state       = None,   # type: ignore[arg-type]
                trend_confirmed    = False,
                posterior_confidence = 0.0,
                notes              = f"HMM error: {exc}",
                timestamp          = pd.Timestamp.now(tz="UTC"),
            )

        # ── Step 2: Trend filter ───────────────────────────────────────
        trend_confirmed = False
        if "close" in features.columns:
            try:
                trend_confirmed = self.compute_trend_filter(features["close"])
            except Exception as exc:
                logger.debug("Trend filter failed: %s", exc)

        # ── Step 3: Check circuit breaker / halt ──────────────────────
        cb_level = getattr(self.risk_manager, "circuit_breaker", None)
        if cb_level is not None:
            from core.risk_manager import CircuitBreakerLevel
            level = getattr(cb_level, "level", None)
            if level is not None and level.name in ("HALT_DAILY", "HALT_WEEKLY", "HALT_ALL"):
                return Signal(
                    action               = SignalAction.HALT,
                    target_weights       = pd.Series(dtype=float),
                    target_leverage      = 0.0,
                    regime               = getattr(regime_state, "vol_regime", VolRegime.MID),
                    regime_state         = regime_state,
                    trend_confirmed      = trend_confirmed,
                    posterior_confidence = regime_state.probability,
                    notes                = f"Circuit breaker HALT: {level.name}",
                    timestamp            = pd.Timestamp.now(tz="UTC"),
                )

        # ── Step 4: Allocation from strategy layer ────────────────────
        is_flickering = False
        if hasattr(self.hmm_engine, "is_flickering"):
            try:
                is_flickering = self.hmm_engine.is_flickering()
            except Exception:
                pass

        try:
            allocation = self.strategies.get_target_allocation(
                regime_state    = regime_state,
                bars_by_symbol  = bars_by_symbol or {},
                current_weights = current_weights,
                is_flickering   = is_flickering,
            )
        except Exception as exc:
            logger.error("Strategy allocation failed: %s", exc)
            allocation = AllocationResult(
                target_weights    = current_weights if current_weights is not None
                                    else pd.Series(dtype=float),
                target_leverage   = 1.0,
                cash_weight       = 1.0,
                signals           = [],
                notes             = f"Allocation error: {exc}",
                regime_id         = getattr(regime_state, "state_id", -1),
                regime_name       = "UNKNOWN",
                regime_probability= getattr(regime_state, "probability", 0.0),
                in_uncertainty    = True,
            )

        # ── Step 5: Resolve action ────────────────────────────────────
        action = self._resolve_action(allocation, current_weights)

        # ── Step 6: Apply reduce scaling if risk manager says reduce ──
        risk_status = getattr(self.risk_manager, "circuit_breaker_level", None)
        if risk_status is not None:
            from core.risk_manager import CircuitBreakerLevel
            if risk_status in (
                CircuitBreakerLevel.REDUCE_DAILY,
                CircuitBreakerLevel.REDUCE_WEEKLY,
            ):
                action = SignalAction.REDUCE
                scale = self.config.get("strategy", {}).get("uncertainty_size_mult", 0.50)
                allocation.target_weights = allocation.target_weights * scale
                allocation.notes += f"  [Reduced ×{scale:.2f} by circuit breaker]"

        # ── Confidence adjustment ──────────────────────────────────────
        confidence = getattr(regime_state, "probability", 0.0)
        if confidence < self._min_confidence and action == SignalAction.REBALANCE:
            scale = self.config.get("strategy", {}).get("uncertainty_size_mult", 0.50)
            allocation.target_weights = allocation.target_weights * scale
            allocation.notes += f"  [Low confidence {confidence:.2f} — size halved]"

        # ── Step 7: Determine VolRegime enum ──────────────────────────
        # RegimeState carries the volatility tier directly in .vol_regime
        # (.regime_name does not exist — the human label lives in .label).
        regime_enum = getattr(regime_state, "vol_regime", None)
        if not isinstance(regime_enum, VolRegime):
            regime_name_str = getattr(regime_enum, "value", str(regime_enum)).upper()
            try:
                regime_enum = VolRegime[regime_name_str]
            except KeyError:
                regime_enum = VolRegime.MID

        signal = Signal(
            action               = action,
            target_weights       = allocation.target_weights,
            target_leverage      = allocation.target_leverage,
            regime               = regime_enum,
            regime_state         = regime_state,
            trend_confirmed      = trend_confirmed,
            posterior_confidence = confidence,
            notes                = allocation.notes,
            timestamp            = pd.Timestamp.now(tz="UTC"),
        )

        return self._annotate_signal(signal)

    def compute_trend_filter(self, prices: pd.Series) -> bool:
        """
        Simple trend filter: return ``True`` when the latest price is above
        its 200-bar simple moving average.

        Parameters
        ----------
        prices : pd.Series
            Close prices (latest last), must have ≥ 200 observations.

        Returns
        -------
        bool
        """
        n = self._trend_window
        if len(prices) < n:
            return True   # insufficient data → assume uptrend (ALWAYS LONG)
        ma = prices.iloc[-n:].mean()
        return float(prices.iloc[-1]) > float(ma)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _resolve_action(
        self,
        allocation: AllocationResult,
        current_weights: Optional[pd.Series],
    ) -> SignalAction:
        """
        Map an :class:`~core.regime_strategies.AllocationResult` and risk
        status to a :class:`SignalAction`.

        Logic
        -----
        * HALT_ALL / HALT_DAILY / HALT_WEEKLY  → HALT
        * REDUCE_*                              → REDUCE
        * |target − current| > threshold        → REBALANCE
        * otherwise                             → HOLD
        """
        # All-cash allocation is effectively a HOLD (nothing to rebalance into)
        if allocation.target_weights.empty:
            return SignalAction.HOLD

        if current_weights is None or current_weights.empty:
            # No current exposure; any non-zero target requires rebalancing
            nonzero = (allocation.target_weights.abs() > 1e-6).any()
            return SignalAction.REBALANCE if nonzero else SignalAction.HOLD

        # Align indices — missing symbols treated as 0 weight
        all_syms = allocation.target_weights.index.union(current_weights.index)
        target  = allocation.target_weights.reindex(all_syms, fill_value=0.0)
        current = current_weights.reindex(all_syms, fill_value=0.0)

        # Strictly greater — consistent with StrategyOrchestrator.should_rebalance
        max_delta = (target - current).abs().max()
        if max_delta > self._rebalance_threshold:
            return SignalAction.REBALANCE

        return SignalAction.HOLD

    def _annotate_signal(self, signal: Signal) -> Signal:
        """
        Append human-readable notes to ``signal.notes`` summarising the
        decision logic (for logging / dashboard display).
        """
        parts = [signal.notes] if signal.notes else []

        regime_name = getattr(signal.regime, "value", str(signal.regime))
        parts.append(
            f"Regime={regime_name} "
            f"conf={signal.posterior_confidence:.2f} "
            f"trend={'✓' if signal.trend_confirmed else '✗'} "
            f"action={signal.action.name}"
        )

        weights_str = ", ".join(
            f"{sym}:{w:.1%}"
            for sym, w in signal.target_weights.items()
            if abs(w) > 1e-4
        )
        if weights_str:
            parts.append(f"weights=[{weights_str}]")

        signal.notes = "  ".join(parts)
        return signal
