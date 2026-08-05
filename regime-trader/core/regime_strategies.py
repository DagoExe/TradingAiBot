"""
core/regime_strategies.py
=========================
Volatility-based portfolio allocation strategy layer.

DESIGN PHILOSOPHY
-----------------
The HMM excels at detecting VOLATILITY ENVIRONMENTS, not price direction.
Three facts drive the entire strategy:

  1. Stocks trend upward ~70 % of the time in low-volatility periods.
  2. The worst drawdowns cluster in high-volatility spikes.
  3. V-shaped recoveries happen fast — the HMM is 2-3 bars late detecting them.

Therefore:

  Low vol  → be fully invested (calm markets trend up)
  Mid vol  → stay invested if trend intact, reduce if broken
  High vol → reduce to 60 % (catch V-rebounds, avoid leverage decay)

ALWAYS LONG, NEVER SHORT.
--------------------------
Shorting destroys returns because:
  • Markets have long-term upward drift.
  • V-shaped recoveries wipe out short gains instantly.
  • The correct response to high volatility is REDUCING allocation,
    not reversing direction.

VOLATILITY RANK MAPPING
------------------------
Regardless of the label ("CRASH", "BULL", etc.), each regime is classified
by the RANK of its expected_volatility relative to all other regimes:

  position = rank / (n_regimes - 1)
  position ≤ 0.33  →  LowVolBullStrategy
  position ≥ 0.67  →  HighVolDefensiveStrategy
  else             →  MidVolCautiousStrategy

This sort is INDEPENDENT of the return-based label sort used in hmm_engine.py.

THREE STRATEGY CLASSES
-----------------------
LowVolBullStrategy     : 95 % alloc, 1.25× leverage
                         Stop: max(price − 3×ATR, EMA50 − 0.5×ATR)

MidVolCautiousStrategy : price > EMA50 → 95 % / 1.0×
                         price ≤ EMA50 → 60 % / 1.0×
                         Stop: EMA50 − 0.5×ATR

HighVolDefensiveStrategy: 60 % alloc, 1.0× leverage  (LONG — never short)
                          Stop: EMA50 − 1.0×ATR

STOP CLAMP (all three strategies)
---------------------------------
Every stop is additionally clamped to ≤ price − 0.5×ATR: a LONG stop must
never sit at or above the entry price, which the EMA50-based formulas can
otherwise produce when price dips below EMA50.  Note that for
HighVolDefensive this clamp can make the effective stop TIGHTER than the
nominal EMA50 − 1.0×ATR when price is under EMA50.

UNCERTAINTY MODE
----------------
Activates when ANY of:
  • regime_probability < min_confidence (0.55)
  • the HMM is_flickering
  • the regime is in transition (new candidate not yet confirmed)
Effect: position_size_pct × 0.5, confidence × 0.5, leverage forced to 1.0×.
Marker: " [UNCERTAINTY — size halved]" appended to Signal.reasoning.

REBALANCING
-----------
Only rebalance when any symbol's weight deviates > rebalance_threshold (10 %)
from its current weight.  This prevents churn from minor probability noise.
"""

from __future__ import annotations

import dataclasses
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Optional

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from core.hmm_engine import RegimeInfo, RegimeLabel, RegimeState

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Enums
# ─────────────────────────────────────────────────────────────────────────────

class Direction(str, Enum):
    """Trading direction.  ALWAYS LONG — never short."""

    LONG = "LONG"
    FLAT = "FLAT"   # reduce to cash / no position


# ─────────────────────────────────────────────────────────────────────────────
# Signal dataclass (per-symbol strategy output)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Signal:
    """
    Per-symbol directional signal produced by a strategy class.

    This is distinct from the portfolio-level ``Signal`` in
    ``core/signal_generator.py`` which carries target_weights and action.
    The ``StrategyOrchestrator`` aggregates a list of these into
    portfolio target weights for the ``SignalGenerator``.

    Attributes
    ----------
    symbol             : Trading symbol, e.g. "SPY".
    direction          : LONG or FLAT (never short).
    confidence         : Scaled regime posterior probability [0, 1].
    entry_price        : Suggested entry price (last close).
    stop_loss          : Computed stop price; always < entry_price for LONG.
    take_profit        : Optional profit target; None = held until regime change.
    position_size_pct  : Fraction of portfolio NAV to allocate (0.0 – 0.95).
    leverage           : Gross leverage multiplier (1.0 or 1.25).
    regime_id          : Raw HMM state index.
    regime_name        : Human-readable label, e.g. "BEAR".
    regime_probability : Posterior probability of the regime.
    timestamp          : Bar timestamp this signal is computed for.
    reasoning          : Human-readable explanation of the decision.
    strategy_name      : Name of the strategy class that produced this signal.
    metadata           : Arbitrary diagnostic data (ATR, EMA50, vol_rank, …).
    """

    symbol:             str
    direction:          Direction
    confidence:         float
    entry_price:        float
    stop_loss:          float
    take_profit:        Optional[float]
    position_size_pct:  float           # [0.0, 0.95]
    leverage:           float           # 1.0 or 1.25
    regime_id:          int
    regime_name:        str
    regime_probability: float
    timestamp:          Optional[pd.Timestamp]
    reasoning:          str
    strategy_name:      str
    metadata:           dict = field(default_factory=dict)

    # ── Derived ─────────────────────────────────────────────────────────────
    @property
    def risk_per_share(self) -> float:
        """Price distance to stop.  Always ≥ 0."""
        return max(self.entry_price - self.stop_loss, 0.0)

    @property
    def effective_allocation(self) -> float:
        """position_size_pct × leverage (gross notional fraction)."""
        return self.position_size_pct * self.leverage


# ─────────────────────────────────────────────────────────────────────────────
# AllocationResult (Phase 1 compatibility — used by SignalGenerator)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class AllocationResult:
    """
    Portfolio-level allocation result returned by ``RegimeStrategies``
    (legacy interface used by ``core/signal_generator.py``).
    """

    target_weights:   pd.Series         # symbol → weight (sum ≤ leverage)
    target_leverage:  float
    cash_weight:      float             # 1 − sum(abs(target_weights))
    signals:          list[Signal]      # per-symbol signals that drove the decision
    notes:            str = ""

    # ── Regime metadata (duplicated for convenience) ──────────────────────
    regime_id:        int = -1
    regime_name:      str = "UNKNOWN"
    regime_probability: float = 0.0
    in_uncertainty:   bool = False


# ─────────────────────────────────────────────────────────────────────────────
# Base strategy (ABC)
# ─────────────────────────────────────────────────────────────────────────────

class BaseStrategy(ABC):
    """
    Abstract base class for all volatility-regime strategies.

    Subclasses implement :meth:`generate_signal` which takes per-symbol
    OHLCV bars and a ``RegimeState`` and returns a ``Signal``.

    Parameters
    ----------
    config : dict
        Full settings dict (``strategy`` section).
    """

    strategy_name: str = "BaseStrategy"

    def __init__(self, config: dict) -> None:
        self.config     = config
        self._strat_cfg = config.get("strategy", config)

        self._min_confidence:     float = self._strat_cfg.get("min_confidence",    0.55)
        self._rebalance_threshold: float = self._strat_cfg.get("rebalance_threshold", 0.10)
        self._uncertainty_mult:   float = self._strat_cfg.get("uncertainty_size_mult", 0.50)

    # ── Public API ────────────────────────────────────────────────────────────

    @abstractmethod
    def generate_signal(
        self,
        symbol:       str,
        bars:         pd.DataFrame,
        regime_state: "RegimeState",
    ) -> Optional[Signal]:
        """
        Generate a per-symbol trading signal for the given regime.

        Parameters
        ----------
        symbol       : str
        bars         : pd.DataFrame
            OHLCV data for the symbol (latest bar last).
            Required columns: ``open``, ``high``, ``low``, ``close``,
            ``volume``.  Must have at least 55 rows (EMA50 + ATR(14)
            warm-up — enforced by :meth:`_validate_bars`).
        regime_state : RegimeState
            Current filtered regime from ``HMMEngine``.

        Returns
        -------
        Signal | None
            None if bars are insufficient or price data is invalid.
        """

    # ── Protected helpers ─────────────────────────────────────────────────────

    def _apply_uncertainty(
        self,
        signal:       Signal,
        is_uncertain: bool,
    ) -> Signal:
        """
        When in uncertainty mode, halve position size AND confidence, and
        cap leverage at 1.0×.

        Uncertainty triggers when (see :meth:`_is_uncertain`):
          • regime posterior < ``min_confidence``, OR
          • HMM is flickering (rapid regime oscillation), OR
          • the regime is in transition (candidate not yet confirmed)

        Parameters
        ----------
        signal       : Signal   Fully constructed signal.
        is_uncertain : bool

        Returns
        -------
        Signal   Modified (via ``dataclasses.replace``).
        """
        if not is_uncertain:
            return signal

        return dataclasses.replace(
            signal,
            position_size_pct = signal.position_size_pct * self._uncertainty_mult,
            leverage          = 1.0,
            confidence        = signal.confidence * self._uncertainty_mult,
            reasoning         = signal.reasoning + " [UNCERTAINTY — size halved]",
            metadata          = {**signal.metadata, "uncertainty_mode": True},
        )

    def _is_uncertain(self, regime_state: "RegimeState", is_flickering: bool) -> bool:
        """
        Return True when confidence is below threshold, the regime is
        flickering, or the regime is still in transition (unconfirmed).
        """
        return (
            regime_state.probability < self._min_confidence
            or is_flickering
            or regime_state.in_transition
        )

    @staticmethod
    def _current_price(bars: pd.DataFrame) -> float:
        """Return the most recent close price."""
        return float(bars["close"].iloc[-1])

    @staticmethod
    def _compute_ema(close: pd.Series, span: int) -> float:
        """
        Compute the last value of an EMA with ``span`` periods.

        Parameters
        ----------
        close : pd.Series
        span  : int

        Returns
        -------
        float
        """
        return float(close.ewm(span=span, adjust=False).mean().iloc[-1])

    @staticmethod
    def _compute_atr(
        high:   pd.Series,
        low:    pd.Series,
        close:  pd.Series,
        period: int = 14,
    ) -> float:
        """
        Wilder's ATR — last value.

        Parameters
        ----------
        high, low, close : pd.Series
        period           : int

        Returns
        -------
        float
        """
        prev_close = close.shift(1)
        tr = pd.concat([
            high - low,
            (high - prev_close).abs(),
            (low  - prev_close).abs(),
        ], axis=1).max(axis=1)
        alpha = 1.0 / period
        atr_series = tr.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
        return float(atr_series.iloc[-1])

    @staticmethod
    def _validate_bars(bars: pd.DataFrame, min_bars: int = 55) -> bool:
        """
        Return True if ``bars`` has enough rows and required columns.
        """
        required = {"open", "high", "low", "close", "volume"}
        if not required.issubset(bars.columns):
            return False
        return len(bars) >= min_bars


# ─────────────────────────────────────────────────────────────────────────────
# Strategy 1 — Low Volatility Bull
# ─────────────────────────────────────────────────────────────────────────────

class LowVolBullStrategy(BaseStrategy):
    """
    Full-exposure strategy for the lowest-volatility regime tier.

    Deployed when the market is in its calmest state.  Calm markets trend
    upward the majority of the time so modest leverage compounds returns.

    Parameters
    ----------
    allocation : 95 % of portfolio NAV
    leverage   : 1.25× (gross notional = 118.75 % of NAV)
    stop       : max(price − 3×ATR,  EMA50 − 0.5×ATR)
    take_profit: None  (hold through the regime)
    """

    strategy_name  = "LowVolBull"
    _allocation    = 0.95
    _leverage      = 1.25
    _atr_stop_mult = 3.0
    _ema_stop_mult = 0.5
    _ema_period    = 50

    def generate_signal(
        self,
        symbol:       str,
        bars:         pd.DataFrame,
        regime_state: "RegimeState",
        is_flickering: bool = False,
    ) -> Optional[Signal]:
        """
        Generate a LONG signal at 95 % allocation with 1.25× leverage.

        Stop is the higher (tighter) of:
          • price − 3 × ATR
          • EMA50  − 0.5 × ATR
        """
        if not self._validate_bars(bars):
            logger.warning("%s: insufficient bars for %s (%d)", self.strategy_name, symbol, len(bars))
            return None

        price   = self._current_price(bars)
        atr     = self._compute_atr(bars["high"], bars["low"], bars["close"])
        ema50   = self._compute_ema(bars["close"], self._ema_period)

        if price <= 0 or atr <= 0:
            return None

        stop_atr  = price  - self._atr_stop_mult * atr
        stop_ema  = ema50  - self._ema_stop_mult  * atr
        stop_loss = max(stop_atr, stop_ema)    # tighter stop (higher price)
        # A dip below EMA50 can push the EMA-based stop above the current
        # price — a LONG stop must always sit below entry.
        stop_loss = min(stop_loss, price - 0.5 * atr)

        reasoning = (
            f"{self.strategy_name}: low-vol regime ({regime_state.label.value if hasattr(regime_state.label, 'value') else regime_state.label}). "
            f"Calm markets trend up — full exposure. "
            f"price={price:.2f}  EMA50={ema50:.2f}  ATR={atr:.4f}  "
            f"stop={stop_loss:.2f}  prob={regime_state.probability:.3f}"
        )

        signal = Signal(
            symbol             = symbol,
            direction          = Direction.LONG,
            confidence         = regime_state.probability,
            entry_price        = price,
            stop_loss          = stop_loss,
            take_profit        = None,
            position_size_pct  = self._allocation,
            leverage           = self._leverage,
            regime_id          = regime_state.state_id,
            regime_name        = str(getattr(regime_state.label, "value", regime_state.label)),
            regime_probability = regime_state.probability,
            timestamp          = regime_state.timestamp,
            reasoning          = reasoning,
            strategy_name      = self.strategy_name,
            metadata           = {
                "ema50":       ema50,
                "atr":         atr,
                "stop_atr":    stop_atr,
                "stop_ema":    stop_ema,
                "vol_tier":    "LOW",
                "consecutive": regime_state.consecutive_bars,
            },
        )

        return self._apply_uncertainty(
            signal,
            is_uncertain=self._is_uncertain(regime_state, is_flickering),
        )


# ─────────────────────────────────────────────────────────────────────────────
# Strategy 2 — Mid Volatility Cautious
# ─────────────────────────────────────────────────────────────────────────────

class MidVolCautiousStrategy(BaseStrategy):
    """
    Trend-conditional strategy for the mid-volatility regime tier.

    When price is above EMA50 (trend intact): stay at 95 % allocation.
    When price is below EMA50 (trend broken): reduce to 60 % allocation.
    Leverage is always 1.0×.

    Parameters
    ----------
    allocation  : 95 % (price > EMA50)  /  60 % (price ≤ EMA50)
    leverage    : 1.0×
    stop        : EMA50 − 0.5 × ATR
    take_profit : None
    """

    strategy_name      = "MidVolCautious"
    _alloc_trend_up    = 0.95
    _alloc_trend_down  = 0.60
    _leverage          = 1.0
    _ema_stop_mult     = 0.5
    _ema_period        = 50

    def generate_signal(
        self,
        symbol:        str,
        bars:          pd.DataFrame,
        regime_state:  "RegimeState",
        is_flickering: bool = False,
    ) -> Optional[Signal]:
        """
        Generate a LONG signal; allocation depends on price vs EMA50.

        Stop: EMA50 − 0.5 × ATR.
        """
        if not self._validate_bars(bars):
            logger.warning("%s: insufficient bars for %s", self.strategy_name, symbol)
            return None

        price  = self._current_price(bars)
        atr    = self._compute_atr(bars["high"], bars["low"], bars["close"])
        ema50  = self._compute_ema(bars["close"], self._ema_period)

        if price <= 0 or atr <= 0:
            return None

        trend_up   = price > ema50
        allocation = self._alloc_trend_up if trend_up else self._alloc_trend_down
        stop_loss  = ema50 - self._ema_stop_mult * atr
        # A LONG stop must always sit below entry (price can dip under EMA50)
        stop_loss  = min(stop_loss, price - 0.5 * atr)
        trend_desc = "above EMA50 (trend intact)" if trend_up else "below EMA50 (trend broken)"

        reasoning = (
            f"{self.strategy_name}: mid-vol regime. "
            f"price {trend_desc}. "
            f"alloc={allocation:.0%}  price={price:.2f}  EMA50={ema50:.2f}  "
            f"ATR={atr:.4f}  stop={stop_loss:.2f}  prob={regime_state.probability:.3f}"
        )

        signal = Signal(
            symbol             = symbol,
            direction          = Direction.LONG,
            confidence         = regime_state.probability,
            entry_price        = price,
            stop_loss          = stop_loss,
            take_profit        = None,
            position_size_pct  = allocation,
            leverage           = self._leverage,
            regime_id          = regime_state.state_id,
            regime_name        = str(getattr(regime_state.label, "value", regime_state.label)),
            regime_probability = regime_state.probability,
            timestamp          = regime_state.timestamp,
            reasoning          = reasoning,
            strategy_name      = self.strategy_name,
            metadata           = {
                "ema50":       ema50,
                "atr":         atr,
                "trend_up":    trend_up,
                "vol_tier":    "MID",
                "consecutive": regime_state.consecutive_bars,
            },
        )

        return self._apply_uncertainty(
            signal,
            is_uncertain=self._is_uncertain(regime_state, is_flickering),
        )


# ─────────────────────────────────────────────────────────────────────────────
# Strategy 3 — High Volatility Defensive
# ─────────────────────────────────────────────────────────────────────────────

class HighVolDefensiveStrategy(BaseStrategy):
    """
    Reduced-exposure strategy for the highest-volatility regime tier.

    ALWAYS LONG at 60 % allocation — never short.

    Rationale: staying 60 % invested catches sharp V-rebounds after selloffs.
    The wide EMA50 − 1.0×ATR stop accommodates volatile price swings.

    Parameters
    ----------
    allocation  : 60 %
    leverage    : 1.0×
    stop        : EMA50 − 1.0 × ATR  (wider for volatile conditions)
    take_profit : None
    """

    strategy_name  = "HighVolDefensive"
    _allocation    = 0.60
    _leverage      = 1.0
    _ema_stop_mult = 1.0
    _ema_period    = 50

    def generate_signal(
        self,
        symbol:        str,
        bars:          pd.DataFrame,
        regime_state:  "RegimeState",
        is_flickering: bool = False,
    ) -> Optional[Signal]:
        """
        Generate a LONG signal at 60 % allocation with wide ATR stop.

        Never short — high-vol periods include fast V-shaped recoveries.
        """
        if not self._validate_bars(bars):
            logger.warning("%s: insufficient bars for %s", self.strategy_name, symbol)
            return None

        price  = self._current_price(bars)
        atr    = self._compute_atr(bars["high"], bars["low"], bars["close"])
        ema50  = self._compute_ema(bars["close"], self._ema_period)

        if price <= 0 or atr <= 0:
            return None

        stop_loss = ema50 - self._ema_stop_mult * atr   # wider than MidVol
        # A LONG stop must always sit below entry (price can dip under EMA50)
        stop_loss = min(stop_loss, price - 0.5 * atr)

        reasoning = (
            f"{self.strategy_name}: high-vol regime — reducing to 60 %, staying LONG "
            f"(V-rebounds happen fast). "
            f"price={price:.2f}  EMA50={ema50:.2f}  ATR={atr:.4f}  "
            f"stop={stop_loss:.2f}  prob={regime_state.probability:.3f}"
        )

        signal = Signal(
            symbol             = symbol,
            direction          = Direction.LONG,
            confidence         = regime_state.probability,
            entry_price        = price,
            stop_loss          = stop_loss,
            take_profit        = None,
            position_size_pct  = self._allocation,
            leverage           = self._leverage,
            regime_id          = regime_state.state_id,
            regime_name        = str(getattr(regime_state.label, "value", regime_state.label)),
            regime_probability = regime_state.probability,
            timestamp          = regime_state.timestamp,
            reasoning          = reasoning,
            strategy_name      = self.strategy_name,
            metadata           = {
                "ema50":       ema50,
                "atr":         atr,
                "vol_tier":    "HIGH",
                "consecutive": regime_state.consecutive_bars,
            },
        )

        return self._apply_uncertainty(
            signal,
            is_uncertain=self._is_uncertain(regime_state, is_flickering),
        )


# ─────────────────────────────────────────────────────────────────────────────
# Strategy Orchestrator
# ─────────────────────────────────────────────────────────────────────────────

class StrategyOrchestrator:
    """
    Maps HMM regime IDs to the appropriate strategy class using volatility rank.

    The mapping is built from ``regime_infos`` (list of ``RegimeInfo`` objects
    produced by :meth:`~core.hmm_engine.HMMEngine.fit`) by sorting states
    by ``expected_volatility`` (ascending) and computing a normalised position:

        position = rank / (n_regimes − 1)   # 0.0 = calmest, 1.0 = most volatile
        position ≤ 0.33  →  LowVolBullStrategy
        position ≥ 0.67  →  HighVolDefensiveStrategy
        else             →  MidVolCautiousStrategy

    This classification ignores the return-based label entirely.

    Parameters
    ----------
    config       : dict   Full settings dict.
    regime_infos : list[RegimeInfo]   From ``HMMFitResult.regime_infos``.
    symbols      : list[str]   Trading universe.
    """

    def __init__(
        self,
        config:       dict,
        regime_infos: list["RegimeInfo"],
        symbols:      list[str],
    ) -> None:
        self.config  = config
        self.symbols = symbols

        self._strategy_map:  dict[int, BaseStrategy]  = {}
        self._vol_rank_map:  dict[int, float]          = {}
        self._regime_infos:  list["RegimeInfo"]        = []

        # Instantiate strategy objects (shared across regime IDs)
        self._strategies: dict[str, BaseStrategy] = {
            "low":  LowVolBullStrategy(config),
            "mid":  MidVolCautiousStrategy(config),
            "high": HighVolDefensiveStrategy(config),
        }

        self._rebalance_threshold: float = (
            config.get("strategy", config).get("rebalance_threshold", 0.10)
        )

        self._build_strategy_map(regime_infos)

    # ── Public API ────────────────────────────────────────────────────────────

    def generate_signals(
        self,
        symbols:       list[str],
        bars_by_symbol: dict[str, pd.DataFrame],
        regime_state:  "RegimeState",
        is_flickering: bool = False,
    ) -> list[Signal]:
        """
        Generate one :class:`Signal` per symbol for the current regime.

        Parameters
        ----------
        symbols         : list[str]   Symbols to generate signals for.
        bars_by_symbol  : dict[str, pd.DataFrame]
            OHLCV data keyed by symbol.
        regime_state    : RegimeState
        is_flickering   : bool   From ``HMMEngine.is_flickering()``.

        Returns
        -------
        list[Signal]   One signal per symbol (missing data → skipped).
        """
        strategy = self._strategy_map.get(regime_state.state_id)

        if strategy is None:
            logger.warning(
                "No strategy mapped for regime_id=%d; defaulting to HighVolDefensive.",
                regime_state.state_id,
            )
            strategy = self._strategies["high"]

        signals: list[Signal] = []
        for sym in symbols:
            bars = bars_by_symbol.get(sym)
            if bars is None or bars.empty:
                logger.debug("No bars for symbol %s; skipping.", sym)
                continue
            sig = strategy.generate_signal(sym, bars, regime_state, is_flickering)
            if sig is not None:
                signals.append(sig)

        # DEBUG: this fires once per bar per symbol — in backtests and
        # Monte-Carlo stress runs that is hundreds of thousands of lines,
        # which floods main.log into permanent rollover.  Live regime
        # changes are logged at INFO by main._update_market_regime.
        logger.debug(
            "Orchestrator: regime=%s  strategy=%s  signals=%d  flickering=%s",
            getattr(regime_state.label, "value", regime_state.label),
            strategy.strategy_name,
            len(signals),
            is_flickering,
        )
        return signals

    def get_target_weights(
        self,
        signals:   list[Signal],
        leverage:  Optional[float] = None,
    ) -> pd.Series:
        """
        Convert per-symbol ``Signal`` objects into target weights.

        Weight per symbol = (its OWN position_size_pct / n_long_symbols)
        × its leverage — per-symbol allocation differences (e.g.
        MidVolCautious 95 % above EMA50 vs 60 % below) are preserved
        instead of being flattened to the cross-symbol median.
        FLAT signals receive weight 0.

        Parameters
        ----------
        signals  : list[Signal]
        leverage : float, optional   Override applied to every symbol;
                   defaults to each signal's own leverage.

        Returns
        -------
        pd.Series   symbol → target weight (positive fractions; the sum
                    equals mean(position_size_pct) × leverage when all
                    signals share the same leverage).
        """
        if not signals:
            return pd.Series(dtype=float)

        long_sigs = [s for s in signals if s.direction == Direction.LONG]
        if not long_sigs:
            return pd.Series({s.symbol: 0.0 for s in signals})

        n_long = len(long_sigs)
        weights: dict[str, float] = {}
        for sig in signals:
            if sig.direction != Direction.LONG:
                weights[sig.symbol] = 0.0
                continue
            eff_leverage = leverage if leverage is not None else sig.leverage
            weights[sig.symbol] = (sig.position_size_pct / n_long) * eff_leverage

        return pd.Series(weights)

    def should_rebalance(
        self,
        current_weights: Optional[pd.Series],
        target_weights:  pd.Series,
    ) -> bool:
        """
        Return ``True`` when any symbol's weight deviation exceeds the
        rebalance threshold.

        Parameters
        ----------
        current_weights : pd.Series | None
        target_weights  : pd.Series

        Returns
        -------
        bool
        """
        if current_weights is None or current_weights.empty:
            return True

        # Union of symbols: a position held but ABSENT from the targets
        # (e.g. missing data this bar) still counts as a deviation —
        # otherwise it would never be rebalanced away.
        all_syms = target_weights.index.union(current_weights.index)
        target   = target_weights.reindex(all_syms, fill_value=0.0)
        current  = current_weights.reindex(all_syms, fill_value=0.0)
        max_dev  = (target - current).abs().max()

        logger.debug("Rebalance check: max_deviation=%.4f  threshold=%.4f", max_dev,
                     self._rebalance_threshold)
        return bool(max_dev > self._rebalance_threshold)

    def update_regime_infos(self, regime_infos: list["RegimeInfo"]) -> None:
        """
        Rebuild the strategy map after a HMM retrain.

        Call this every time :meth:`~core.hmm_engine.HMMEngine.fit` is
        called with fresh data (e.g., each walk-forward fold).

        Parameters
        ----------
        regime_infos : list[RegimeInfo]
        """
        self._build_strategy_map(regime_infos)
        logger.info(
            "StrategyOrchestrator: strategy map rebuilt for %d regimes.",
            len(regime_infos),
        )

    def get_strategy_for_regime(self, regime_id: int) -> Optional[BaseStrategy]:
        """
        Return the strategy instance mapped to ``regime_id``.

        Parameters
        ----------
        regime_id : int

        Returns
        -------
        BaseStrategy | None
        """
        return self._strategy_map.get(regime_id)

    def get_vol_rank(self, regime_id: int) -> float:
        """
        Return the normalised volatility rank [0.0, 1.0] for ``regime_id``.

        0.0 = lowest-volatility regime; 1.0 = highest.

        Parameters
        ----------
        regime_id : int

        Returns
        -------
        float
        """
        return self._vol_rank_map.get(regime_id, 0.5)

    def strategy_summary(self) -> dict[int, str]:
        """
        Return a ``{regime_id: strategy_name}`` mapping for dashboard display.

        Returns
        -------
        dict[int, str]
        """
        return {
            rid: strat.strategy_name
            for rid, strat in self._strategy_map.items()
        }

    # ── Private ───────────────────────────────────────────────────────────────

    def _build_strategy_map(self, regime_infos: list["RegimeInfo"]) -> None:
        """
        Sort regimes by expected_volatility and assign a strategy to each.

        Formula
        -------
            position = rank / (n − 1)     (0.0 … 1.0)
            ≤ 0.33 → LowVolBull
            ≥ 0.67 → HighVolDefensive
            else   → MidVolCautious

        Parameters
        ----------
        regime_infos : list[RegimeInfo]
        """
        if not regime_infos:
            logger.warning("StrategyOrchestrator: empty regime_infos — no mapping built.")
            return

        self._regime_infos = regime_infos

        sorted_by_vol = sorted(regime_infos, key=lambda r: r.expected_volatility)
        n = len(sorted_by_vol)

        new_map:  dict[int, BaseStrategy] = {}
        rank_map: dict[int, float]         = {}

        for rank, ri in enumerate(sorted_by_vol):
            position = rank / (n - 1) if n > 1 else 0.5

            if position <= 0.33:
                strategy = self._strategies["low"]
                tier     = "LOW"
            elif position >= 0.67:
                strategy = self._strategies["high"]
                tier     = "HIGH"
            else:
                strategy = self._strategies["mid"]
                tier     = "MID"

            new_map[ri.regime_id]  = strategy
            rank_map[ri.regime_id] = position

            logger.debug(
                "  regime_id=%d  label=%s  vol=%.4f  rank=%.2f  tier=%s  strategy=%s",
                ri.regime_id,
                getattr(ri.regime_name, "value", str(ri.regime_name)),
                ri.expected_volatility,
                position,
                tier,
                strategy.strategy_name,
            )

        self._strategy_map = new_map
        self._vol_rank_map = rank_map

        logger.info(
            "Strategy map: %s",
            {rid: s.strategy_name for rid, s in new_map.items()},
        )


# ─────────────────────────────────────────────────────────────────────────────
# Legacy wrapper — backward-compatible RegimeStrategies
# ─────────────────────────────────────────────────────────────────────────────

class RegimeStrategies:
    """
    Backward-compatible wrapper used by ``core/signal_generator.py``.

    Delegates allocation logic to :class:`StrategyOrchestrator`.

    Parameters
    ----------
    config  : dict
    symbols : list[str]
    """

    def __init__(self, config: dict, symbols: list[str]) -> None:
        self.config  = config
        self.symbols = symbols
        self._orchestrator: Optional[StrategyOrchestrator] = None
        self._strat_cfg = config.get("strategy", config)
        self._rebalance_threshold: float = self._strat_cfg.get("rebalance_threshold", 0.10)
        self._uncertainty_mult:    float = self._strat_cfg.get("uncertainty_size_mult", 0.50)
        self._min_confidence:      float = self._strat_cfg.get("min_confidence", 0.55)

    def initialise(self, regime_infos: list["RegimeInfo"]) -> None:
        """
        Initialise the internal orchestrator after the HMM has been fitted.

        Must be called before :meth:`get_target_allocation`.

        Parameters
        ----------
        regime_infos : list[RegimeInfo]   From ``HMMFitResult``.
        """
        self._orchestrator = StrategyOrchestrator(
            self.config, regime_infos, self.symbols
        )

    def get_target_allocation(
        self,
        regime_state:    "RegimeState",
        bars_by_symbol:  dict[str, pd.DataFrame],
        current_weights: Optional[pd.Series] = None,
        is_flickering:   bool = False,
    ) -> AllocationResult:
        """
        Return target weights and regime metadata for the current regime.

        Parameters
        ----------
        regime_state    : RegimeState
        bars_by_symbol  : dict[str, pd.DataFrame]
        current_weights : pd.Series, optional
        is_flickering   : bool

        Returns
        -------
        AllocationResult
        """
        if self._orchestrator is None:
            raise RuntimeError(
                "RegimeStrategies.initialise(regime_infos) must be called "
                "before get_target_allocation()."
            )

        signals = self._orchestrator.generate_signals(
            self.symbols, bars_by_symbol, regime_state, is_flickering
        )

        if not signals:
            # No valid signals → hold cash
            zero_weights = pd.Series({s: 0.0 for s in self.symbols})
            return AllocationResult(
                target_weights    = zero_weights,
                target_leverage   = 1.0,
                cash_weight       = 1.0,
                signals           = [],
                notes             = "No valid signals — holding cash.",
                regime_id         = regime_state.state_id,
                regime_name       = str(getattr(regime_state.label, "value",
                                              regime_state.label)),
                regime_probability= regime_state.probability,
                in_uncertainty    = regime_state.probability < self._min_confidence,
            )

        target_weights = self._orchestrator.get_target_weights(signals)
        leverage       = float(np.median([s.leverage for s in signals]))
        cash_weight    = max(0.0, 1.0 - float(target_weights.abs().sum()))
        in_uncertainty = any("[UNCERTAINTY" in s.reasoning for s in signals)

        return AllocationResult(
            target_weights    = target_weights,
            target_leverage   = leverage,
            cash_weight       = cash_weight,
            signals           = signals,
            notes             = signals[0].reasoning if signals else "",
            regime_id         = regime_state.state_id,
            regime_name       = str(getattr(regime_state.label, "value",
                                          regime_state.label)),
            regime_probability= regime_state.probability,
            in_uncertainty    = in_uncertainty,
        )

    def should_rebalance(
        self,
        current_weights: pd.Series,
        target_weights:  pd.Series,
    ) -> bool:
        """
        Return True if any weight deviation exceeds ``rebalance_threshold``.
        """
        if self._orchestrator is not None:
            return self._orchestrator.should_rebalance(current_weights, target_weights)
        all_syms = target_weights.index.union(current_weights.index)
        target   = target_weights.reindex(all_syms, fill_value=0.0)
        current  = current_weights.reindex(all_syms, fill_value=0.0)
        return bool((target - current).abs().max() > self._rebalance_threshold)

    def scale_for_uncertainty(
        self,
        weights:   pd.Series,
        posterior: float,
    ) -> pd.Series:
        """
        Reduce weights by ``uncertainty_size_mult`` when posterior < min_confidence.

        Parameters
        ----------
        weights   : pd.Series
        posterior : float

        Returns
        -------
        pd.Series
        """
        if posterior < self._min_confidence:
            logger.info(
                "Uncertainty scaling: posterior=%.3f < %.3f → weights × %.2f",
                posterior, self._min_confidence, self._uncertainty_mult,
            )
            return weights * self._uncertainty_mult
        return weights

    def update_regime_infos(self, regime_infos: list["RegimeInfo"]) -> None:
        """Re-build strategy map after HMM retrain."""
        if self._orchestrator is not None:
            self._orchestrator.update_regime_infos(regime_infos)
        else:
            self.initialise(regime_infos)


# ─────────────────────────────────────────────────────────────────────────────
# Backward-compatible class aliases
# ─────────────────────────────────────────────────────────────────────────────

#: Aliases used by legacy code and external callers.
#: All resolve to one of the three canonical strategy classes.

CrashDefensiveStrategy    = HighVolDefensiveStrategy
BearTrendStrategy         = HighVolDefensiveStrategy
StrongBearStrategy        = HighVolDefensiveStrategy
WeakBearStrategy          = MidVolCautiousStrategy
MeanReversionStrategy     = MidVolCautiousStrategy
NeutralStrategy           = MidVolCautiousStrategy
WeakBullStrategy          = MidVolCautiousStrategy
BullTrendStrategy         = LowVolBullStrategy
StrongBullStrategy        = LowVolBullStrategy
EuphoriaCautiousStrategy  = LowVolBullStrategy    # Euphoria label → low-vol strategy


# ─────────────────────────────────────────────────────────────────────────────
# LABEL_TO_STRATEGY  (fallback mapping — overridden by vol-rank at runtime)
# ─────────────────────────────────────────────────────────────────────────────

def _build_label_strategy_map() -> dict:
    """
    Build the default label → strategy class dict.

    This mapping is used as a fallback when ``regime_infos`` are not yet
    available (e.g., during cold-start or unit tests).  At runtime the
    :class:`StrategyOrchestrator` always derives the mapping from
    volatility rank, not from labels.
    """
    try:
        from core.hmm_engine import RegimeLabel
    except ImportError:
        return {}

    return {
        RegimeLabel.CRASH:        HighVolDefensiveStrategy,
        RegimeLabel.STRONG_BEAR:  HighVolDefensiveStrategy,
        RegimeLabel.WEAK_BEAR:    MidVolCautiousStrategy,
        RegimeLabel.BEAR:         HighVolDefensiveStrategy,
        RegimeLabel.NEUTRAL:      MidVolCautiousStrategy,
        RegimeLabel.WEAK_BULL:    MidVolCautiousStrategy,
        RegimeLabel.BULL:         LowVolBullStrategy,
        RegimeLabel.STRONG_BULL:  LowVolBullStrategy,
        RegimeLabel.EUPHORIA:     LowVolBullStrategy,
        RegimeLabel.UNKNOWN:      MidVolCautiousStrategy,   # conservative default
    }


#: Default label → strategy class mapping (fallback only).
#: The StrategyOrchestrator uses vol-rank, not this dict.
LABEL_TO_STRATEGY: dict = _build_label_strategy_map()


# ─────────────────────────────────────────────────────────────────────────────
# Module-level helper
# ─────────────────────────────────────────────────────────────────────────────

def strategy_for_label(label) -> type:
    """
    Return the strategy CLASS for a given ``RegimeLabel``.

    This is the fallback mapping.  Use :class:`StrategyOrchestrator` for
    production volatility-rank-based assignment.

    Parameters
    ----------
    label : RegimeLabel | str

    Returns
    -------
    type   One of LowVolBullStrategy, MidVolCautiousStrategy,
           HighVolDefensiveStrategy.
    """
    if not LABEL_TO_STRATEGY:
        return MidVolCautiousStrategy
    return LABEL_TO_STRATEGY.get(label, MidVolCautiousStrategy)
