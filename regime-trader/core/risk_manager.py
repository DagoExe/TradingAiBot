"""
core/risk_manager.py
====================
Position sizing, leverage enforcement, and drawdown-based circuit breakers.

DESIGN PHILOSOPHY
-----------------
The risk manager operates INDEPENDENTLY of the HMM.
Even if the HMM fails completely, circuit breakers catch drawdowns based on
actual P&L.  This is defense-in-depth: two completely orthogonal systems
protect the portfolio.

The risk manager has ABSOLUTE VETO POWER over any signal.

Architecture
------------
RiskManager.validate_signal(signal, portfolio_state) → RiskDecision

Validation pipeline (in strict order):
  1. Circuit-breaker update →  always runs; may fire forced liquidation
  2. FLAT direction         →  a close: approved, no further checks
  3. Stop-loss presence     →  every position MUST have one
  4. Position sizing        →  (NAV × 1%) / |entry - stop|
  5. Gap-risk cap           →  3× stop gap ≤ 2% portfolio overnight
  6. Leverage rules         →  1.25× only in low-vol, not under stress
  6b. Portfolio-risk cap    →  the book's risk-at-stops ≤ max_portfolio_risk
  6c. Exposure share        →  (risk.exposure_split: equal_share) each planned
                               slot gets cap / slots of the gross exposure
  6d. Trend filter          →  (strategy.trend_filter) below its SMA200 a
                               symbol is scaled down, or may not be added to
  6e. News / event filter   →  (news.*, decided by core/news_filter.py and
                               carried in the signal's metadata) an entry or
                               add is scaled down, or (7c) refused; it never
                               makes an order sell
  7. Reduction test         →  target < value held  →  skip steps 8-13
  8. Daily trade count      →  hard cap from settings.yaml
  9. Halt lock file / circuit-breaker level  →  HALT = rejection
  10. Portfolio limits      →  exposure, single-position, sector, concurrent
  11. Correlation check     →  60-day rolling vs existing positions
  12. Order validation      →  buying power, bid-ask spread, duplicate guard
  13. REDUCE scaling        →  ×0.50 when circuit breaker is in REDUCE mode
  14. Minimum-size guard    →  $100 floor (entries only)

SELLS ARE NEVER GATED ON THE LIMITS THEY REPAIR
-----------------------------------------------
Steps 8-12 and 14 all exist to stop the bot TAKING risk, so they apply only
to orders that add it.  An order whose target sits below the position already
held is a sell, and a sell is how an over-limit portfolio gets back under the
limits — gating it on being under them first is a deadlock.  That deadlock
was real: measured 2026-09-10, the exposure check counted a reduction's
target on top of the position it was shrinking and rejected it 1611 times,
leaving nine positions at 3.4× gross with no way down.  When the portfolio is
above max_exposure each held symbol's target is additionally trimmed to its
pro-rata share of the cap, so the excess is actually sold off instead of
settling just above the ceiling.

Portfolio-level limits (from settings.yaml)
--------------------------------------------
max_exposure         0.80     Total gross market exposure / NAV
max_single_position  0.15     Any single symbol / NAV
max_sector_exposure  0.30     Sector bucket / NAV
max_concurrent       10       Open positions at any time
max_daily_trades     20       New orders per calendar day
max_leverage         1.25     Gross notional / NAV

Circuit breakers (fire on actual P&L, independent of regime)
-------------------------------------------------------------
daily_dd_reduce  2%  → size ×0.50 rest of day
daily_dd_halt    3%  → close ALL, halt rest of day
weekly_dd_reduce 5%  → size ×0.50 rest of week
weekly_dd_halt   7%  → close ALL, halt rest of week
peak_dd_halt    10%  → halt ALL, write trading_halted.lock

Every trigger is logged with:  breaker type, actual DD, equity,
positions closed, HMM regime at time.

Position sizing
---------------
shares = (NAV × max_risk_per_trade) / |entry_price - stop_loss|

Gap-risk overnight cap (3× assumption):
  overnight_shares = (NAV × 0.02) / (3 × |entry_price - stop_loss|)
  final = min(shares, overnight_shares)

Correlation checks
------------------
Uses 60-day rolling price returns for each existing position.
correlation > 0.85  → reject trade            (risk.correlation_reject)
correlation > 0.70  → reduce size ×0.50       (risk.correlation_reduce)

Duplicate guard
---------------
Same (symbol, direction) within 60 seconds → rejected.
"""

from __future__ import annotations

import dataclasses
import datetime
import logging
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Path to the manual-deletion lock file written on peak-DD halt
_HALT_LOCK_FILE = Path("trading_halted.lock")


# ─────────────────────────────────────────────────────────────────────────────
# Enums
# ─────────────────────────────────────────────────────────────────────────────

class CircuitBreakerLevel(str, Enum):
    """
    Escalating circuit-breaker severity levels.

    NONE         Normal operation — no restrictions.
    REDUCE_DAILY   Daily DD > daily_dd_reduce — half-size for rest of day.
    HALT_DAILY     Daily DD > daily_dd_halt   — close all, halt rest of day.
    REDUCE_WEEKLY  Weekly DD > weekly_dd_reduce — half-size for rest of week.
    HALT_WEEKLY    Weekly DD > weekly_dd_halt   — close all, halt rest of week.
    HALT_ALL       Peak DD  > max_dd_from_peak  — full halt + lock file.
    """
    NONE           = "NONE"
    REDUCE_DAILY   = "REDUCE_DAILY"
    HALT_DAILY     = "HALT_DAILY"
    REDUCE_WEEKLY  = "REDUCE_WEEKLY"
    HALT_WEEKLY    = "HALT_WEEKLY"
    HALT_ALL       = "HALT_ALL"


class RejectionReason(str, Enum):
    """Structured reason codes for RiskDecision.rejection_reason."""
    CIRCUIT_BREAKER          = "CIRCUIT_BREAKER"
    DAILY_TRADE_LIMIT        = "DAILY_TRADE_LIMIT"
    NO_STOP_LOSS             = "NO_STOP_LOSS"
    POSITION_TOO_SMALL       = "POSITION_TOO_SMALL"
    INSUFFICIENT_BUYING_POWER = "INSUFFICIENT_BUYING_POWER"
    MAX_EXPOSURE_EXCEEDED    = "MAX_EXPOSURE_EXCEEDED"
    MAX_SINGLE_POSITION      = "MAX_SINGLE_POSITION"
    MAX_SECTOR_EXPOSURE      = "MAX_SECTOR_EXPOSURE"
    MAX_CONCURRENT_POSITIONS = "MAX_CONCURRENT_POSITIONS"
    CORRELATION_TOO_HIGH     = "CORRELATION_TOO_HIGH"
    DUPLICATE_ORDER          = "DUPLICATE_ORDER"
    BID_ASK_TOO_WIDE         = "BID_ASK_TOO_WIDE"
    HALT_LOCK_FILE           = "HALT_LOCK_FILE"
    TREND_FILTER             = "TREND_FILTER"
    NEWS_FILTER              = "NEWS_FILTER"


# ─────────────────────────────────────────────────────────────────────────────
# Data containers
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Position:
    """
    An open position in the live portfolio.

    Attributes
    ----------
    symbol        : Trading symbol.
    shares        : Share count (always ≥ 0 — long only).
    entry_price   : Average cost basis per share.
    stop_loss     : Hard stop price; must be < entry_price for LONG.
    current_price : Latest mark-to-market price.
    entry_time    : Timestamp when the position was opened.
    sector        : GICS sector bucket (e.g. "Technology"); optional.
    """
    symbol:        str
    shares:        float
    entry_price:   float
    stop_loss:     float
    current_price: float
    entry_time:    pd.Timestamp
    sector:        Optional[str] = None

    @property
    def current_value(self) -> float:
        """Mark-to-market value of the position."""
        return self.shares * self.current_price

    @property
    def unrealised_pnl(self) -> float:
        return self.shares * (self.current_price - self.entry_price)

    @property
    def unrealised_pnl_pct(self) -> float:
        if self.entry_price <= 0:
            return 0.0
        return (self.current_price - self.entry_price) / self.entry_price

    @property
    def risk_per_share(self) -> float:
        """Downside distance to stop."""
        return max(self.entry_price - self.stop_loss, 0.0)


#: 60-day return correlation above which a new entry is refused outright
#: (default of ``risk.correlation_reject``).
CORRELATION_REJECT = 0.85

#: 60-day return correlation above which a new entry is taken at half size
#: (default of ``risk.correlation_reduce``).
CORRELATION_REDUCE = 0.70

#: Share of NAV one sector bucket may hold (default of ``risk.max_sector_exposure``).
MAX_SECTOR_EXPOSURE = 0.30


def max_correlation(
    symbol:        str,
    others:        Iterable[str],
    price_history: Dict[str, pd.Series],
) -> Tuple[float, str]:
    """
    Highest absolute 60-day return correlation between ``symbol`` and any of
    ``others`` (itself excluded), with the symbol it was measured against.

    Returns ``(0.0, "")`` when there is too little history (< 20 aligned
    returns) to say.  Shared by the risk check and the session planner, so
    the plan cannot count a position the check will then turn away.
    """
    ph = price_history or {}
    if symbol not in ph or ph[symbol].empty:
        return 0.0, ""
    new_ret = ph[symbol].pct_change().dropna().tail(60)
    if len(new_ret) < 20:
        return 0.0, ""

    best, best_sym = 0.0, ""
    for other in others:
        if other == symbol or other not in ph or ph[other].empty:
            continue
        exist_ret = ph[other].pct_change().dropna().tail(60)
        if len(exist_ret) < 20:
            continue
        aligned = pd.concat([new_ret, exist_ret], axis=1).dropna()
        if len(aligned) < 20:
            continue
        corr = float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))
        if abs(corr) > best:
            best, best_sym = abs(corr), other
    return best, best_sym


def plan_slots(
    wanted:        Iterable[str],
    held:          Iterable[str],
    price_history: Dict[str, pd.Series],
    reject_above:  float = CORRELATION_REJECT,
) -> Tuple[List[str], List[Tuple[str, float, str]]]:
    """
    The positions a session's plan expects to hold.

    ``wanted`` (the symbols with a LONG signal, in the order their orders go
    out) is walked against what is held plus what the plan has already
    admitted; a symbol the correlation check is bound to refuse is left out.
    Returns ``(planned, refused)`` — refused as ``(symbol, corr, other)``.
    Shared by the live session planner and the per-symbol back-test, so the
    heat cap divides its budget by the same count in both.  ``reject_above``
    is the risk manager's own threshold (``RiskManager.correlation_reject``).
    """
    book    = list(held)
    planned: List[str] = []
    refused: List[Tuple[str, float, str]] = []
    for sym in wanted:
        if sym not in book:
            corr, other = max_correlation(sym, book, price_history)
            if corr > reject_above:
                refused.append((sym, corr, other))
                continue
            book.append(sym)
        planned.append(sym)
    return planned, refused


@dataclass
class PortfolioState:
    """
    Snapshot of live portfolio metrics passed to validate_signal().

    This is a DATA OBJECT — the caller is responsible for keeping it current
    before each call to RiskManager.validate_signal().

    Attributes
    ----------
    equity             : Total NAV (cash + market value of all positions).
    cash               : Undeployed cash.
    buying_power       : Alpaca-reported available buying power.
    positions          : dict[symbol → Position].
    daily_pnl          : Fractional P&L since today's open (e.g. -0.025 = -2.5%).
    weekly_pnl         : Fractional P&L since Monday's open.
    peak_equity        : All-time high NAV for the session.
    daily_open_equity  : NAV at today's market open.
    weekly_open_equity : NAV at Monday's market open.
    drawdown_from_peak : (equity - peak_equity) / peak_equity  (≤ 0).
    circuit_breaker_status : Current CircuitBreakerLevel set by CircuitBreaker.
    flicker_rate       : HMM regime flicker events in last flicker_window bars.
    daily_trades_count : Number of trades placed today.
    timestamp          : Current UTC timestamp.
    price_history      : dict[symbol → pd.Series of daily close prices].
                         Required for correlation checks.  60 bars minimum.
    bid_ask_spreads    : dict[symbol → fractional bid-ask spread].
                         E.g. {"SPY": 0.0002}.  Optional.
    regime_name        : Current HMM regime label (for logging).
    planned_slots      : Positions the session's plan intends to hold, fixed
                         for the day.  When set, the portfolio-risk cap
                         divides its budget by at least this many slots.
    """
    equity:                float
    cash:                  float
    buying_power:          float
    positions:             Dict[str, Position]
    daily_pnl:             float
    weekly_pnl:            float
    peak_equity:           float
    daily_open_equity:     float
    weekly_open_equity:    float
    drawdown_from_peak:    float
    circuit_breaker_status: CircuitBreakerLevel
    flicker_rate:          float
    daily_trades_count:    int
    timestamp:             pd.Timestamp
    price_history:         Optional[Dict[str, pd.Series]] = None
    bid_ask_spreads:       Optional[Dict[str, float]]     = None
    regime_name:           Optional[str]                  = None
    planned_slots:         Optional[int]                  = None

    @property
    def n_open_positions(self) -> int:
        """Number of positions with shares > 0."""
        return sum(1 for p in self.positions.values() if p.shares > 0)

    @property
    def gross_exposure(self) -> float:
        """Total notional value of all open positions."""
        return sum(p.current_value for p in self.positions.values() if p.shares > 0)

    @property
    def gross_exposure_pct(self) -> float:
        """Gross exposure as a fraction of equity."""
        return self.gross_exposure / self.equity if self.equity > 0 else 0.0


@dataclass
class RiskDecision:
    """
    Output of RiskManager.validate_signal().

    Attributes
    ----------
    approved          : True if the trade is cleared to proceed.
    modified_signal   : Adjusted Signal (may differ in size/leverage from input).
                        None if approved=False.
    rejection_reason  : Human-readable rejection message; None if approved.
    rejection_code    : Structured reason code; None if approved.
    modifications     : List of adjustments applied (e.g. "Leverage capped at 1.0×").
    risk_metrics      : Dict of diagnostic values for logging/monitoring.
    """
    approved:         bool
    modified_signal:  Optional[object]   # Signal (typed as object to avoid circular import at module level)
    rejection_reason: Optional[str]
    rejection_code:   Optional[RejectionReason]
    modifications:    List[str]
    risk_metrics:     Dict


@dataclass
class CircuitBreakerEvent:
    """
    Immutable record of a circuit-breaker trigger.

    Logged as WARNING and appended to CircuitBreaker._history.
    """
    timestamp:        pd.Timestamp
    breaker_type:     CircuitBreakerLevel
    actual_dd:        float          # Drawdown fraction that triggered the breaker
    equity:           float
    positions_closed: List[str]      # Symbols force-closed (empty for REDUCE)
    hmm_regime:       str            # Regime label at time of trigger
    action_taken:     str            # Human-readable summary of the action


# ─────────────────────────────────────────────────────────────────────────────
# Circuit breaker
# ─────────────────────────────────────────────────────────────────────────────

class CircuitBreaker:
    """
    Stateful drawdown circuit breaker.

    Must be updated after every NAV change via update().
    Daily and weekly counters must be reset via reset_daily() / reset_weekly()
    by the calling code (e.g. at market open / Monday morning).

    Parameters
    ----------
    config : dict   The ``risk`` sub-section of settings.yaml.
    """

    def __init__(self, config: dict) -> None:
        # Thresholds from settings.yaml
        self._daily_reduce   = float(config.get("daily_dd_reduce",   0.02))
        self._daily_halt     = float(config.get("daily_dd_halt",     0.03))
        self._weekly_reduce  = float(config.get("weekly_dd_reduce",  0.05))
        self._weekly_halt    = float(config.get("weekly_dd_halt",    0.07))
        self._peak_halt      = float(config.get("max_dd_from_peak",  0.10))

        self._level: CircuitBreakerLevel = CircuitBreakerLevel.NONE
        self._history: List[CircuitBreakerEvent] = []

        # When the level in force was set, so a daily/weekly reset can tell a
        # breaker left over from a previous session from one that fired during
        # the session it is opening.  See reset_daily().
        self._level_set_at: Optional[pd.Timestamp] = None

        # Highest-severity level reached within the current day / week
        # (so a HALT doesn't downgrade to REDUCE after a partial recovery).
        # _daily_max_level tracks DAILY-scoped levels only (REDUCE/HALT_DAILY);
        # _weekly_max_level tracks WEEKLY-scoped levels only — this way a
        # daily breaker never survives reset_daily() via the weekly ratchet.
        self._daily_max_level:  CircuitBreakerLevel = CircuitBreakerLevel.NONE
        self._weekly_max_level: CircuitBreakerLevel = CircuitBreakerLevel.NONE

        # Persistent liquidation callback — registered once by the live loop
        # so that EVERY update() call (validate_signal, fill handler, main
        # loop) triggers forced liquidation on halt, not only the calls that
        # happen to pass an explicit callback.
        self._force_close_callback = None

    # ── Public API ────────────────────────────────────────────────────────────

    @property
    def level(self) -> CircuitBreakerLevel:
        """Current circuit-breaker level."""
        return self._level

    @property
    def is_halted(self) -> bool:
        """True when no new orders are allowed."""
        return self._level in (
            CircuitBreakerLevel.HALT_DAILY,
            CircuitBreakerLevel.HALT_WEEKLY,
            CircuitBreakerLevel.HALT_ALL,
        )

    @property
    def is_reducing(self) -> bool:
        """True when position sizes must be halved."""
        return self._level in (
            CircuitBreakerLevel.REDUCE_DAILY,
            CircuitBreakerLevel.REDUCE_WEEKLY,
        )

    def check(self, portfolio_state: PortfolioState) -> CircuitBreakerLevel:
        """
        Re-evaluate the circuit-breaker level from portfolio metrics.

        Does NOT write any state — call update() to persist changes.

        Parameters
        ----------
        portfolio_state : PortfolioState

        Returns
        -------
        CircuitBreakerLevel
        """
        # P&L values are SIGNED fractions: negative = loss.  Only losses may
        # trigger a breaker — a +3% day must never be treated like a -3% day.
        daily_dd  = portfolio_state.daily_pnl
        weekly_dd = portfolio_state.weekly_pnl
        peak_dd   = portfolio_state.drawdown_from_peak

        # Peak-DD halt (highest priority — overrides everything)
        if peak_dd <= -self._peak_halt:
            return CircuitBreakerLevel.HALT_ALL

        # Weekly halt
        if weekly_dd <= -self._weekly_halt:
            return CircuitBreakerLevel.HALT_WEEKLY

        # Daily halt
        if daily_dd <= -self._daily_halt:
            return CircuitBreakerLevel.HALT_DAILY

        # Weekly reduce
        if weekly_dd <= -self._weekly_reduce:
            return CircuitBreakerLevel.REDUCE_WEEKLY

        # Daily reduce
        if daily_dd <= -self._daily_reduce:
            return CircuitBreakerLevel.REDUCE_DAILY

        return CircuitBreakerLevel.NONE

    def update(
        self,
        portfolio_state: PortfolioState,
        force_close_callback=None,
    ) -> Optional[CircuitBreakerEvent]:
        """
        Evaluate portfolio metrics and advance the circuit-breaker state.

        If the level escalates, records a CircuitBreakerEvent and logs a WARNING.
        For HALT levels, calls force_close_callback(positions) if provided.
        For HALT_ALL, writes the trading_halted.lock file.

        Parameters
        ----------
        portfolio_state       : PortfolioState
        force_close_callback  : callable(positions: dict) | None
            Called with the positions dict to trigger forced liquidation.

        Returns
        -------
        CircuitBreakerEvent | None   New event if level changed, else None.
        """
        new_level = self.check(portfolio_state)

        # Ratchet up: never downgrade within day/week (re-entry after partial recovery)
        new_level = self._apply_ratchet(new_level)

        if new_level == self._level:
            return None

        # Level changed — record event
        old_level = self._level
        self._level = new_level
        self._level_set_at = portfolio_state.timestamp

        positions_closed: List[str] = []
        action_str = self._describe_action(new_level)

        if self.is_halted:
            positions_closed = list(portfolio_state.positions.keys())
            close_fn = force_close_callback or self._force_close_callback
            if close_fn is not None:
                try:
                    close_fn(portfolio_state.positions)
                except Exception as exc:
                    logger.error("force_close_callback failed: %s", exc)

        if new_level == CircuitBreakerLevel.HALT_ALL:
            self._write_halt_lock_file(portfolio_state)

        event = CircuitBreakerEvent(
            timestamp        = portfolio_state.timestamp,
            breaker_type     = new_level,
            actual_dd        = min(
                portfolio_state.daily_pnl,
                portfolio_state.weekly_pnl,
                portfolio_state.drawdown_from_peak,
            ),
            equity           = portfolio_state.equity,
            positions_closed = positions_closed,
            hmm_regime       = portfolio_state.regime_name or "UNKNOWN",
            action_taken     = action_str,
        )
        self._history.append(event)

        logger.warning(
            "CIRCUIT BREAKER %s → %s | daily_dd=%.2f%% | weekly_dd=%.2f%% "
            "| peak_dd=%.2f%% | equity=%.0f | regime=%s | action=%s",
            old_level.value, new_level.value,
            portfolio_state.daily_pnl  * 100,
            portfolio_state.weekly_pnl * 100,
            portfolio_state.drawdown_from_peak * 100,
            portfolio_state.equity,
            portfolio_state.regime_name or "UNKNOWN",
            action_str,
            extra={
                "breaker_type":     new_level.value,
                "daily_dd":         portfolio_state.daily_pnl,
                "weekly_dd":        portfolio_state.weekly_pnl,
                "peak_dd":          portfolio_state.drawdown_from_peak,
                "equity":           portfolio_state.equity,
                "positions_closed": positions_closed,
                "hmm_regime":       portfolio_state.regime_name or "UNKNOWN",
            },
        )

        # Update daily / weekly max levels — each ratchet tracks only the
        # levels of its own scope, so reset_daily() cannot wipe the weekly
        # ratchet and the weekly ratchet cannot pin a daily breaker.
        if new_level in (CircuitBreakerLevel.REDUCE_DAILY, CircuitBreakerLevel.HALT_DAILY):
            self._daily_max_level = max(
                self._daily_max_level, new_level, key=self._level_severity
            )
        elif new_level in (CircuitBreakerLevel.REDUCE_WEEKLY, CircuitBreakerLevel.HALT_WEEKLY):
            self._weekly_max_level = max(
                self._weekly_max_level, new_level, key=self._level_severity
            )

        return event

    def _session_date(self, session_ts: Optional[pd.Timestamp] = None):
        """Calendar date of the session a reset is opening."""
        ts = session_ts if session_ts is not None else pd.Timestamp.now(tz="UTC")
        return pd.Timestamp(ts).date()

    def _fired_in_an_earlier_session(
        self,
        session_ts: Optional[pd.Timestamp] = None,
    ) -> bool:
        """
        True when the level in force was set on a day before the one this
        reset is opening — the only case in which a reset may clear it.
        """
        if self._level_set_at is None:
            return True
        return pd.Timestamp(self._level_set_at).date() < self._session_date(session_ts)

    def _skip_reset(self, scope: str, session_ts: Optional[pd.Timestamp]) -> None:
        logger.warning(
            "Circuit breaker %s reset SKIPPED — %s fired during the session "
            "being opened (%s), not a leftover from an earlier one; it stands "
            "until the next session.",
            scope, self._level.value, self._session_date(session_ts),
        )

    def reset_daily(self, session_ts: Optional[pd.Timestamp] = None) -> None:
        """
        Reset daily circuit-breaker counters at market open.

        HALT_ALL and HALT_WEEKLY persist across daily resets.

        A breaker that fired *during the session being opened* is not cleared.
        The rollover is driven by the first bar of the new day, which can
        arrive minutes after the breaker fired on that same day's prices: on
        2026-09-14 a HALT_DAILY at 13:32 was wiped by the new-day bar at
        13:33, and the bot resumed buying sixty seconds after liquidating its
        whole book.  Only a reset for a strictly later session may clear it.

        Parameters
        ----------
        session_ts : pd.Timestamp | None
            Timestamp of the session being opened.  Defaults to now.
        """
        self._daily_max_level = CircuitBreakerLevel.NONE
        if self._level not in (CircuitBreakerLevel.REDUCE_DAILY, CircuitBreakerLevel.HALT_DAILY):
            return
        if not self._fired_in_an_earlier_session(session_ts):
            self._skip_reset("daily", session_ts)
            return
        self._level = CircuitBreakerLevel.NONE
        logger.info("Circuit breaker daily reset → NONE")

    def reset_weekly(self, session_ts: Optional[pd.Timestamp] = None) -> None:
        """
        Reset weekly circuit-breaker counters at the start of each trading week.

        HALT_ALL persists — requires manual deletion of the lock file.  As in
        reset_daily(), a breaker that fired during the session being opened
        survives: the weekly rollover runs off the same first-bar-of-the-day
        trigger and cleared the 2026-09-14 halt one second after the daily
        reset had been refused it.

        Parameters
        ----------
        session_ts : pd.Timestamp | None
            Timestamp of the session being opened.  Defaults to now.
        """
        self._daily_max_level  = CircuitBreakerLevel.NONE
        self._weekly_max_level = CircuitBreakerLevel.NONE
        if self._level is CircuitBreakerLevel.HALT_ALL:
            return
        if self._level is CircuitBreakerLevel.NONE:
            return
        if not self._fired_in_an_earlier_session(session_ts):
            self._skip_reset("weekly", session_ts)
            return
        self._level = CircuitBreakerLevel.NONE
        logger.info("Circuit breaker weekly reset → NONE")

    def get_history(self) -> List[CircuitBreakerEvent]:
        """Return immutable copy of circuit-breaker event history."""
        return list(self._history)

    def is_lock_file_present(self) -> bool:
        """Return True if the manual-deletion lock file exists."""
        return _HALT_LOCK_FILE.exists()

    def set_force_close_callback(self, callback) -> None:
        """
        Register a persistent liquidation callback.

        The callback is invoked with the positions dict whenever update()
        escalates to a HALT level — regardless of which call site performed
        the update.  Without this, a halt reached inside validate_signal()
        (which passes no callback) would "consume" the level change and the
        main loop's later update() would see no transition, leaving positions
        open despite the documented "close ALL" behaviour.
        """
        self._force_close_callback = callback

    # ── Private helpers ───────────────────────────────────────────────────────

    def _apply_ratchet(self, new_level: CircuitBreakerLevel) -> CircuitBreakerLevel:
        """
        Prevent downgrading within a trading day / week once a higher
        circuit-breaker level has been reached.

        The floor is the max of the daily and weekly ratchets, so a
        REDUCE_WEEKLY survives reset_daily() + partial recovery until
        reset_weekly() clears it.
        """
        # All-time halt can never be downgraded
        if self._level == CircuitBreakerLevel.HALT_ALL:
            return CircuitBreakerLevel.HALT_ALL
        return max(
            new_level,
            self._daily_max_level,
            self._weekly_max_level,
            key=self._level_severity,
        )

    @staticmethod
    def _level_severity(level: CircuitBreakerLevel) -> int:
        """Map level → integer severity for comparison."""
        _ORDER = {
            CircuitBreakerLevel.NONE:           0,
            CircuitBreakerLevel.REDUCE_DAILY:   1,
            CircuitBreakerLevel.REDUCE_WEEKLY:  2,
            CircuitBreakerLevel.HALT_DAILY:     3,
            CircuitBreakerLevel.HALT_WEEKLY:    4,
            CircuitBreakerLevel.HALT_ALL:       5,
        }
        return _ORDER.get(level, 0)

    @staticmethod
    def _describe_action(level: CircuitBreakerLevel) -> str:
        return {
            CircuitBreakerLevel.NONE:          "No action",
            CircuitBreakerLevel.REDUCE_DAILY:  "Position sizes halved for rest of day",
            CircuitBreakerLevel.HALT_DAILY:    "All positions closed; trading halted rest of day",
            CircuitBreakerLevel.REDUCE_WEEKLY: "Position sizes halved for rest of week",
            CircuitBreakerLevel.HALT_WEEKLY:   "All positions closed; trading halted rest of week",
            CircuitBreakerLevel.HALT_ALL:      "ALL trading halted; lock file written — requires manual deletion",
        }.get(level, "Unknown action")

    def _write_halt_lock_file(self, portfolio_state: PortfolioState) -> None:
        """
        Write trading_halted.lock to the project root.

        The lock file must be manually deleted by the operator before trading
        can resume.  This is intentional — it forces human review.
        """
        try:
            content = (
                f"TRADING HALTED — peak drawdown circuit breaker fired\n"
                f"Timestamp  : {portfolio_state.timestamp}\n"
                f"Peak DD    : {portfolio_state.drawdown_from_peak:.2%}\n"
                f"Equity     : {portfolio_state.equity:.2f}\n"
                f"Regime     : {portfolio_state.regime_name or 'UNKNOWN'}\n"
                f"\nDelete this file to resume trading after manual review.\n"
            )
            _HALT_LOCK_FILE.write_text(content, encoding="utf-8")
            logger.critical(
                "HALT LOCK FILE written: %s  (delete to resume)",
                _HALT_LOCK_FILE.resolve(),
            )
        except OSError as exc:
            logger.error("Failed to write halt lock file: %s", exc)


# ─────────────────────────────────────────────────────────────────────────────
# Risk manager
# ─────────────────────────────────────────────────────────────────────────────

class RiskManager:
    """
    Stateful risk controller — single source of truth for all position-level
    and portfolio-level risk decisions.

    Instantiate once per trading session.  Pass the same instance to every
    call site that handles orders.

    Parameters
    ----------
    config  : dict   Full settings dict (not just the ``risk`` sub-section).
    """

    #: Minimum position value in USD — orders below this threshold are rejected.
    MIN_POSITION_DOLLARS: float = 100.0

    #: Default maximum bid-ask spread fraction before an order is blocked.
    #: Overridable via settings.yaml risk.max_bid_ask_spread — the free IEX
    #: data feed shows thin NBBO quotes with apparent spreads well above the
    #: consolidated tape, so 1% is a more realistic default than 0.5%.
    MAX_BID_ASK_SPREAD: float = 0.01      # 1.0 %

    #: Seconds within which a duplicate (symbol, direction) order is blocked.
    DUPLICATE_WINDOW_SECONDS: int = 60

    #: ATR-multiplier assumption for overnight gap-through risk.
    OVERNIGHT_GAP_MULT: float = 3.0

    #: Portfolio fraction to risk on a single overnight gap.
    OVERNIGHT_GAP_RISK: float = 0.02      # 2 %

    def __init__(self, config: dict) -> None:
        self.config = config
        risk_cfg    = config.get("risk", {})

        # ── Risk thresholds (from settings.yaml) ─────────────────────────────
        self._max_risk_per_trade    = float(risk_cfg.get("max_risk_per_trade",    0.01))
        self._max_portfolio_risk    = float(risk_cfg.get("max_portfolio_risk",    0.025))
        self._max_exposure          = float(risk_cfg.get("max_exposure",          0.80))
        # Per-regime scaling of max_exposure, keyed by the signal's vol tier.
        # Clamped to [0, 1]: a regime may tighten the cap, never lift it above
        # the hard ceiling.  A missing tier means 1.0 (no regime effect).
        mult_cfg = risk_cfg.get("regime_exposure_mult") or {}
        self._regime_exposure_mult: Dict[str, float] = {
            str(tier).lower(): min(1.0, max(0.0, float(m)))
            for tier, m in mult_cfg.items()
        }
        self._max_leverage          = float(risk_cfg.get("max_leverage",          1.25))
        self._max_single_position  = float(risk_cfg.get("max_single_position",   0.15))
        self._max_concurrent        = int(  risk_cfg.get("max_concurrent",        5   ))
        self._max_daily_trades      = int(  risk_cfg.get("max_daily_trades",      20  ))
        self._max_dd_from_peak      = float(risk_cfg.get("max_dd_from_peak",      0.10))
        self._max_bid_ask_spread    = float(risk_cfg.get("max_bid_ask_spread",
                                                         self.MAX_BID_ASK_SPREAD))

        # Smallest entry worth taking.  The class default ($100) suits a normal
        # account; a small one lowers it via risk.min_position_usd.
        if "min_position_usd" in risk_cfg:
            self.MIN_POSITION_DOLLARS = float(risk_cfg["min_position_usd"])

        # Share of NAV one sector bucket (broker.sectors) may hold.
        self._max_sector_exposure   = float(
            risk_cfg.get("max_sector_exposure", MAX_SECTOR_EXPOSURE)
        )

        # 60-day return correlation with a held name: above ``reject`` a new
        # entry is refused, above ``reduce`` it is taken at half size.  On a
        # book of index ETFs both are met almost every day (SPY and QQQ run
        # at 0.93), so a profile that WANTS several of them has to lift these
        # and let the exposure caps do the limiting.
        self._correlation_reject    = float(
            risk_cfg.get("correlation_reject", CORRELATION_REJECT)
        )
        self._correlation_reduce    = float(
            risk_cfg.get("correlation_reduce", CORRELATION_REDUCE)
        )

        # How the gross-exposure cap is shared.  "first_come": each order is
        # checked against what is already held and refused once the cap is
        # full, so the symbols first in line take it all.  "equal_share":
        # every symbol the session plans to hold is capped at cap / slots.
        self._exposure_split = str(risk_cfg.get("exposure_split", "first_come")).lower()
        if self._exposure_split not in ("first_come", "equal_share"):
            raise ValueError(
                "risk.exposure_split must be 'first_come' or 'equal_share', "
                f"got {self._exposure_split!r}"
            )

        # Trend filter on the symbol's own 200-day SMA (strategy.trend_filter).
        trend_cfg = config.get("strategy", {}).get("trend_filter", {}) or {}
        mode = trend_cfg.get("below_sma200", "off")
        self._below_sma200 = "off" if mode in (None, False) else str(mode).lower()   # YAML reads a bare off as False
        if self._below_sma200 not in ("off", "scale", "hold"):
            raise ValueError(
                "strategy.trend_filter.below_sma200 must be 'off', 'scale' or 'hold', "
                f"got {self._below_sma200!r}"
            )
        self._below_sma200_mult = min(1.0, max(0.0, float(trend_cfg.get("below_sma200_mult", 1.0))))

        # Leverage allowed in low-vol regimes
        self._low_vol_leverage      = float(
            config.get("strategy", {}).get("low_vol_leverage", 1.25)
        )
        self._min_confidence        = float(
            config.get("hmm", {}).get("min_confidence", 0.55)
        )
        self._flicker_threshold     = float(
            config.get("hmm", {}).get("flicker_threshold", 4)
        )

        # ── Capital schedule (risk.capital_schedule) ─────────────────────────
        # Lifts the exposure caps while the account is small and lets the lift
        # decay as it grows: m = 1 + (boost − 1) · 0.5^(log g / log halve_every),
        # g = peak equity / base_capital (never below 1).  Driven by the PEAK,
        # not the current NAV: a drawdown must not raise the stake, or the
        # schedule turns into doubling down on a losing streak.  Only the
        # exposure caps move — risk per trade, the book's risk-at-stops and the
        # circuit breaker stay where they are.  Absent or boost 1 → no effect.
        sched = risk_cfg.get("capital_schedule") or {}
        self._sched_base   = float(sched.get("base_capital", 0.0) or 0.0)
        self._sched_boost  = max(1.0, float(sched.get("boost", 1.0)))
        self._sched_halve  = float(sched.get("halve_every", 2.0))
        if self._sched_base > 0 and self._sched_halve <= 1.0:
            raise ValueError(
                "risk.capital_schedule.halve_every must be > 1 (a growth "
                f"factor, e.g. 2.0 = every doubling), got {self._sched_halve}"
            )
        self._base_max_single_position = self._max_single_position
        self._base_max_sector_exposure = self._max_sector_exposure
        self._base_max_exposure        = self._max_exposure
        self._sched_mult = 1.0
        if self._sched_base > 0:
            self._apply_capital_schedule(self._sched_base)

        # ── Circuit breaker ───────────────────────────────────────────────────
        self._circuit_breaker = CircuitBreaker(risk_cfg)

        # ── Internal state ────────────────────────────────────────────────────
        # (symbol, direction_str) → last order timestamp
        self._last_order_times: Dict[Tuple[str, str], pd.Timestamp] = {}
        # Lifetime trade counter (reset externally via reset_daily_counters)
        self._daily_trade_count: int = 0

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def circuit_breaker(self) -> CircuitBreaker:
        """Direct access to the underlying CircuitBreaker."""
        return self._circuit_breaker

    @property
    def circuit_breaker_level(self) -> CircuitBreakerLevel:
        return self._circuit_breaker.level

    @property
    def daily_trade_count(self) -> int:
        return self._daily_trade_count

    @property
    def correlation_reject(self) -> float:
        """Correlation above which an entry is refused — what ``plan_slots`` must use too."""
        return self._correlation_reject

    @property
    def capital_multiplier(self) -> float:
        """Exposure-cap multiplier currently set by ``risk.capital_schedule``."""
        return self._sched_mult

    def capital_schedule_multiplier(self, peak_equity: float) -> float:
        """The schedule's multiplier for ``peak_equity`` (1.0 when disabled)."""
        if self._sched_base <= 0 or self._sched_boost <= 1.0:
            return 1.0
        growth = max(1.0, float(peak_equity or 0.0) / self._sched_base)
        decay  = 0.5 ** (np.log(growth) / np.log(self._sched_halve))
        return 1.0 + (self._sched_boost - 1.0) * float(decay)

    def _apply_capital_schedule(self, peak_equity: float) -> None:
        """Set the exposure caps for ``peak_equity`` from their configured bases."""
        mult = self.capital_schedule_multiplier(peak_equity)
        self._max_single_position = min(1.0, self._base_max_single_position * mult)
        self._max_sector_exposure = min(1.0, self._base_max_sector_exposure * mult)
        # Gross may grow up to the leverage ceiling, never past it (and a base
        # already above that ceiling is left exactly as configured).
        self._max_exposure        = min(max(self._max_leverage, self._base_max_exposure),
                                        self._base_max_exposure * mult)
        if abs(mult - self._sched_mult) >= 0.01:
            logger.info(
                "Capital schedule: peak %.2f → exposure caps ×%.3f "
                "(single %.1f%%, sector %.1f%%, gross %.1f%%)",
                peak_equity, mult, self._max_single_position * 100,
                self._max_sector_exposure * 100, self._max_exposure * 100,
            )
        self._sched_mult = mult

    # ── Main validation gate ──────────────────────────────────────────────────

    def validate_signal(
        self,
        signal: "Signal",
        portfolio_state: PortfolioState,
    ) -> RiskDecision:
        """
        Gate function — the only path from a strategy Signal to a live order.

        The validation steps are applied in strict priority order (see the
        module docstring).  The first failure short-circuits and returns a
        rejected RiskDecision.  Modifications (size reductions, leverage caps)
        are accumulated and applied to a copy of the signal.

        Orders that shed risk — a FLAT close, or a target below the value
        already held — skip the gates that exist to limit risk-TAKING, so a
        position stays sellable even when the portfolio is over its limits,
        out of buying power, or halted.

        Parameters
        ----------
        signal          : Signal   Output of StrategyOrchestrator.
        portfolio_state : PortfolioState   Current live portfolio metrics.

        Returns
        -------
        RiskDecision
        """
        from core.regime_strategies import Direction  # avoid top-level circular import

        modifications: List[str] = []

        # ── Step 1: Circuit-breaker update ────────────────────────────────────
        # Ahead of every gate below, the manual lock file included (which used
        # to short-circuit before it): this call is what feeds current equity
        # to the breaker and fires the forced-liquidation callback, and both
        # must keep happening while trading is otherwise blocked.
        cb_event = self._circuit_breaker.update(portfolio_state)
        cb_level = self._circuit_breaker.level
        if self._sched_base > 0:
            self._apply_capital_schedule(
                max(portfolio_state.peak_equity or 0.0, portfolio_state.equity or 0.0)
            )

        # ── Step 2: FLAT closes a position — always allowed ───────────────────
        # Deliberately ahead of the halt / lock-file gates: those exist to stop
        # the bot TAKING risk.  Refusing an exit while halted is how a position
        # becomes impossible to get out of exactly when getting out is the
        # whole point of the halt.
        if signal.direction == Direction.FLAT:
            return RiskDecision(
                approved         = True,
                modified_signal  = signal,
                rejection_reason = None,
                rejection_code   = None,
                modifications    = ["FLAT direction — position close, no sizing checks"],
                risk_metrics     = {"circuit_breaker_level": cb_level.value},
            )

        # ── Step 3: Stop-loss presence ────────────────────────────────────────
        if signal.stop_loss is None or signal.stop_loss <= 0:
            return self._reject(
                signal,
                RejectionReason.NO_STOP_LOSS,
                "Order refused: no valid stop_loss specified",
            )
        if signal.stop_loss >= signal.entry_price:
            return self._reject(
                signal,
                RejectionReason.NO_STOP_LOSS,
                f"Invalid stop_loss {signal.stop_loss:.4f} ≥ entry {signal.entry_price:.4f}",
            )

        # ── Step 4: Position sizing ───────────────────────────────────────────
        size_pct, size_mods = self._compute_position_size(signal, portfolio_state)
        modifications.extend(size_mods)

        # ── Step 5: Gap-risk overnight cap ────────────────────────────────────
        gap_size_pct, gap_mods = self._apply_gap_risk_cap(signal, portfolio_state, size_pct)
        if gap_mods:
            modifications.extend(gap_mods)
            size_pct = gap_size_pct

        # ── Step 6: Leverage rules ────────────────────────────────────────────
        leverage, lev_mods = self._compute_allowed_leverage(signal, portfolio_state)
        modifications.extend(lev_mods)

        # ── Step 6b: Portfolio-risk cap ───────────────────────────────────────
        # Ahead of the reduction test on purpose: a target the aggregate risk
        # budget cuts below what is already held IS a de-risking order, and
        # should be treated as one rather than refused as an increase.
        heat_size_pct, heat_mods = self._apply_portfolio_heat_cap(
            signal, portfolio_state, size_pct, leverage
        )
        if heat_mods:
            modifications.extend(heat_mods)
            size_pct = heat_size_pct

        # ── Step 6c: Equal share of the exposure cap ─────────────────────────
        share_size_pct, share_mods = self._apply_exposure_share(
            signal, portfolio_state, size_pct, leverage
        )
        if share_mods:
            modifications.extend(share_mods)
            size_pct = share_size_pct

        # ── Step 6d: Trend filter (scale) ────────────────────────────────────
        below_trend = bool((signal.metadata or {}).get("below_sma200", False))
        if below_trend and self._below_sma200 == "scale" and self._below_sma200_mult < 1.0:
            modifications.append(
                f"Below SMA200: size {size_pct:.2%} → {size_pct * self._below_sma200_mult:.2%}"
            )
            size_pct *= self._below_sma200_mult

        # ── Step 6e: News / event filter (scale) ─────────────────────────────
        # The verdict is core/news_filter.py's, written into the metadata by
        # the session planner (live) and the per-symbol back-test alike.
        news        = (signal.metadata or {}).get("news_filter") or {}
        news_action = str(news.get("action", "allow")).lower()
        news_reason = str(news.get("reason", "") or "news / event filter")
        if news_action == "scale":
            size_pct, news_mods = self._apply_news_scale(
                signal, portfolio_state, size_pct, leverage,
                float(news.get("mult", 1.0)), news_reason,
            )
            modifications.extend(news_mods)

        # ── Step 7: Does this order ADD risk, or shed it? ────────────────────
        size_pct, is_reduction, reduce_mods = self._classify_reduction(
            signal, portfolio_state, size_pct, leverage
        )
        modifications.extend(reduce_mods)

        if is_reduction:
            # Every gate from here to step 14 rejects orders for ADDING risk.
            # A target below what is already held is a SELL: running it through
            # those gates is what left this bot at 3.4× gross with nine open
            # positions and no way out — the exposure check counted the sell's
            # target ON TOP of the position it was shrinking, rejected it as
            # MAX_EXPOSURE_EXCEEDED (1611 times), and the position could never
            # come down.  Sells are how exposure gets back under the limits, so
            # they are not gated on being under them.
            modifications.append(
                "Risk-reducing order — entry gates skipped (this order sells)"
            )
        else:
            # ── Step 7b: Trend filter (hold) — no entry, no add ──────────────
            if below_trend and self._below_sma200 == "hold":
                return self._reject(
                    signal,
                    RejectionReason.TREND_FILTER,
                    f"{signal.symbol} is below its 200-day SMA — no new entry or add",
                )

            # ── Step 7c: News / event filter (block) — no entry, no add ──────
            # Below the reduction test on purpose, like every entry gate: an
            # order that sells is never held up by the news.
            if news_action == "block":
                return self._reject(
                    signal,
                    RejectionReason.NEWS_FILTER,
                    f"{signal.symbol}: {news_reason} — no new entry or add this session",
                )

            # ── Step 8: Daily trade count ─────────────────────────────────────
            if portfolio_state.daily_trades_count >= self._max_daily_trades:
                return self._reject(
                    signal,
                    RejectionReason.DAILY_TRADE_LIMIT,
                    f"Daily trade limit reached ({self._max_daily_trades} trades/day)",
                )

            # ── Step 9a: Manual halt lock file ────────────────────────────────
            if self._circuit_breaker.is_lock_file_present():
                return self._reject(
                    signal,
                    RejectionReason.HALT_LOCK_FILE,
                    f"trading_halted.lock file present — delete manually to resume trading",
                )

            # ── Step 9b: Circuit-breaker level ────────────────────────────────
            if self._circuit_breaker.is_halted:
                return self._reject(
                    signal,
                    RejectionReason.CIRCUIT_BREAKER,
                    f"Circuit breaker ACTIVE ({cb_level.value}) — no new orders",
                )

            # ── Step 10: Portfolio limits ──────────────────────────────────────
            port_rejection = self._check_portfolio_limits(
                signal, portfolio_state, size_pct, leverage
            )
            if port_rejection:
                return self._reject(signal, port_rejection[0], port_rejection[1])

            # ── Step 11: Correlation check ─────────────────────────────────────
            corr_rejection, size_pct, corr_mods = self._check_correlation(
                signal, portfolio_state, size_pct
            )
            if corr_rejection:
                return self._reject(signal, corr_rejection[0], corr_rejection[1])
            modifications.extend(corr_mods)

            # ── Step 11b: Did the halving just turn this into a sell? ─────────
            # Step 7 decided entry-or-sell against the pre-halving target, so
            # a target the halving drops below what is already held arrives
            # here still labelled an entry.  Measured 2026-09-21 on AMD: the
            # halving for 0.79 correlation with QQQ cut the target from $1,983
            # to $993 against $1,232 held, and the trim then died in
            # _validate_order on BID_ASK_TOO_WIDE — a sell refused by a check
            # that exists to protect buys.  Relabel it, and skip the one gate
            # left ahead of it.
            #
            # Deliberately narrow: the size is NOT recomputed, so how much a
            # reduction sells is unchanged.  Steps 8-10 still ran against the
            # pre-halving label, so an order that only becomes a sell here can
            # still be stopped by the trade budget, the halt lock or the
            # exposure limits.  Moving the halving ahead of step 7 would close
            # that too, at the cost of halving genuine reductions as well.
            if not is_reduction and corr_mods:
                held       = portfolio_state.positions.get(signal.symbol)
                held_value = (
                    float(held.current_value)
                    if held is not None and held.shares > 0
                    else 0.0
                )
                target_value = size_pct * portfolio_state.equity * leverage
                if 0.0 < held_value and target_value < held_value:
                    is_reduction = True
                    modifications.append(
                        "Correlation halving put the target below the position "
                        "— reclassified as a sell, order validation skipped"
                    )

            # ── Step 12: Order validation (buying power, spread, duplicate) ───
            if not is_reduction:
                order_rejection = self._validate_order(
                    signal, portfolio_state, size_pct, leverage
                )
                if order_rejection:
                    return self._reject(signal, order_rejection[0], order_rejection[1])

        # ── Step 13: REDUCE scaling ───────────────────────────────────────────
        if self._circuit_breaker.is_reducing:
            size_pct *= 0.50
            leverage  = 1.0
            modifications.append(
                f"Size halved + leverage forced 1.0× (circuit breaker {cb_level.value})"
            )

        # ── Step 14: Minimum-size guard ───────────────────────────────────────
        # Entries only.  On a reduction a target under the minimum is not a
        # position too small to open — it is a position to close out entirely,
        # and rejecting it here would strand the last tranche forever.
        position_value = size_pct * portfolio_state.equity
        if not is_reduction and position_value < self.MIN_POSITION_DOLLARS:
            return self._reject(
                signal,
                RejectionReason.POSITION_TOO_SMALL,
                f"Position ${position_value:.2f} < minimum ${self.MIN_POSITION_DOLLARS:.0f}",
            )

        # ── Build modified signal ─────────────────────────────────────────────
        reasoning_suffix = (
            " [RISK: " + "; ".join(modifications) + "]" if modifications else ""
        )
        modified = dataclasses.replace(
            signal,
            position_size_pct = round(size_pct, 6),
            leverage          = round(leverage, 4),
            reasoning         = signal.reasoning + reasoning_suffix,
            metadata          = {
                **signal.metadata,
                "risk_approved":      True,
                "risk_modifications": modifications,
                "cb_level":           cb_level.value,
            },
        )

        # Record order timestamp for duplicate guard
        key = (signal.symbol, str(signal.direction))
        self._last_order_times[key] = portfolio_state.timestamp

        logger.info(
            "RISK APPROVED  symbol=%s  size_pct=%.2f%%  lev=%.2f×  "
            "mods=%d  cb=%s%s",
            signal.symbol, size_pct * 100, leverage,
            len(modifications), cb_level.value,
            "  (REDUCTION)" if is_reduction else "",
            extra={
                "symbol":          signal.symbol,
                "size_pct":        size_pct,
                "leverage":        leverage,
                "modifications":   modifications,
                "cb_level":        cb_level.value,
                "is_reduction":    is_reduction,
            },
        )

        return RiskDecision(
            approved         = True,
            modified_signal  = modified,
            rejection_reason = None,
            rejection_code   = None,
            modifications    = modifications,
            risk_metrics     = {
                "size_pct":          size_pct,
                "leverage":          leverage,
                "position_value":    position_value,
                "cb_level":          cb_level.value,
                "gross_exposure_pct": portfolio_state.gross_exposure_pct,
                "n_open_positions":  portfolio_state.n_open_positions,
                "is_reduction":      is_reduction,
            },
        )

    # ── Daily / weekly resets ─────────────────────────────────────────────────

    def reset_daily_counters(self, timestamp: Optional[pd.Timestamp] = None) -> None:
        """
        Reset all intraday counters.  Call at market open each session.

        Parameters
        ----------
        timestamp : pd.Timestamp | None   Current timestamp for logging.
        """
        self._daily_trade_count = 0
        # Purge duplicate-guard entries older than today
        cutoff = timestamp or pd.Timestamp.now(tz="UTC")
        today_keys = []
        for k, v in self._last_order_times.items():
            if v.date() < cutoff.date():
                today_keys.append(k)
        for k in today_keys:
            del self._last_order_times[k]

        self._circuit_breaker.reset_daily(cutoff)
        logger.info("RiskManager daily counters reset", extra={"timestamp": str(timestamp)})

    def reset_weekly_counters(self, timestamp: Optional[pd.Timestamp] = None) -> None:
        """
        Reset all weekly counters.  Call at Monday market open.

        Parameters
        ----------
        timestamp : pd.Timestamp | None
        """
        self._circuit_breaker.reset_weekly(timestamp)
        logger.info("RiskManager weekly counters reset", extra={"timestamp": str(timestamp)})

    def record_trade(self) -> None:
        """
        Increment the daily trade counter.

        Call after each order is successfully placed (not just validated).
        """
        self._daily_trade_count += 1

    # ── Validate weights (portfolio-level check, no position sizing) ──────────

    def validate_weights(
        self,
        proposed_weights: pd.Series,
        leverage:         float,
        portfolio_state:  PortfolioState,
    ) -> Tuple[bool, str]:
        """
        Verify that a target weight vector satisfies all portfolio-level
        concentration and leverage constraints.

        Parameters
        ----------
        proposed_weights : pd.Series   symbol → weight (pre-leverage).
        leverage         : float       Gross leverage multiplier.
        portfolio_state  : PortfolioState

        Returns
        -------
        (passed: bool, reason: str)   reason is empty string if passed.
        """
        # Leverage cap
        if leverage > self._max_leverage:
            return False, (
                f"Leverage {leverage:.2f}× exceeds max {self._max_leverage:.2f}×"
            )

        # Gross exposure
        gross = float(proposed_weights.sum()) * leverage
        if gross > self._max_exposure:
            return False, (
                f"Gross exposure {gross:.2%} exceeds max {self._max_exposure:.2%}"
            )

        # Single-position cap
        for sym, w in proposed_weights.items():
            if w * leverage > self._max_single_position:
                return False, (
                    f"{sym}: weight {w * leverage:.2%} exceeds "
                    f"max single position {self._max_single_position:.2%}"
                )

        # Max concurrent
        n_nonzero = int((proposed_weights > 0).sum())
        if n_nonzero > self._max_concurrent:
            return False, (
                f"{n_nonzero} positions exceeds max concurrent {self._max_concurrent}"
            )

        return True, ""

    # ── Private — position sizing ─────────────────────────────────────────────

    def _compute_position_size(
        self,
        signal:          "Signal",
        portfolio_state: PortfolioState,
    ) -> Tuple[float, List[str]]:
        """
        Compute the risk-based position size fraction.

        Formula::

            shares = (equity × max_risk_per_trade) / |entry - stop|
            size_pct = shares × entry / equity
                     = max_risk_per_trade × entry / |entry - stop|

        Then cap:
          1. At signal.position_size_pct  (strategy / regime max)
          2. At max_single_position       (portfolio hard cap, 15%)

        Returns
        -------
        (size_pct: float, modifications: List[str])
        """
        modifications: List[str] = []
        entry = signal.entry_price
        stop  = signal.stop_loss
        risk_distance = abs(entry - stop)

        if risk_distance < 1e-8:
            # Degenerate stop (stop ≈ entry): the 1% rule is undefined.
            # Force size 0 so the order dies at the minimum-size guard
            # instead of silently taking the full strategy size.
            # (Unreachable via validate_signal — step 4 rejects stop ≥ entry —
            # but direct callers must not bypass the risk rule.)
            return 0.0, ["Degenerate stop distance — size forced to 0"]

        # Risk-based size
        risk_size_pct = (self._max_risk_per_trade * entry) / risk_distance

        # Cap at strategy regime max
        if risk_size_pct > signal.position_size_pct:
            risk_size_pct = signal.position_size_pct
            modifications.append(
                f"Size capped at regime max {signal.position_size_pct:.2%}"
            )

        # Cap at portfolio hard max (15%)
        if risk_size_pct > self._max_single_position:
            risk_size_pct = self._max_single_position
            modifications.append(
                f"Size capped at portfolio max {self._max_single_position:.2%}"
            )

        return risk_size_pct, modifications

    def _apply_gap_risk_cap(
        self,
        signal:          "Signal",
        portfolio_state: PortfolioState,
        size_pct:        float,
    ) -> Tuple[float, List[str]]:
        """
        Overnight gap-risk cap.

        Assumes the worst-case overnight gap gaps through the stop at
        OVERNIGHT_GAP_MULT (3×) the stop distance.  Caps the position so
        that a 3× stop gap causes at most OVERNIGHT_GAP_RISK (2%) portfolio loss.

        gap_size_pct = (OVERNIGHT_GAP_RISK × entry)
                       / (OVERNIGHT_GAP_MULT × |entry - stop|)

        Returns
        -------
        (capped_size_pct: float, modifications: List[str])
        """
        entry         = signal.entry_price
        risk_distance = abs(entry - signal.stop_loss)
        if risk_distance < 1e-8:
            return size_pct, []

        gap_size_pct = (
            self.OVERNIGHT_GAP_RISK * entry
        ) / (self.OVERNIGHT_GAP_MULT * risk_distance)

        if gap_size_pct < size_pct:
            return gap_size_pct, [
                f"Gap-risk cap: size {size_pct:.2%} → {gap_size_pct:.2%} "
                f"(3× stop-gap ≤ {self.OVERNIGHT_GAP_RISK:.0%} portfolio)"
            ]
        return size_pct, []

    # ── Private — leverage rules ──────────────────────────────────────────────

    def _compute_allowed_leverage(
        self,
        signal:          "Signal",
        portfolio_state: PortfolioState,
    ) -> Tuple[float, List[str]]:
        """
        Determine the maximum allowed leverage for this signal.

        Rules (applied in priority order — first match wins):
          1. HALT_ALL / any circuit breaker → 1.0×
          2. Circuit breaker REDUCE → 1.0×
          3. Regime uncertainty (probability < min_confidence) → 1.0×
          4. High flicker rate → 1.0×
          5. ≥ 3 open positions → 1.0×
          6. Not a low-vol regime strategy → 1.0×
          7. Low-vol regime → min(signal.leverage, 1.25×)
          8. Default → 1.0×

        Returns
        -------
        (leverage: float, modifications: List[str])
        """
        modifications: List[str] = []
        requested     = signal.leverage

        # Rule 1: any circuit breaker active
        if self._circuit_breaker.level != CircuitBreakerLevel.NONE:
            if requested > 1.0:
                modifications.append(
                    f"Leverage forced 1.0× (circuit breaker {self._circuit_breaker.level.value})"
                )
            return 1.0, modifications

        # Rule 2 (same as 1 — captured above)

        # Rule 3: regime uncertainty
        if signal.regime_probability < self._min_confidence:
            if requested > 1.0:
                modifications.append(
                    f"Leverage forced 1.0× (low confidence {signal.regime_probability:.2%} "
                    f"< {self._min_confidence:.0%})"
                )
            return 1.0, modifications

        # Rule 4: high flicker rate
        if portfolio_state.flicker_rate > self._flicker_threshold:
            if requested > 1.0:
                modifications.append(
                    f"Leverage forced 1.0× (flicker_rate {portfolio_state.flicker_rate:.1f} "
                    f"> threshold {self._flicker_threshold:.0f})"
                )
            return 1.0, modifications

        # Rule 5: ≥ 3 open positions
        if portfolio_state.n_open_positions >= 3:
            if requested > 1.0:
                modifications.append(
                    f"Leverage forced 1.0× ({portfolio_state.n_open_positions} open positions ≥ 3)"
                )
            return 1.0, modifications

        # Rule 6 / 7: only LowVolBullStrategy signals may request > 1.0×
        if requested > 1.0:
            if "LowVol" not in signal.strategy_name and "low" not in signal.strategy_name.lower():
                modifications.append(
                    f"Leverage forced 1.0× (strategy '{signal.strategy_name}' "
                    f"is not low-vol qualified)"
                )
                return 1.0, modifications
            # Cap at hard max
            allowed = min(requested, self._low_vol_leverage, self._max_leverage)
            if allowed < requested:
                modifications.append(
                    f"Leverage capped at {allowed:.2f}× (hard max {self._max_leverage:.2f}×)"
                )
            return allowed, modifications

        return min(requested, 1.0), modifications

    # ── Private — portfolio limits ────────────────────────────────────────────

    def portfolio_heat(
        self,
        portfolio_state: PortfolioState,
        exclude:         Optional[str] = None,
    ) -> float:
        """
        Dollars the open book loses if every stop is hit from here.

        The measure the per-trade 1% rule never looks at: it sizes each trade
        on its own, so N trades risk N%.  A position whose trailing stop has
        ratcheted above the current price contributes 0, not a negative —
        locked-in profit is not a risk budget to spend elsewhere.

        Parameters
        ----------
        portfolio_state : PortfolioState
        exclude         : str | None
            Symbol whose contribution to leave out — used when sizing an
            order for a symbol already held, whose existing risk the new
            target replaces rather than adds to.
        """
        heat = 0.0
        for sym, pos in portfolio_state.positions.items():
            if sym == exclude or pos.shares <= 0:
                continue
            if pos.stop_loss and pos.stop_loss > 0:
                heat += max(pos.current_price - pos.stop_loss, 0.0) * pos.shares
            else:
                # No stop is unbounded risk; charge it one full trade budget
                # rather than zero, which would read as "free".
                heat += self._max_risk_per_trade * portfolio_state.equity
        return heat

    def _apply_portfolio_heat_cap(
        self,
        signal:          "Signal",
        portfolio_state: PortfolioState,
        size_pct:        float,
        leverage:        float,
    ) -> Tuple[float, List[str]]:
        """
        Cap the order so the WHOLE book's risk-at-stops stays under budget.

        ``max_risk_per_trade`` limits each trade in isolation, which is why
        raising max_concurrent to 10 doubled the tail: ten positions each
        risking 1% risk 10% together, and a correlated gap through all the
        stops would blow past ``daily_dd_halt`` and have the circuit breaker
        liquidate whatever the stops left.  ``max_portfolio_risk`` is the
        aggregate ceiling, deliberately set below the daily halt so a
        complete stop-out cannot trigger a forced liquidation on top.

        Each symbol gets a fixed SHARE of the budget — ``budget / slots``,
        where slots counts the open positions plus this one if it is not yet
        among them — rather than whatever the others have left unused.  The
        residual reading oscillates: measured 2026-09-11, five positions were
        trimmed on one bar, the freed budget made every symbol look
        under-risked on the next, and AAPL bought back 16 of the 14 shares it
        had just sold, five minutes apart.  A fixed share has no such
        feedback: trimming a position does not license re-adding to it.

        The share only bites once the book is crowded — at 2.5% over 1% per
        trade, from the third position on — so small books still size purely
        on the per-trade rule.  Orders are scaled down, not refused: one with
        no room left shrinks until the minimum-size guard turns it away.
        Trims are unaffected; they only ever release risk.

        Returns
        -------
        (capped_size_pct, modifications)
        """
        equity = portfolio_state.equity
        entry  = signal.entry_price
        stop   = signal.stop_loss
        if equity <= 0 or entry <= 0 or not stop or stop >= entry:
            return size_pct, []
        if self._max_portfolio_risk <= 0:
            return size_pct, []

        stop_fraction = (entry - stop) / entry          # loss per $ of notional
        budget        = self._max_portfolio_risk * equity
        candidate     = size_pct * leverage * equity * stop_fraction

        held    = portfolio_state.positions.get(signal.symbol)
        slots   = portfolio_state.n_open_positions
        if held is None or held.shares <= 0:
            slots += 1                     # this order would open a new one
        # With a session plan the share is fixed for the day: positions
        # filling one after another must not shrink the ones already in.
        # Never fewer slots than are actually held, so the book as a whole
        # stays inside the budget even if it holds more than was planned.
        if portfolio_state.planned_slots:
            slots = max(slots, portfolio_state.planned_slots)
        allowed = budget / max(slots, 1)

        if candidate <= allowed:
            return size_pct, []

        capped = allowed / (leverage * equity * stop_fraction)
        return capped, [
            f"Portfolio-risk cap: size {size_pct:.2%} → {capped:.2%} "
            f"(${allowed:,.0f} is this position's share of the ${budget:,.0f} "
            f"risk budget across {slots} slots)"
        ]

    def _apply_exposure_share(
        self,
        signal:          "Signal",
        portfolio_state: PortfolioState,
        size_pct:        float,
        leverage:        float,
    ) -> Tuple[float, List[str]]:
        """
        ``risk.exposure_split: equal_share`` — cap this symbol at its share
        of the regime's gross-exposure cap: ``exposure_cap / planned_slots``.

        Under ``first_come`` (the default) the cap is enforced by refusing
        the order that would overflow it, so which symbols get held depends
        on the order the orders go out: with 15 % positions and a 48 % cap,
        the first three take it all, every session.  An equal share makes
        the book the same whatever that order — and makes it the book the
        per-symbol back-test can reproduce.  Needs the session plan
        (``planned_slots``); without one it does nothing.
        """
        if self._exposure_split != "equal_share" or not portfolio_state.planned_slots:
            return size_pct, []
        if leverage <= 0:
            return size_pct, []
        share = self.exposure_cap(signal) / portfolio_state.planned_slots
        if size_pct * leverage <= share:
            return size_pct, []
        capped = share / leverage
        return capped, [
            f"Exposure share: size {size_pct:.2%} → {capped:.2%} "
            f"(1/{portfolio_state.planned_slots} of the {self.exposure_cap(signal):.0%} cap)"
        ]

    @staticmethod
    def _apply_news_scale(
        signal:          "Signal",
        portfolio_state: PortfolioState,
        size_pct:        float,
        leverage:        float,
        mult:            float,
        reason:          str,
    ) -> Tuple[float, List[str]]:
        """
        ``news.action: scale`` — take an entry or an add at ``mult`` of its size.

        The filter may shrink what is BOUGHT, never make the order sell: on
        a position already held the scaled target is not allowed below what
        is held (unless the unscaled target already was — that is a
        reduction the sizing asked for, and it is left exactly as it is).
        """
        mult = min(1.0, max(0.0, mult))
        if mult >= 1.0 or size_pct <= 0:
            return size_pct, []
        equity = portfolio_state.equity
        held   = portfolio_state.positions.get(signal.symbol)
        held_value = float(held.current_value) if held is not None and held.shares > 0 else 0.0
        floor  = (
            min(size_pct, held_value / (equity * leverage))
            if equity > 0 and leverage > 0 else 0.0
        )
        scaled = max(size_pct * mult, floor)
        if scaled >= size_pct:
            return size_pct, []
        return scaled, [f"News filter: size {size_pct:.2%} → {scaled:.2%} ({reason})"]

    def _classify_reduction(
        self,
        signal:          "Signal",
        portfolio_state: PortfolioState,
        size_pct:        float,
        leverage:        float = 1.0,
    ) -> Tuple[float, bool, List[str]]:
        """
        Decide whether this order sheds risk rather than adding it, and trim
        its target when the portfolio is above the gross-exposure cap.

        An order is a REDUCTION when the symbol is already held and the target
        notional (size × leverage × equity) sits below the position's current
        market value: the executor turns that delta into a sell.  Reductions
        skip the entry gates in :meth:`validate_signal` — see the comment
        there for why.

        The over-cap trim exists because per-symbol targets alone never bring
        a bloated portfolio back under the limit: nine positions each sized at
        the 15 % single-position cap is 135 % gross, comfortably above the
        80 % ceiling, and every one of those targets is individually legal.
        Trimming each held symbol to its pro-rata share of the cap makes the
        portfolio converge to the ceiling instead of parking above it.  It can
        only ever lower a target, never raise one.

        Returns
        -------
        (size_pct, is_reduction, modifications)
        """
        mods: List[str] = []
        equity = portfolio_state.equity
        if equity <= 0 or leverage <= 0:
            return size_pct, False, mods

        held       = portfolio_state.positions.get(signal.symbol)
        held_value = (
            float(held.current_value)
            if held is not None and held.shares > 0
            else 0.0
        )
        if held_value <= 0:
            return size_pct, False, mods      # opening from flat — never a sell

        target_value = size_pct * equity * leverage

        exposure_cap = self.exposure_cap(signal)
        cap_value    = exposure_cap * equity
        if portfolio_state.gross_exposure > cap_value:
            n_open     = max(portfolio_state.n_open_positions, 1)
            fair_share = cap_value / n_open
            if target_value > fair_share:
                target_value = fair_share
                size_pct     = fair_share / (equity * leverage)
                mods.append(
                    f"Portfolio at {portfolio_state.gross_exposure / equity:.0%} gross "
                    f"(cap {exposure_cap:.0%}) — target trimmed to the "
                    f"${fair_share:,.0f} pro-rata share so the excess is sold down"
                )

        return size_pct, target_value < held_value, mods

    def _check_portfolio_limits(
        self,
        signal:          "Signal",
        portfolio_state: PortfolioState,
        size_pct:        float,
        leverage:        float = 1.0,
    ) -> Optional[Tuple[RejectionReason, str]]:
        """
        Check all portfolio-level concentration limits.

        Checks:
          • Max concurrent positions
          • Max single-position weight (pre-leverage size)
          • Max total gross exposure (after adding the new position's
            NOTIONAL — size × leverage — consistent with the market value
            the position will actually carry)
          • Max sector exposure (if sector metadata available)

        Returns
        -------
        (RejectionReason, message) if a limit is violated, else None.
        """
        equity       = portfolio_state.equity
        # Existing positions are measured at market value, which already
        # embeds their leverage — the new position must be measured the
        # same way or 1.25× entries under-count gross exposure.
        new_value    = size_pct * equity * leverage
        existing_pos = portfolio_state.positions

        # Max concurrent
        currently_open = portfolio_state.n_open_positions
        adding_new     = signal.symbol not in existing_pos or \
                         existing_pos[signal.symbol].shares == 0
        if adding_new and currently_open >= self._max_concurrent:
            return (
                RejectionReason.MAX_CONCURRENT_POSITIONS,
                f"Max concurrent positions {self._max_concurrent} already reached "
                f"({currently_open} open)",
            )

        # Max single position
        if size_pct > self._max_single_position:
            return (
                RejectionReason.MAX_SINGLE_POSITION,
                f"{signal.symbol}: size {size_pct:.2%} exceeds max single position "
                f"{self._max_single_position:.2%}",
            )

        # Max gross exposure (current − what this symbol already holds + new).
        # The subtraction is what makes this a DELTA: `new_value` is a target,
        # not an increment, so adding it on top of a position already open in
        # the same symbol double-counts that position and reports an exposure
        # the order would never actually produce.
        held_value = (
            existing_pos[signal.symbol].current_value
            if signal.symbol in existing_pos else 0.0
        )
        new_gross_pct = (portfolio_state.gross_exposure - held_value + new_value) / equity
        exposure_cap = self.exposure_cap(signal)
        if new_gross_pct > exposure_cap:
            return (
                RejectionReason.MAX_EXPOSURE_EXCEEDED,
                f"Adding {signal.symbol} would bring gross exposure to "
                f"{new_gross_pct:.2%} (max {exposure_cap:.2%})",
            )

        # Sector exposure
        sector = signal.metadata.get("sector") or (
            existing_pos[signal.symbol].sector
            if signal.symbol in existing_pos else None
        )
        if sector:
            sector_value = sum(
                p.current_value
                for p in existing_pos.values()
                if p.sector == sector and p.shares > 0
            )
            # Exclude the symbol itself to avoid double counting
            if signal.symbol in existing_pos:
                sector_value -= existing_pos[signal.symbol].current_value
            sector_value += new_value

            sector_pct = sector_value / equity
            if sector_pct > self._max_sector_exposure:
                return (
                    RejectionReason.MAX_SECTOR_EXPOSURE,
                    f"Sector '{sector}' exposure {sector_pct:.2%} would exceed "
                    f"max {self._max_sector_exposure:.2%}",
                )

        return None

    # ── Private — correlation check ───────────────────────────────────────────

    def _check_correlation(
        self,
        signal:          "Signal",
        portfolio_state: PortfolioState,
        size_pct:        float,
    ) -> Tuple[Optional[Tuple[RejectionReason, str]], float, List[str]]:
        """
        60-day rolling correlation check against all existing positions.

        Thresholds (``risk.correlation_reject`` / ``risk.correlation_reduce``):
          correlation > 0.85  → reject
          correlation > 0.70  → reduce size ×0.50

        Returns
        -------
        (rejection_or_None, final_size_pct, modifications)
        """
        modifications: List[str] = []

        if portfolio_state.price_history is None:
            return None, size_pct, modifications

        new_sym  = signal.symbol
        ph       = portfolio_state.price_history

        if new_sym not in ph or ph[new_sym].empty:
            return None, size_pct, modifications

        held = [s for s, pos in portfolio_state.positions.items() if pos.shares > 0]
        max_corr, max_corr_sym = max_correlation(new_sym, held, ph)

        if max_corr > self._correlation_reject:
            return (
                (
                    RejectionReason.CORRELATION_TOO_HIGH,
                    f"{new_sym} correlation {max_corr:.2f} with {max_corr_sym} "
                    f"exceeds {self._correlation_reject:.2f} threshold — trade rejected",
                ),
                size_pct,
                [],
            )

        if max_corr > self._correlation_reduce:
            old_size = size_pct
            size_pct *= 0.50
            modifications.append(
                f"Size halved {old_size:.2%} → {size_pct:.2%} "
                f"(correlation {max_corr:.2f} > {self._correlation_reduce:.2f} "
                f"with {max_corr_sym})"
            )

        return None, size_pct, modifications

    # ── Private — order validation ────────────────────────────────────────────

    def _validate_order(
        self,
        signal:          "Signal",
        portfolio_state: PortfolioState,
        size_pct:        float,
        leverage:        float,
    ) -> Optional[Tuple[RejectionReason, str]]:
        """
        Final order-level checks before approval.

        Checks:
          1. Sufficient buying power for what the order BUYS: the target
             minus what is already held.  Measured against the whole target,
             an add to a held position was refused whenever the cash left
             was smaller than the position itself — never on a margin
             account at 80% gross, always on a cash account close to
             fully invested.
          2. Bid-ask spread ≤ 0.5% (if spread data available).
          3. Duplicate guard: same (symbol, direction) within 60 seconds.

        Returns
        -------
        (RejectionReason, message) if any check fails, else None.
        """
        equity    = portfolio_state.equity
        held      = portfolio_state.positions.get(signal.symbol)
        held_val  = (
            float(held.current_value) if held is not None and held.shares > 0 else 0.0
        )
        order_val = max(0.0, size_pct * equity * leverage - held_val)

        # 1. Buying power
        if order_val > portfolio_state.buying_power * 1.01:   # 1% tolerance
            return (
                RejectionReason.INSUFFICIENT_BUYING_POWER,
                f"Order value ${order_val:.0f} exceeds buying power "
                f"${portfolio_state.buying_power:.0f}",
            )

        # 2. Bid-ask spread
        if portfolio_state.bid_ask_spreads:
            spread = portfolio_state.bid_ask_spreads.get(signal.symbol, 0.0)
            if spread > self._max_bid_ask_spread:
                return (
                    RejectionReason.BID_ASK_TOO_WIDE,
                    f"{signal.symbol} bid-ask spread {spread:.3%} > "
                    f"max {self._max_bid_ask_spread:.3%}",
                )

        # 3. Duplicate guard
        key = (signal.symbol, str(signal.direction))
        last_ts = self._last_order_times.get(key)
        if last_ts is not None:
            try:
                delta = (portfolio_state.timestamp - last_ts).total_seconds()
                if delta < self.DUPLICATE_WINDOW_SECONDS:
                    return (
                        RejectionReason.DUPLICATE_ORDER,
                        f"Duplicate order blocked: {signal.symbol} {signal.direction} "
                        f"already submitted {delta:.0f}s ago "
                        f"(window: {self.DUPLICATE_WINDOW_SECONDS}s)",
                    )
            except (TypeError, AttributeError):
                pass   # timestamps not comparable — let it through

        return None

    # ── Private — helpers ─────────────────────────────────────────────────────

    @staticmethod
    def _reject(
        signal:          "Signal",
        reason_code:     RejectionReason,
        reason_msg:      str,
    ) -> RiskDecision:
        """
        Build a standardised rejected RiskDecision and log a WARNING.

        Parameters
        ----------
        signal      : Signal
        reason_code : RejectionReason
        reason_msg  : str

        Returns
        -------
        RiskDecision(approved=False, …)
        """
        logger.warning(
            "RISK REJECTED  symbol=%s  code=%s  reason=%s",
            signal.symbol, reason_code.value, reason_msg,
            extra={
                "symbol":      signal.symbol,
                "reason_code": reason_code.value,
                "reason":      reason_msg,
                "direction":   str(signal.direction),
                "strategy":    signal.strategy_name,
            },
        )
        return RiskDecision(
            approved         = False,
            modified_signal  = None,
            rejection_reason = reason_msg,
            rejection_code   = reason_code,
            modifications    = [],
            risk_metrics     = {
                "reason_code": reason_code.value,
                "symbol":      signal.symbol,
            },
        )

    # ── Convenience: compute position size for external callers ───────────────

    @property
    def leverage_ceiling(self) -> float:
        """Highest leverage any signal may get: min(low_vol_leverage, max_leverage)."""
        return min(self._low_vol_leverage, self._max_leverage)

    def exposure_cap(self, signal: "Signal") -> float:
        """
        Gross-exposure ceiling (fraction of NAV) for the regime behind ``signal``.

        ``max_exposure`` scaled by ``risk.regime_exposure_mult`` for the
        signal's vol tier (LOW / MID / HIGH).  The per-signal size limits
        alone cannot differentiate regimes: every strategy's target sits well
        above the 15 % single-position cap, so the gross cap is the one limit
        that can make a volatile regime hold less than a calm one.
        """
        metadata = getattr(signal, "metadata", None) or {}
        tier     = str(metadata.get("vol_tier", "")).lower()
        return self._max_exposure * self._regime_exposure_mult.get(tier, 1.0)

    def compute_risk_capped_size(self, signal: "Signal") -> float:
        """
        Deterministic per-signal size fraction, exactly as the live pipeline
        computes it in validate_signal() steps 5-6:

          1. 1%-risk sizing:      max_risk_per_trade × entry / |entry − stop|
          2. capped at the strategy/regime max (signal.position_size_pct)
          3. capped at max_single_position (15%)
          4. capped by the overnight gap-risk rule (2% / 3× stop gap)

        Used by the backtester so simulated allocations match what the live
        RiskManager would actually approve.  Portfolio-level checks (exposure,
        concurrency, correlation) are NOT applied here.

        Returns
        -------
        float   Size as a fraction of NAV (pre-leverage).
        """
        size_pct, _ = self._compute_position_size(signal, None)
        size_pct, _ = self._apply_gap_risk_cap(signal, None, size_pct)
        return size_pct

    def compute_shares(
        self,
        entry_price:  float,
        stop_price:   float,
        equity:       float,
        risk_fraction: Optional[float] = None,
    ) -> float:
        """
        Public helper — compute share count from risk parameters.

        shares = (equity × risk_fraction) / |entry_price - stop_price|

        Parameters
        ----------
        entry_price   : float
        stop_price    : float   Hard stop (must be < entry_price for long).
        equity        : float   Portfolio NAV.
        risk_fraction : float | None   Defaults to max_risk_per_trade (1%).

        Returns
        -------
        float   Share count (unrounded; caller should apply int() as needed).
        """
        frac          = risk_fraction if risk_fraction is not None else self._max_risk_per_trade
        risk_distance = abs(entry_price - stop_price)
        if risk_distance < 1e-8 or entry_price <= 0:
            return 0.0
        return (equity * frac) / risk_distance

    def gross_exposure(self, positions: Dict[str, Position]) -> float:
        """Compute total gross notional value from a positions dict."""
        return sum(p.current_value for p in positions.values() if p.shares > 0)


# ─────────────────────────────────────────────────────────────────────────────
# Convenience factory
# ─────────────────────────────────────────────────────────────────────────────

def build_portfolio_state(
    equity:             float,
    cash:               float,
    buying_power:       float,
    positions:          Dict[str, Position],
    peak_equity:        float,
    daily_open_equity:  float,
    weekly_open_equity: float,
    circuit_breaker:    CircuitBreaker,
    flicker_rate:       float       = 0.0,
    daily_trades_count: int         = 0,
    timestamp:          Optional[pd.Timestamp] = None,
    price_history:      Optional[Dict[str, pd.Series]] = None,
    bid_ask_spreads:    Optional[Dict[str, float]]     = None,
    regime_name:        Optional[str]                  = None,
) -> PortfolioState:
    """
    Build a PortfolioState, computing derived drawdown metrics automatically.

    Parameters
    ----------
    equity             : Total NAV (cash + open positions).
    cash               : Undeployed cash balance.
    buying_power       : Alpaca-reported buying power.
    positions          : Open positions dict.
    peak_equity        : All-time high NAV.
    daily_open_equity  : NAV at today's market open.
    weekly_open_equity : NAV at Monday's market open.
    circuit_breaker    : The active CircuitBreaker instance.
    flicker_rate       : HMM regime-change rate in last flicker_window bars.
    daily_trades_count : Orders placed today.
    timestamp          : Current timestamp (defaults to utcnow).
    price_history      : 60-day price series per symbol (for correlation).
    bid_ask_spreads    : Current bid-ask spread per symbol.
    regime_name        : Current HMM regime label string.

    Returns
    -------
    PortfolioState
    """
    ts = timestamp or pd.Timestamp.now(tz="UTC")

    daily_pnl  = (equity - daily_open_equity)  / daily_open_equity  if daily_open_equity  > 0 else 0.0
    weekly_pnl = (equity - weekly_open_equity) / weekly_open_equity if weekly_open_equity > 0 else 0.0
    peak_dd    = (equity - peak_equity)         / peak_equity         if peak_equity         > 0 else 0.0

    # Build a temporary partial PortfolioState to evaluate CB level
    partial = PortfolioState(
        equity                 = equity,
        cash                   = cash,
        buying_power           = buying_power,
        positions              = positions,
        daily_pnl              = daily_pnl,
        weekly_pnl             = weekly_pnl,
        peak_equity            = peak_equity,
        daily_open_equity      = daily_open_equity,
        weekly_open_equity     = weekly_open_equity,
        drawdown_from_peak     = peak_dd,
        circuit_breaker_status = CircuitBreakerLevel.NONE,   # placeholder
        flicker_rate           = flicker_rate,
        daily_trades_count     = daily_trades_count,
        timestamp              = ts,
        price_history          = price_history,
        bid_ask_spreads        = bid_ask_spreads,
        regime_name            = regime_name,
    )
    cb_level = circuit_breaker.check(partial)
    partial.circuit_breaker_status = cb_level
    return partial
