"""
broker/position_tracker.py
==========================
Real-time position state, P&L accounting, and fill event handling.

Responsibilities
----------------
* Maintain an in-memory register of all open positions, extended with
  regime-tracking metadata (entry regime, current regime, holding period).
* Subscribe to fill events via :class:`~broker.alpaca_client.AlpacaClient`
  TradingStream WebSocket and update position state on every fill.
* Reconcile local state with Alpaca's authoritative position list on startup
  and on demand via :meth:`sync` — also called periodically from
  ``TradingBot.run()`` (main.py) as a safety net: measured on 2026-09-09, the
  fill WebSocket subscribed without error but delivered zero fill events for
  hours, so ``sync`` was never invoked again after startup and the bot kept
  re-buying positions it didn't know it already held.
* Update :class:`~core.risk_manager.CircuitBreaker` with current equity on
  every fill and price update.
* Expose :meth:`build_portfolio_state` to assemble a
  :class:`~core.risk_manager.PortfolioState` for each validate_signal call.
* Compute portfolio-level metrics: NAV, gross exposure, leverage, per-position
  weights.

Fill → state update contract
-----------------------------
On every "fill" or "partial_fill" event from TradingStream:
1. Update Position quantity, cost basis, and unrealised P&L.
2. Call CircuitBreaker.update() with the new equity.
3. Call the optional on_fill_callback(fill_data) supplied by the caller.
4. Emit a :class:`TradeEvent` (OPEN / ADD / REDUCE / CLOSE) to the trade-event
   callbacks — this is what drives the Telegram position alerts, and it is the
   only place that knows the pre-fill cost basis needed for realised P&L.
5. Log the fill details at INFO level.
"""

from __future__ import annotations

from timeutils import utcnow

import logging
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional
import datetime

import pandas as pd

from broker.alpaca_client import AlpacaClient
from core.risk_manager import (
    CircuitBreaker,
    CircuitBreakerLevel,
    PortfolioState,
    Position as RMPosition,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Extended Position dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Position:
    """
    Single open position with broker-sourced data plus regime metadata.

    Attributes
    ----------
    symbol          : Trading symbol.
    qty             : Share count (positive = long; we never hold shorts).
    avg_entry_price : Average cost basis per share.
    current_price   : Latest mark-to-market price.
    market_value    : qty × current_price.
    unrealised_pl   : market_value − cost_basis.
    unrealised_pl_pct : unrealised_pl / cost_basis.
    side            : "long" (always; this system is ALWAYS LONG, NEVER SHORT).
    last_updated    : UTC datetime of last price or fill update.
    entry_time      : UTC datetime when the position was first opened.
    stop_price      : Active stop-loss price (may be None for legacy positions).
    regime_at_entry : HMM regime label when the position was opened.
    current_regime  : Latest HMM regime label (updated by PositionTracker).
    holding_bars    : Number of bars held (incremented externally each bar).
    """

    symbol:            str
    qty:               float
    avg_entry_price:   float
    current_price:     float
    market_value:      float
    unrealised_pl:     float
    unrealised_pl_pct: float
    side:              str = "long"
    last_updated:      datetime.datetime = field(default_factory=utcnow)

    # Extended tracking fields
    entry_time:        Optional[datetime.datetime] = None
    stop_price:        Optional[float]             = None
    regime_at_entry:   Optional[str]               = None
    current_regime:    Optional[str]               = None
    holding_bars:      int                          = 0

    @property
    def cost_basis(self) -> float:
        return self.qty * self.avg_entry_price

    @property
    def risk_per_share(self) -> float:
        """Downside distance to stop.  0 if no stop set."""
        if self.stop_price and self.avg_entry_price > self.stop_price:
            return self.avg_entry_price - self.stop_price
        return 0.0

    def update_price(self, new_price: float) -> None:
        """Update mark-to-market fields in place."""
        self.current_price    = new_price
        self.market_value     = self.qty * new_price
        self.unrealised_pl    = self.market_value - self.cost_basis
        self.unrealised_pl_pct = (
            self.unrealised_pl / self.cost_basis
            if self.cost_basis > 0 else 0.0
        )
        self.last_updated     = utcnow()


# ─────────────────────────────────────────────────────────────────────────────
# Trade events
# ─────────────────────────────────────────────────────────────────────────────

# Position lifecycle kinds carried by TradeEvent.kind
TRADE_OPEN   = "OPEN"      # flat → long
TRADE_ADD    = "ADD"       # averaged into an existing long
TRADE_REDUCE = "REDUCE"    # partial sell — some shares remain
TRADE_CLOSE  = "CLOSE"     # last shares sold — position gone


@dataclass
class TradeEvent:
    """
    What a fill did to a position — the notification-level view of a trade.

    Emitted by :meth:`PositionTracker.on_fill` *after* the position book has
    been updated, but computed from the state captured *before* it: only the
    tracker knows the pre-fill average entry price, so realised P&L cannot be
    reconstructed by any downstream consumer.

    Attributes
    ----------
    kind              : OPEN | ADD | REDUCE | CLOSE.
    symbol            : Trading symbol.
    side              : "buy" | "sell" — the side of the fill itself.
    qty               : Shares in THIS fill (incremental, never cumulative).
    price             : Fill price for this increment.
    notional          : qty × price.
    position_qty      : Shares held after the fill (0.0 after a CLOSE).
    avg_entry_price   : Cost basis after a buy; the closed basis after a sell.
    realised_pl       : Realised P&L of this fill (sells only; 0.0 on buys).
    realised_pl_pct   : realised_pl / cost basis of the shares sold.
    realised_pl_today : Session realised P&L after this fill.
    stop_price        : Tracked stop at the time of the event, when known.
    regime_at_entry   : HMM regime label recorded when the position was opened.
    holding_bars      : Bars held at the time of the event.
    holding_seconds   : Wall-clock seconds since entry_time (None if unknown).
    timestamp         : UTC time the event was built.
    order_id          : Broker order this fill belongs to, when there is one.
                        None for an event reconstructed from a sync diff — a
                        broker-side change (a stop-out, a manual close) that no
                        order of ours produced.  Consumers that must not count
                        one order twice key on this; see main._on_trade_event.
    """

    kind:              str
    symbol:            str
    side:              str
    qty:               float
    price:             float
    notional:          float
    position_qty:      float = 0.0
    avg_entry_price:   float = 0.0
    realised_pl:       float = 0.0
    realised_pl_pct:   float = 0.0
    realised_pl_today: float = 0.0
    stop_price:        Optional[float] = None
    regime_at_entry:   Optional[str]   = None
    holding_bars:      int             = 0
    holding_seconds:   Optional[float] = None
    timestamp:         datetime.datetime = field(default_factory=utcnow)
    order_id:          Optional[str]   = None

    @property
    def is_profit(self) -> bool:
        """True when this fill realised money (meaningless on buys)."""
        return self.realised_pl >= 0


def _elapsed_seconds(
    started: Optional[datetime.datetime],
    now:     datetime.datetime,
) -> Optional[float]:
    """
    Seconds between *started* and *now*, or None when *started* is unknown.

    Tolerates a tz-aware ``entry_time`` (positions recovered from a snapshot
    may carry one) against the naive-UTC clock used everywhere else.
    """
    if started is None:
        return None
    try:
        if started.tzinfo is not None:
            started = started.astimezone(datetime.timezone.utc).replace(tzinfo=None)
        return max(0.0, (now - started).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Portfolio metrics
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PortfolioMetrics:
    """Aggregated portfolio-level metrics at a point in time."""

    total_nav:           float
    cash:                float
    gross_long_exposure: float
    gross_short_exposure: float   # always 0.0 — this system is ALWAYS LONG
    net_exposure:        float
    leverage:            float
    unrealised_pl:       float
    realised_pl_today:   float
    positions:           Dict[str, Position]
    weights:             pd.Series          # symbol → weight fraction of NAV
    timestamp:           datetime.datetime = field(default_factory=utcnow)


# ─────────────────────────────────────────────────────────────────────────────
# PositionTracker
# ─────────────────────────────────────────────────────────────────────────────

class PositionTracker:
    """
    Maintains and reconciles open-position state in real time.

    Parameters
    ----------
    client  : AlpacaClient
    config  : dict   Full settings dict.
    """

    def __init__(self, client: AlpacaClient, config: dict) -> None:
        self.client = client
        self.config = config

        self._positions:       Dict[str, Position]    = {}   # symbol → Position
        self._realised_pl_today: float                = 0.0
        self._last_sync:       Optional[datetime.datetime] = None
        # False until the first reconciliation completes.  Before it, an
        # untracked position is simply one this process has not seen yet —
        # only afterwards does it mean a fill went missing.
        self._synced_once:     bool                   = False
        self._cash:            float                  = 0.0
        self._equity:          float                  = 0.0
        self._buying_power:    float                  = 0.0
        self._lock                                    = threading.Lock()

        # Session baseline equity (set from Alpaca account on first sync)
        self._daily_open_equity:  float               = 0.0
        self._weekly_open_equity: float               = 0.0
        self._peak_equity:        float               = 0.0

        # Fill event callbacks
        self._on_fill_callbacks: List[Callable[[dict], None]] = []

        # Trade-event callbacks — called OUTSIDE the lock, one TradeEvent per
        # fill that actually changed a position (see set_trade_event_callback).
        self._trade_event_callbacks: List[Callable[[TradeEvent], None]] = []

        # Per-order fill progress: order_id → (cumulative_qty, cumulative_avg_price).
        # Alpaca's trade-update events report filled_qty/filled_avg_price as
        # CUMULATIVE totals for the order, so position updates must apply only
        # the incremental delta (otherwise partial_fill + fill double-counts).
        self._order_fill_progress: Dict[str, tuple] = {}

    # ──────────────────────────────────────────────────────────────────────────
    # Public API — synchronisation
    # ──────────────────────────────────────────────────────────────────────────

    def sync(self) -> Dict[str, Position]:
        """
        Fetch the authoritative position list from Alpaca and reconcile with
        local state.

        * New positions discovered in Alpaca are added to the local register
          preserving any regime metadata for symbols already tracked.
        * Positions that appear locally but not in Alpaca are removed (closed
          externally or expired).
        * Account cash / equity / buying power are refreshed from the account.

        Returns
        -------
        dict[str, Position]   Updated position register.
        """
        try:
            alpaca_positions = self.client.get_positions()
            account          = self.client.get_account()
        except Exception as exc:
            logger.error("PositionTracker.sync: broker call failed: %s", exc)
            return dict(self._positions)

        with self._lock:
            # Refresh account-level figures
            self._cash         = float(account.get("cash",          0))
            self._equity       = float(account.get("equity",        0))
            self._buying_power = float(account.get("buying_power",  0))

            if self._peak_equity == 0.0:
                self._peak_equity        = self._equity
            if self._daily_open_equity == 0.0:
                self._daily_open_equity  = self._equity
            if self._weekly_open_equity == 0.0:
                self._weekly_open_equity = self._equity
            # The only place the peak is allowed to rise: self._equity here is
            # the broker's own account equity, not a locally derived estimate.
            self._peak_equity = max(self._peak_equity, self._equity)

            new_positions: Dict[str, Position] = {}
            alpaca_symbols = set()

            for raw in alpaca_positions:
                sym = raw["symbol"]
                alpaca_symbols.add(sym)
                parsed = self._parse_alpaca_position(raw)

                # Preserve regime metadata from existing tracking
                existing = self._positions.get(sym)
                if existing:
                    parsed.entry_time      = parsed.entry_time or existing.entry_time
                    parsed.stop_price      = existing.stop_price
                    parsed.regime_at_entry = existing.regime_at_entry
                    parsed.current_regime  = existing.current_regime
                    parsed.holding_bars    = existing.holding_bars
                elif self._synced_once:
                    # Alpaca has a position this tracker didn't know about —
                    # e.g. the fill that opened it was never observed (see the
                    # fill-WebSocket gap in the module docstring). Silently
                    # adopting it is how that kind of gap stays invisible; a
                    # WARNING here is what should have caught it on 2026-09-09
                    # instead of hours of blind re-entries.
                    #
                    # Only from the SECOND sync onward: on the first one the
                    # register is empty by definition, so warning there fired
                    # once per open position on every single restart and buried
                    # the real signal — a position appearing mid-session — in
                    # routine startup noise.
                    logger.warning(
                        "sync: %s is open in Alpaca but wasn't tracked locally — "
                        "a fill was missed; adopting the broker's view (qty=%s)",
                        sym, raw.get("qty"),
                    )

                new_positions[sym] = parsed

            # Warn about positions that disappeared (closed externally)
            for sym in self._positions:
                if sym not in alpaca_symbols:
                    logger.info(
                        "sync: position %s no longer in Alpaca — removed from local state",
                        sym,
                    )

            first_sync       = not self._synced_once
            previous         = self._positions
            self._positions  = new_positions
            self._last_sync  = utcnow()
            self._synced_once = True

        # Differences between two syncs are fills the stream never delivered.
        # Not hypothetical: on 2026-09-11 the TradingStream subscribed cleanly
        # and delivered nothing all session, so 27 fills — a stop-out among
        # them — produced no alert on any surface while sync quietly kept the
        # book correct. Reconstructing them here is what makes a broker-side
        # exit visible to the operator at all.  Skipped on the first sync,
        # where every position is an adoption rather than a fill.
        reconstructed = (
            [] if first_sync else self._reconstruct_trade_events(previous, new_positions)
        )

        if first_sync and self._positions:
            logger.info(
                "PositionTracker.sync: adopted %d existing position(s) at startup: %s",
                len(self._positions), ", ".join(sorted(self._positions)),
            )

        logger.info(
            "PositionTracker.sync: %d positions  equity=%.2f  cash=%.2f",
            len(self._positions), self._equity, self._cash,
        )

        for event in reconstructed:
            self._emit_trade_event(event)

        return dict(self._positions)

    # ──────────────────────────────────────────────────────────────────────────
    # Public API — price updates
    # ──────────────────────────────────────────────────────────────────────────

    def update_prices(self, prices: Dict[str, float]) -> None:
        """
        Apply new market prices to all tracked positions (called intrabar from
        the WebSocket bar feed without hitting the broker REST API).

        Parameters
        ----------
        prices : dict[str, float]   symbol → latest price.
        """
        with self._lock:
            for sym, price in prices.items():
                pos = self._positions.get(sym)
                if pos and price > 0:
                    pos.update_price(price)

            # Recalculate total equity = cash + long market value
            long_mv         = sum(p.market_value for p in self._positions.values())
            self._equity    = self._cash + long_mv
            # _peak_equity is deliberately NOT advanced here.  This equity is
            # an intrabar estimate; the peak is the denominator the HALT_ALL
            # breaker measures against, and max() never walks back, so one bad
            # estimate poisons every drawdown that follows for the rest of the
            # session.  Only broker-confirmed equity may raise it — see sync().

    def update_regime(self, symbol: str, regime_name: str) -> None:
        """
        Update the current_regime field for a tracked position.

        Call this each bar after the HMM emits a new regime state.

        Parameters
        ----------
        symbol      : str
        regime_name : str   HMM regime label (e.g. "BEAR", "BULL").
        """
        with self._lock:
            pos = self._positions.get(symbol)
            if pos:
                pos.current_regime = regime_name

    def increment_holding_bars(self, symbol: Optional[str] = None) -> None:
        """
        Increment the holding_bars counter for one symbol (or all symbols if
        ``symbol`` is None).  Call once per bar for each held position.

        Parameters
        ----------
        symbol : str | None
        """
        with self._lock:
            if symbol:
                pos = self._positions.get(symbol)
                if pos:
                    pos.holding_bars += 1
            else:
                for pos in self._positions.values():
                    pos.holding_bars += 1

    def restore_baselines(
        self,
        daily:  Optional[float] = None,
        weekly: Optional[float] = None,
        peak:   Optional[float] = None,
    ) -> None:
        """
        Adopt equity baselines recovered from a previous run of this session.

        sync() seeds all three from the broker's account equity whenever they
        are still 0.0, which is every process start, so without this a restart
        rebases the denominators the CircuitBreaker is evaluated against —
        silently, because the drawdowns that come out are small and plausible.

        This tracker does not decide *whether* a recovered baseline still
        applies: a daily open from yesterday is not today's, and a number read
        out of a file deserves a sanity check before it reaches a breaker that
        closes positions.  Both judgements belong to the caller
        (``LiveTrader._restore_tracker_baselines``); all that happens here is
        the assignment, under the lock, ignoring anything not positive.

        Parameters
        ----------
        daily  : float | None   NAV at today's open.
        weekly : float | None   NAV at the start of this ISO week.
        peak   : float | None   Highest broker-confirmed NAV of the session.
        """
        with self._lock:
            if daily and daily > 0:
                self._daily_open_equity  = float(daily)
            if weekly and weekly > 0:
                self._weekly_open_equity = float(weekly)
            if peak and peak > 0:
                self._peak_equity        = float(peak)

    def reset_daily_pnl(self) -> None:
        """Reset realised P&L and daily open equity at market open."""
        with self._lock:
            self._realised_pl_today  = 0.0
            self._daily_open_equity  = self._equity

    def reset_weekly_pnl(self) -> None:
        """Reset weekly open equity at the start of each trading week."""
        with self._lock:
            self._weekly_open_equity = self._equity

    # ──────────────────────────────────────────────────────────────────────────
    # Public API — portfolio metrics
    # ──────────────────────────────────────────────────────────────────────────

    def get_metrics(self) -> PortfolioMetrics:
        """
        Compute and return aggregated portfolio metrics using current prices.

        Returns
        -------
        PortfolioMetrics
        """
        with self._lock:
            positions_snapshot = dict(self._positions)
            cash               = self._cash
            equity             = self._equity
            realised_today     = self._realised_pl_today

        total_long  = sum(p.market_value for p in positions_snapshot.values())
        total_unpl  = sum(p.unrealised_pl for p in positions_snapshot.values())
        nav         = equity
        leverage    = total_long / max(nav, 1.0)
        weights_map = {
            sym: p.market_value / max(nav, 1.0)
            for sym, p in positions_snapshot.items()
        }

        return PortfolioMetrics(
            total_nav            = nav,
            cash                 = cash,
            gross_long_exposure  = total_long,
            gross_short_exposure = 0.0,     # ALWAYS LONG, NEVER SHORT
            net_exposure         = total_long,
            leverage             = leverage,
            unrealised_pl        = total_unpl,
            realised_pl_today    = realised_today,
            positions            = positions_snapshot,
            weights              = pd.Series(weights_map, dtype=float),
            timestamp            = utcnow(),
        )

    def get_weights(self) -> pd.Series:
        """
        Compute current weight of each position as a fraction of total NAV.

        Returns
        -------
        pd.Series   symbol → weight.  Empty if no positions.
        """
        return self.get_metrics().weights

    def get_notionals(self) -> Dict[str, float]:
        """
        Return the market value of each open position.

        Returns
        -------
        dict[str, float]   symbol → market value.
        """
        with self._lock:
            return {sym: p.market_value for sym, p in self._positions.items()}

    @property
    def positions(self) -> Dict[str, Position]:
        """
        Current in-memory position register.

        May be stale; call :meth:`sync` to reconcile with Alpaca.
        """
        with self._lock:
            return dict(self._positions)

    @property
    def equity(self) -> float:
        """Latest equity estimate (cash + long market value)."""
        with self._lock:
            return self._equity

    @property
    def cash(self) -> float:
        """Latest cash balance (from last sync or fill)."""
        with self._lock:
            return self._cash

    # ──────────────────────────────────────────────────────────────────────────
    # Public API — CircuitBreaker integration
    # ──────────────────────────────────────────────────────────────────────────

    def build_portfolio_state(
        self,
        circuit_breaker:  CircuitBreaker,
        flicker_rate:     float                     = 0.0,
        daily_trades:     int                        = 0,
        price_history:    Optional[Dict[str, pd.Series]] = None,
        bid_ask_spreads:  Optional[Dict[str, float]] = None,
        regime_name:      Optional[str]              = None,
    ) -> PortfolioState:
        """
        Assemble a :class:`~core.risk_manager.PortfolioState` for each call to
        ``RiskManager.validate_signal()``.

        Parameters
        ----------
        circuit_breaker  : CircuitBreaker
        flicker_rate     : float   HMM flicker events in last flicker_window bars.
        daily_trades     : int     Number of orders placed today.
        price_history    : dict    symbol → pd.Series of daily closes (≥60 bars).
        bid_ask_spreads  : dict    symbol → fractional spread.
        regime_name      : str     Current HMM regime label.

        Returns
        -------
        PortfolioState
        """
        with self._lock:
            equity             = self._equity
            cash               = self._cash
            buying_power       = self._buying_power
            daily_open_equity  = self._daily_open_equity  or equity
            weekly_open_equity = self._weekly_open_equity or equity
            peak_equity        = self._peak_equity        or equity
            positions_snapshot = dict(self._positions)

        # Compute P&L fractions
        daily_pnl          = (equity - daily_open_equity)  / max(daily_open_equity,  1.0)
        weekly_pnl         = (equity - weekly_open_equity) / max(weekly_open_equity, 1.0)
        drawdown_from_peak = (equity - peak_equity)        / max(peak_equity,        1.0)

        # Convert our extended Position objects to RiskManager's Position type
        sector_map = self.config.get("broker", {}).get("sectors", {}) or {}
        rm_positions: Dict[str, RMPosition] = {}
        for sym, pos in positions_snapshot.items():
            rm_positions[sym] = RMPosition(
                symbol        = sym,
                shares        = pos.qty,
                entry_price   = pos.avg_entry_price,
                stop_loss     = pos.stop_price or (pos.avg_entry_price * 0.95),
                current_price = pos.current_price,
                entry_time    = pd.Timestamp(pos.entry_time)
                               if pos.entry_time else pd.Timestamp.now(tz="UTC"),
                sector        = sector_map.get(sym),
            )

        return PortfolioState(
            equity                  = equity,
            cash                    = cash,
            buying_power            = buying_power,
            positions               = rm_positions,
            daily_pnl               = daily_pnl,
            weekly_pnl              = weekly_pnl,
            peak_equity             = peak_equity,
            daily_open_equity       = daily_open_equity,
            weekly_open_equity      = weekly_open_equity,
            drawdown_from_peak      = drawdown_from_peak,
            circuit_breaker_status  = circuit_breaker.level,
            flicker_rate            = flicker_rate,
            daily_trades_count      = daily_trades,
            timestamp               = pd.Timestamp.now(tz="UTC"),
            price_history           = price_history,
            bid_ask_spreads         = bid_ask_spreads,
            regime_name             = regime_name,
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Public API — WebSocket fill subscription
    # ──────────────────────────────────────────────────────────────────────────

    def subscribe_fills(
        self,
        circuit_breaker:   CircuitBreaker,
        on_fill_callback:  Optional[Callable[[dict], None]] = None,
    ) -> None:
        """
        Subscribe to fill/update events via the TradingStream WebSocket.

        For each "fill" or "partial_fill" event:
        * :meth:`on_fill` is called to update local position state.
        * ``circuit_breaker.update()`` is called with a fresh PortfolioState.
        * ``on_fill_callback`` (if provided) is called with the fill dict.

        Parameters
        ----------
        circuit_breaker  : CircuitBreaker
        on_fill_callback : Callable[[dict], None] | None
            Extra callback for callers that want to act on every fill (e.g.
            to propagate fills to :class:`~broker.order_executor.OrderExecutor`).
        """
        if on_fill_callback:
            self._on_fill_callbacks.append(on_fill_callback)

        def _handler(fill_data: dict) -> None:
            event = fill_data.get("event", "")
            if event in ("fill", "partial_fill"):
                self.on_fill(fill_data)
                # Build a minimal PortfolioState and update CircuitBreaker.
                # build_portfolio_state() uses current equity/cash/positions from
                # the tracker; unset context fields default safely to 0/None.
                try:
                    ps = self.build_portfolio_state(circuit_breaker)
                    circuit_breaker.update(ps)
                except Exception as exc:
                    logger.error("subscribe_fills: circuit_breaker.update failed: %s", exc)
            # Always route to external callbacks
            for cb in self._on_fill_callbacks:
                try:
                    cb(fill_data)
                except Exception as exc:
                    logger.error("subscribe_fills callback error: %s", exc)

        self.client.subscribe_trade_updates(_handler)
        logger.info("PositionTracker: subscribed to fill events via TradingStream")

    def set_trade_event_callback(
        self,
        callback: Callable[["TradeEvent"], None],
    ) -> None:
        """
        Register a callable invoked with one :class:`TradeEvent` per fill that
        changed a position (OPEN / ADD / REDUCE / CLOSE).

        Unlike ``on_fill_callback``, this fires *outside* the tracker lock and
        carries realised P&L, so a consumer (the Telegram notifier) can render
        "position closed, +$412 (+2.1%)" without reaching back into the book —
        by then the closed position no longer exists.

        Callbacks are never allowed to break fill processing: exceptions are
        logged and swallowed.
        """
        self._trade_event_callbacks.append(callback)

    def on_fill(self, fill_data: dict) -> None:
        """
        Update position state after a confirmed fill.

        Called by the TradingStream handler (via :meth:`subscribe_fills`)
        or directly by tests / integration code.

        Parameters
        ----------
        fill_data : dict
            Normalised dict from ``AlpacaClient.subscribe_trade_updates``.
            Expected keys: symbol, side, qty, filled_qty, filled_avg_price,
            event, timestamp.
        """
        sym        = fill_data.get("symbol", "")
        side       = fill_data.get("side", "")
        filled_qty = float(fill_data.get("filled_qty") or 0)
        fill_price = float(fill_data.get("filled_avg_price") or 0)
        event      = fill_data.get("event", "")
        order_id   = str(fill_data.get("order_id") or "")

        if not sym or fill_price <= 0 or filled_qty <= 0:
            return

        with self._lock:
            # filled_qty/filled_avg_price are CUMULATIVE per order (Alpaca
            # semantics) — convert to the incremental delta before recording,
            # so a partial_fill followed by the final fill is not double-counted.
            delta_qty   = filled_qty
            delta_price = fill_price
            if order_id:
                prev_qty, prev_avg = self._order_fill_progress.get(order_id, (0.0, 0.0))
                delta_qty = filled_qty - prev_qty
                if delta_qty <= 0:
                    logger.debug(
                        "on_fill: %s order %s cumulative qty %.4f ≤ recorded %.4f "
                        "— duplicate/out-of-order event ignored",
                        sym, order_id, filled_qty, prev_qty,
                    )
                    return
                # Incremental price from the cumulative averages:
                #   inc_cost = cum_qty·cum_avg − prev_qty·prev_avg
                delta_price = (filled_qty * fill_price - prev_qty * prev_avg) / delta_qty
                if delta_price <= 0:
                    delta_price = fill_price
                self._order_fill_progress[order_id] = (filled_qty, fill_price)
                # Bounded memory: drop the oldest half when the map grows large
                if len(self._order_fill_progress) > 512:
                    for k in list(self._order_fill_progress)[:256]:
                        del self._order_fill_progress[k]

            trade_event = self._record_fill(
                sym, delta_qty, delta_price, side, order_id=order_id,
            )

        logger.info(
            "on_fill: %s  %s  qty=%.4f @ %.4f  (cum=%.4f)  event=%s",
            sym, side, delta_qty, delta_price, filled_qty, event,
        )

        # Dispatched outside the lock: a consumer is free to call back into the
        # tracker (e.g. get_metrics for a notification) without deadlocking.
        if trade_event is not None:
            self._emit_trade_event(trade_event)

    def _reconstruct_trade_events(
        self,
        previous: Dict[str, Position],
        current:  Dict[str, Position],
    ) -> List["TradeEvent"]:
        """
        Turn the difference between two syncs into the fills that caused it.

        The fill stream is the fast path; when it goes quiet this is the only
        thing that can tell the operator a position was sold.  Idempotent by
        construction: a fill the stream DID deliver has already moved the
        book, so the next sync finds no difference and emits nothing.

        Prices come from the broker's own fill record where it can be read —
        a stop-out reports the price it actually got, not an estimate — and
        fall back to the last mark otherwise.  Realised P&L is booked into the
        session total exactly as a streamed fill would.
        """
        events: List[TradeEvent] = []
        now = utcnow()

        symbols = set(previous) | set(current)
        for sym in sorted(symbols):
            before = previous.get(sym)
            after  = current.get(sym)
            old_qty = float(before.qty) if before else 0.0
            new_qty = float(after.qty)  if after  else 0.0
            delta   = new_qty - old_qty
            if abs(delta) <= 1e-6:
                continue

            side  = "buy" if delta > 0 else "sell"
            qty   = abs(delta)
            mark  = (after or before).current_price

            # A difference is only a fill if the broker has a fill to show for
            # it.  Without this check a transiently empty position list — an
            # API hiccup, not a trade — would announce every position as
            # closed.  The local book still follows the broker either way;
            # what is gated here is the claim that a trade happened.
            fill  = self._recent_fill(sym, side, qty)
            if fill is None:
                logger.warning(
                    "sync: %s changed by %+.4f shares with no matching %s fill "
                    "at the broker — book updated, no trade reported",
                    sym, delta, side,
                )
                continue

            price = float(fill.get("filled_avg_price") or 0.0) or float(mark or 0.0)
            if price <= 0:
                continue

            if side == "buy":
                kind = TRADE_ADD if before and old_qty > 0 else TRADE_OPEN
                events.append(TradeEvent(
                    kind            = kind,
                    symbol          = sym,
                    side            = side,
                    qty             = qty,
                    price           = price,
                    notional        = qty * price,
                    position_qty    = new_qty,
                    avg_entry_price = float(after.avg_entry_price) if after else price,
                    stop_price      = after.stop_price   if after else None,
                    regime_at_entry = after.regime_at_entry if after else None,
                    holding_bars    = after.holding_bars if after else 0,
                    timestamp       = now,
                ))
                continue

            entry    = float(before.avg_entry_price) if before else price
            basis    = qty * entry
            realised = (price - entry) * qty
            with self._lock:
                self._realised_pl_today += realised
                realised_today = self._realised_pl_today
            events.append(TradeEvent(
                kind              = TRADE_CLOSE if new_qty <= 1e-6 else TRADE_REDUCE,
                symbol            = sym,
                side              = side,
                qty               = qty,
                price             = price,
                notional          = qty * price,
                position_qty      = max(new_qty, 0.0),
                avg_entry_price   = entry,
                realised_pl       = realised,
                realised_pl_pct   = realised / basis if basis > 0 else 0.0,
                realised_pl_today = realised_today,
                stop_price        = before.stop_price if before else None,
                regime_at_entry   = before.regime_at_entry if before else None,
                holding_bars      = before.holding_bars if before else 0,
                holding_seconds   = _elapsed_seconds(before.entry_time, now) if before else None,
                timestamp         = now,
            ))

        if events:
            logger.info(
                "sync: reconstructed %d fill event(s) the stream never "
                "delivered: %s",
                len(events), ", ".join(f"{e.kind} {e.symbol}" for e in events),
            )
        return events

    def _recent_fill(
        self,
        symbol: str,
        side:   str,
        qty:    float,
    ) -> Optional[Dict[str, Any]]:
        """
        The broker's own record of the fill that explains a position change.

        Serves two purposes.  It supplies the real fill price — a stop-out
        fills at the stop, which can sit well below the last mark, and that
        difference is the whole point of the alert.  And it corroborates that
        a trade happened at all: no fill record, no trade reported.

        Prefers a fill matching the observed size, falling back to the most
        recent one on that side (a change can be the sum of several fills).
        Returns None when the lookup fails or finds nothing — deliberately
        conservative, since the alternative is announcing trades that never
        happened.
        """
        try:
            recent = self.client.get_order_history(
                status="closed", limit=20, symbols=[symbol]
            )
        except Exception as exc:
            logger.warning("_recent_fill: lookup failed for %s: %s", symbol, exc)
            return None
        if not isinstance(recent, list):
            return None

        best: Optional[Dict[str, Any]] = None
        for order in recent:
            if not isinstance(order, dict) or order.get("side") != side:
                continue
            filled = float(order.get("filled_qty") or 0.0)
            if filled <= 0:
                continue
            if abs(filled - qty) <= max(1e-6, qty * 0.01):
                return order          # same size: almost certainly this fill
            if best is None:
                best = order          # most recent fill on that side
        return best

    def _emit_trade_event(self, event: "TradeEvent") -> None:
        """Fan a TradeEvent out to the registered callbacks — never raises."""
        for cb in self._trade_event_callbacks:
            try:
                cb(event)
            except Exception as exc:
                logger.error("Trade-event callback error: %s", exc)

    def set_stop_price(self, symbol: str, stop_price: float) -> None:
        """
        Update the tracked stop-loss price for a position.

        Called by :class:`~broker.order_executor.OrderExecutor` after a
        bracket order is submitted or a stop is modified.

        Parameters
        ----------
        symbol     : str
        stop_price : float
        """
        with self._lock:
            pos = self._positions.get(symbol)
            if pos:
                pos.stop_price = stop_price

    def set_regime_at_entry(self, symbol: str, regime_name: str) -> None:
        """
        Record the HMM regime active when a position was opened.

        Parameters
        ----------
        symbol      : str
        regime_name : str
        """
        with self._lock:
            pos = self._positions.get(symbol)
            if pos:
                if pos.regime_at_entry is None:
                    pos.regime_at_entry = regime_name
                pos.current_regime = regime_name

    # ──────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _parse_alpaca_position(self, raw: dict) -> Position:
        """
        Convert a raw Alpaca position dict (from REST API) into a
        :class:`Position` dataclass.

        Parameters
        ----------
        raw : dict   Alpaca REST position dict (from AlpacaClient.get_positions).

        Returns
        -------
        Position
        """
        qty          = float(raw.get("qty",              0))
        entry_price  = float(raw.get("avg_entry_price",  0))
        current_px   = float(raw.get("current_price",    0))
        market_val   = float(raw.get("market_value",     0))
        unpl         = float(raw.get("unrealized_pl",    0))
        cost_basis   = qty * entry_price
        unpl_pct     = (unpl / cost_basis) if cost_basis > 0 else 0.0

        return Position(
            symbol            = str(raw.get("symbol", "")),
            qty               = qty,
            avg_entry_price   = entry_price,
            current_price     = current_px,
            market_value      = market_val,
            unrealised_pl     = unpl,
            unrealised_pl_pct = unpl_pct,
            side              = str(raw.get("side", "long")),
            last_updated      = utcnow(),
            entry_time        = None,   # populated from local state if known
            stop_price        = None,
            regime_at_entry   = None,
            current_regime    = None,
            holding_bars      = 0,
        )

    def _record_fill(
        self,
        symbol:     str,
        qty_filled: float,
        fill_price: float,
        side:       str,
        order_id:   Optional[str] = None,
    ) -> Optional["TradeEvent"]:
        """
        Update position state and realised P&L after a confirmed fill.

        Caller must hold ``self._lock``.

        Parameters
        ----------
        symbol     : str
        qty_filled : float   Absolute filled quantity.
        fill_price : float
        side       : str     "buy" | "sell"
        order_id   : str | None  Broker order this fill belongs to, carried
                     onto the TradeEvent so the daily trade budget can charge
                     once per order instead of once per partial fill.

        Returns
        -------
        TradeEvent | None
            The lifecycle event this fill produced, for the caller to dispatch
            *after* releasing the lock.  ``None`` when the fill changed nothing
            (e.g. a sell for a symbol we do not hold).
        """
        now   = utcnow()
        event: Optional[TradeEvent] = None

        if side == "buy":
            existing = self._positions.get(symbol)
            if existing and existing.qty > 0:
                # Average-in: update cost basis
                total_qty    = existing.qty + qty_filled
                total_cost   = existing.qty * existing.avg_entry_price + qty_filled * fill_price
                new_avg      = total_cost / total_qty if total_qty > 0 else fill_price
                existing.qty            = total_qty
                existing.avg_entry_price = new_avg
                existing.market_value   = total_qty * fill_price
                existing.current_price  = fill_price
                existing.unrealised_pl  = existing.market_value - total_cost
                existing.unrealised_pl_pct = (
                    existing.unrealised_pl / total_cost if total_cost > 0 else 0.0
                )
                existing.last_updated   = now
                event = TradeEvent(
                    kind            = TRADE_ADD,
                    symbol          = symbol,
                    side            = side,
                    qty             = qty_filled,
                    price           = fill_price,
                    notional        = qty_filled * fill_price,
                    position_qty    = existing.qty,
                    avg_entry_price = existing.avg_entry_price,
                    stop_price      = existing.stop_price,
                    regime_at_entry = existing.regime_at_entry,
                    holding_bars    = existing.holding_bars,
                    holding_seconds = _elapsed_seconds(existing.entry_time, now),
                    timestamp       = now,
                    order_id        = order_id,
                )
            else:
                # New position
                market_val = qty_filled * fill_price
                cost       = qty_filled * fill_price
                self._positions[symbol] = Position(
                    symbol            = symbol,
                    qty               = qty_filled,
                    avg_entry_price   = fill_price,
                    current_price     = fill_price,
                    market_value      = market_val,
                    unrealised_pl     = 0.0,
                    unrealised_pl_pct = 0.0,
                    side              = "long",
                    last_updated      = now,
                    entry_time        = now,
                    stop_price        = None,
                    regime_at_entry   = None,
                    current_regime    = None,
                    holding_bars      = 0,
                )
                event = TradeEvent(
                    kind            = TRADE_OPEN,
                    symbol          = symbol,
                    side            = side,
                    qty             = qty_filled,
                    price           = fill_price,
                    notional        = market_val,
                    position_qty    = qty_filled,
                    avg_entry_price = fill_price,
                    holding_seconds = 0.0,
                    timestamp       = now,
                    order_id        = order_id,
                )

        elif side == "sell":
            existing = self._positions.get(symbol)
            if existing and existing.qty > 0:
                sold_qty = min(qty_filled, existing.qty)

                # Realised P&L = (fill_price − avg_entry) × sold shares
                realised = (fill_price - existing.avg_entry_price) * sold_qty
                self._realised_pl_today += realised

                sold_basis   = sold_qty * existing.avg_entry_price
                realised_pct = realised / sold_basis if sold_basis > 0 else 0.0
                # Snapshot the metadata now — a full close deletes the position
                entry_price  = existing.avg_entry_price
                entry_stop   = existing.stop_price
                entry_regime = existing.regime_at_entry
                held_bars    = existing.holding_bars
                held_seconds = _elapsed_seconds(existing.entry_time, now)

                remaining_qty = existing.qty - sold_qty
                if remaining_qty <= 1e-6:
                    # Position fully closed
                    del self._positions[symbol]
                    logger.info(
                        "_record_fill: %s fully closed  realised_today=%.2f",
                        symbol, self._realised_pl_today,
                    )
                    remaining_qty = 0.0
                else:
                    existing.qty          = remaining_qty
                    existing.market_value = remaining_qty * fill_price
                    existing.current_price = fill_price
                    existing.unrealised_pl = existing.market_value - remaining_qty * existing.avg_entry_price
                    existing.unrealised_pl_pct = (
                        existing.unrealised_pl / (remaining_qty * existing.avg_entry_price)
                        if existing.avg_entry_price > 0 else 0.0
                    )
                    existing.last_updated = now

                event = TradeEvent(
                    kind              = TRADE_CLOSE if remaining_qty <= 0 else TRADE_REDUCE,
                    symbol            = symbol,
                    side              = side,
                    qty               = sold_qty,
                    price             = fill_price,
                    notional          = sold_qty * fill_price,
                    position_qty      = remaining_qty,
                    avg_entry_price   = entry_price,
                    realised_pl       = realised,
                    realised_pl_pct   = realised_pct,
                    realised_pl_today = self._realised_pl_today,
                    stop_price        = entry_stop,
                    regime_at_entry   = entry_regime,
                    holding_bars      = held_bars,
                    holding_seconds   = held_seconds,
                    timestamp         = now,
                    order_id          = order_id,
                )

        # A fill moves cash as well as shares.  _cash is otherwise refreshed
        # only by sync(), so between two syncs it sat at the pre-trade figure
        # while long_mv moved with every partial fill — and the estimate below
        # drifted by the full notional of everything traded since.  On
        # 2026-09-14 that read 116k mid-buy and 44k mid-liquidation against a
        # real 97k, latched a peak that never existed, and fired the
        # peak-drawdown breaker on a drawdown that never happened.
        if side in ("buy", "sell"):
            notional = qty_filled * fill_price
            self._cash += -notional if side == "buy" else notional

        # Recalculate running equity estimate
        long_mv      = sum(p.market_value for p in self._positions.values())
        self._equity = self._cash + long_mv

        return event
