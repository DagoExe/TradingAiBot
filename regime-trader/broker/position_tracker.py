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
  and on demand via :meth:`sync`.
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
4. Log the fill details at INFO level.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional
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
    last_updated:      datetime.datetime = field(default_factory=datetime.datetime.utcnow)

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
        self.last_updated     = datetime.datetime.utcnow()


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
    timestamp:           datetime.datetime = field(default_factory=datetime.datetime.utcnow)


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

                new_positions[sym] = parsed

            # Warn about positions that disappeared (closed externally)
            for sym in self._positions:
                if sym not in alpaca_symbols:
                    logger.info(
                        "sync: position %s no longer in Alpaca — removed from local state",
                        sym,
                    )

            self._positions  = new_positions
            self._last_sync  = datetime.datetime.utcnow()

        logger.info(
            "PositionTracker.sync: %d positions  equity=%.2f  cash=%.2f",
            len(self._positions), self._equity, self._cash,
        )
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
            self._peak_equity = max(self._peak_equity, self._equity)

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
            timestamp            = datetime.datetime.utcnow(),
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
                               if pos.entry_time else pd.Timestamp.utcnow(),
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
            timestamp               = pd.Timestamp.utcnow(),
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

            self._record_fill(sym, delta_qty, delta_price, side)

        logger.info(
            "on_fill: %s  %s  qty=%.4f @ %.4f  (cum=%.4f)  event=%s",
            sym, side, delta_qty, delta_price, filled_qty, event,
        )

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
            last_updated      = datetime.datetime.utcnow(),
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
    ) -> None:
        """
        Update position state and realised P&L after a confirmed fill.

        Caller must hold ``self._lock``.

        Parameters
        ----------
        symbol     : str
        qty_filled : float   Absolute filled quantity.
        fill_price : float
        side       : str     "buy" | "sell"
        """
        now = datetime.datetime.utcnow()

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

        elif side == "sell":
            existing = self._positions.get(symbol)
            if existing and existing.qty > 0:
                sold_qty = min(qty_filled, existing.qty)

                # Realised P&L = (fill_price − avg_entry) × sold shares
                realised = (fill_price - existing.avg_entry_price) * sold_qty
                self._realised_pl_today += realised

                remaining_qty = existing.qty - sold_qty
                if remaining_qty <= 1e-6:
                    # Position fully closed
                    del self._positions[symbol]
                    logger.info(
                        "_record_fill: %s fully closed  realised_today=%.2f",
                        symbol, self._realised_pl_today,
                    )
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

        # Recalculate running equity estimate
        long_mv      = sum(p.market_value for p in self._positions.values())
        self._equity = self._cash + long_mv
