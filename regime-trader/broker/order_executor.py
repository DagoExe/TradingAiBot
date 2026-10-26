"""
broker/order_executor.py
========================
Order placement, modification, and cancellation logic.

Responsibilities
----------------
* Translate a :class:`~core.regime_strategies.Signal` into buy/sell orders
  accounting for current positions.
* Submit LIMIT orders at ±0.1% of current price; cancel after 30 s if unfilled
  and optionally retry at market.
* Submit bracket (OCO) orders: entry limit + stop-loss + optional take-profit.
* Enforce the "only tighten stops" rule via ``modify_stop()``.
* Tag every order with a unique ``trade_id`` that links
  signal → risk_decision → order → fill.

Order types
-----------
* Limit (default)  — submitted ±0.1% from current price; 30-s timeout.
* Market           — used for forced retries and close operations.
* Bracket (OCO)    — entry limit + stop-loss + take-profit legs.

Selling a position
------------------
A sell has to get past Alpaca's own bookkeeping, which holds shares against
every open sell order — the protective stops this bot places itself. So each
reduction cancels the stops first (tracked AND untracked: ``_stop_order_ids``
does not survive a restart, the legs at the broker do), waits for the shares
to come free, sizes itself against ``qty_available`` rather than a price
estimate, and re-protects whatever remains. Anything else gets rejected for
insufficient quantity, which leaves the position stuck open.

All submissions go through :class:`~broker.alpaca_client.AlpacaClient`.
"""

from __future__ import annotations

from timeutils import utcnow

import json
import logging
import math
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Dict, List, Optional
import datetime

import pandas as pd

from broker.alpaca_client import AlpacaClient
from core.regime_strategies import Direction, Signal
from core.risk_manager import RiskManager

logger = logging.getLogger(__name__)

# ─── Optional alpaca-py imports ───────────────────────────────────────────────
# Importing this module never raises ImportError at module level.
# RuntimeError is deferred to the first call that actually needs the SDK.

_ALPACA_AVAILABLE = False
try:
    from alpaca.trading.requests import (
        LimitOrderRequest,
        MarketOrderRequest,
        ReplaceOrderRequest,
        StopLossRequest,
        StopOrderRequest,
        TakeProfitRequest,
    )
    from alpaca.trading.enums import (
        OrderClass,
        OrderSide,
        OrderType,
        TimeInForce as AlpacaTIF,
    )
    _ALPACA_AVAILABLE = True
except ImportError:  # pragma: no cover
    LimitOrderRequest   = None  # type: ignore[assignment,misc]
    MarketOrderRequest  = None  # type: ignore[assignment,misc]
    ReplaceOrderRequest = None  # type: ignore[assignment,misc]
    StopLossRequest     = None  # type: ignore[assignment,misc]
    StopOrderRequest    = None  # type: ignore[assignment,misc]
    TakeProfitRequest   = None  # type: ignore[assignment,misc]
    OrderClass          = None  # type: ignore[assignment,misc]
    OrderSide           = None  # type: ignore[assignment,misc]
    OrderType           = None  # type: ignore[assignment,misc]
    AlpacaTIF           = None  # type: ignore[assignment,misc]


# ─── Execution constants ──────────────────────────────────────────────────────

_LIMIT_OFFSET       = 0.001   # ±0.1% from current price for limit orders
_LIMIT_TIMEOUT_SECS = 30.0   # cancel limit after this many seconds if unfilled
_MIN_ORDER_USD      = 100.0  # floor: skip orders below this notional value



def _is_fractional(qty: float) -> bool:
    """True when ``qty`` is not a whole number of shares."""
    return abs(qty - round(qty)) > 1e-9


# Alpaca releases the shares a cancelled stop was holding asynchronously:
# cancel_order() returns while the order is still `pending_cancel`, and a sell
# submitted in that window is rejected for insufficient quantity.  Poll the
# position this long before giving up and selling whatever is free.
_SHARE_RELEASE_TIMEOUT = 3.0   # seconds
_SHARE_RELEASE_POLL    = 0.25  # seconds between qty_available re-checks

# Order states in which a stop leg is still standing between the position and
# a fall.  Anything else — filled, expired, cancelled, replaced — protects
# nothing, however recently it was tracked.
_LIVE_ORDER_STATES = frozenset({
    "new", "accepted", "accepted_for_bidding", "held", "partially_filled",
    "pending_new", "pending_replace", "calculated", "suspended",
})

_DRY_RUN_TRADES_PATH = Path("logs") / "dry_run_trades.jsonl"


# ─────────────────────────────────────────────────────────────────────────────
# Public types
# ─────────────────────────────────────────────────────────────────────────────

class OrderStatus(Enum):
    PENDING_NEW      = auto()
    NEW              = auto()
    PARTIALLY_FILLED = auto()
    FILLED           = auto()
    CANCELLED        = auto()
    REJECTED         = auto()
    EXPIRED          = auto()


_TERMINAL_STATUSES: frozenset[OrderStatus] = frozenset({
    OrderStatus.FILLED,
    OrderStatus.CANCELLED,
    OrderStatus.REJECTED,
    OrderStatus.EXPIRED,
})

# Alpaca status string → OrderStatus
_STATUS_MAP: Dict[str, OrderStatus] = {
    "new":              OrderStatus.NEW,
    "pending_new":      OrderStatus.PENDING_NEW,
    "partially_filled": OrderStatus.PARTIALLY_FILLED,
    "filled":           OrderStatus.FILLED,
    "cancelled":        OrderStatus.CANCELLED,
    "canceled":         OrderStatus.CANCELLED,
    "rejected":         OrderStatus.REJECTED,
    "expired":          OrderStatus.EXPIRED,
    "replaced":         OrderStatus.CANCELLED,
    "pending_cancel":   OrderStatus.PENDING_NEW,
    "pending_replace":  OrderStatus.PENDING_NEW,
    "accepted":         OrderStatus.NEW,
    "held":             OrderStatus.PENDING_NEW,
}


@dataclass
class OrderRecord:
    """
    Snapshot of a submitted order.

    ``trade_id`` (= ``client_order_id``) is the shared key that links
    a Signal → RiskDecision → OrderRecord → fill event.
    """

    order_id:          str
    client_order_id:   str              # == trade_id
    symbol:            str
    side:              str              # "buy" | "sell"
    quantity:          float
    order_type:        str              # "market" | "limit"
    limit_price:       Optional[float]
    time_in_force:     str              # "day" | "gtc" | "ioc"
    status:            OrderStatus
    submitted_at:      datetime.datetime
    filled_at:         Optional[datetime.datetime] = None
    filled_avg_price:  Optional[float]             = None
    filled_qty:        float                        = 0.0
    stop_price:        Optional[float]             = None
    take_profit_price: Optional[float]             = None
    trade_id:          str                          = ""
    notes:             str                          = ""


# ─────────────────────────────────────────────────────────────────────────────
# OrderExecutor
# ─────────────────────────────────────────────────────────────────────────────

class OrderExecutor:
    """
    Converts regime-strategy signals into broker orders.

    Parameters
    ----------
    client       : AlpacaClient
    risk_manager : RiskManager | None
        Optional; risk validation is typically done upstream by the
        StrategyOrchestrator before calling execute_signal.
    config       : dict
        Full settings dict (uses ``broker``, ``risk``, ``strategy`` sections).
    dry_run      : bool
        When True, ``execute_signal`` runs the full sizing pipeline but never
        contacts the broker: it records an immediate simulated fill at the
        current price, tracks the simulated position internally (so the
        rebalance-threshold gate behaves like in live mode) and appends each
        trade to ``logs/dry_run_trades.jsonl``.
    """

    def __init__(
        self,
        client:       AlpacaClient,
        risk_manager: Optional[RiskManager],
        config:       dict,
        dry_run:      bool = False,
    ) -> None:
        self.client       = client
        self.risk_manager = risk_manager
        self.config       = config
        self.dry_run      = dry_run

        _broker   = config.get("broker",   {})
        _strategy = config.get("strategy", {})

        # Execution settings read from config
        self._fractional    = bool(_broker.get("fractional_shares", False))
        self._default_tif   = str(_broker.get("time_in_force", "day"))
        self._rebalance_th  = float(_strategy.get("rebalance_threshold", 0.10))
        self._use_brackets  = bool(_broker.get("use_bracket_orders", True))
        # Optional floor override (small accounts).  Left unset, the module
        # constant applies — read at call time, not cached here.
        _min_usd = _broker.get("min_order_usd")
        self._min_order_override: Optional[float] = (
            None if _min_usd is None else float(_min_usd)
        )

        # Order state
        self._open_orders:    Dict[str, OrderRecord]    = {}  # order_id → record
        self._timers:         Dict[str, threading.Timer] = {}  # order_id → cancel timer
        # symbol → ALL live stop order-ids protecting that position.  A list,
        # not a single id: each add-on bracket creates its own stop leg for
        # its own quantity, and every leg must be tightened / cancelled
        # together or an orphaned leg can sell shares we no longer hold.
        self._stop_order_ids: Dict[str, List[str]]       = {}
        # Symbols whose stop was crossed outside the session and whose exit
        # waits for the open — remembered only so the sweep warns once.
        self._breach_deferred: set = set()
        # Symbols whose fractional stop is waiting for the session (see
        # _fractional_stop_deferred) — logged once, not once a minute.
        self._fractional_deferred: set = set()
        self._lock = threading.Lock()

        # Dry-run state: symbol → simulated notional ($). Stands in for the
        # broker positions that would otherwise grow as orders fill.
        self._sim_positions: Dict[str, float] = {}

    # ──────────────────────────────────────────────────────────────────────────
    # Public API — signal execution
    # ──────────────────────────────────────────────────────────────────────────

    def execute_signal(
        self,
        signal:            Signal,
        current_prices:    Dict[str, float],
        current_positions: Dict[str, float],   # symbol → current notional ($)
        portfolio_nav:     float,
    ) -> List[OrderRecord]:
        """
        Convert a single-symbol Signal into an order and submit it.

        Steps
        -----
        1. Determine target notional from signal.direction + position_size_pct.
        2. Compute delta = target − current notional.
        3. Skip if |delta| / position value < rebalance_threshold.
        4. Convert delta to shares at current price.
        5. Skip if |notional| < _MIN_ORDER_USD.
        6. Submit bracket order (when stop_loss valid) or simple limit order.

        Parameters
        ----------
        signal            : Signal
        current_prices    : dict[str, float]   Latest mid prices.
        current_positions : dict[str, float]   symbol → current notional value.
        portfolio_nav     : float              Current NAV.

        Returns
        -------
        list[OrderRecord]   Submitted orders (empty if below threshold / skipped).
        """
        sym   = signal.symbol
        price = current_prices.get(sym)
        if price is None or price <= 0:
            logger.warning("execute_signal: no valid price for %s — skipped", sym)
            return []

        # Target notional
        if signal.direction == Direction.LONG:
            target_notional = signal.position_size_pct * signal.leverage * portfolio_nav
        else:
            target_notional = 0.0

        current_notional = current_positions.get(sym, 0.0)
        if self.dry_run:
            # Broker positions never change in dry-run — use the simulated
            # book so the rebalance gate behaves like live trading.
            current_notional = self._sim_positions.get(sym, current_notional)
        delta_notional   = target_notional - current_notional

        # Rebalance-threshold gate — EXISTING positions only.  An opening
        # trade from flat must not be blocked by it: risk-capped target
        # sizes (gap-risk cap, 1% rule) are routinely below the threshold
        # and would otherwise never be opened at all.  The $100 minimum
        # notional guard below still applies to every order.
        #
        # The drift is measured against the POSITION, not NAV: "how far is
        # this position from where it should be" is the question the
        # threshold is actually asking, and it is the only reading under
        # which a full exit always clears it.  Against NAV it asked
        # something else entirely — measured 2026-09-11, five positions at
        # ~9% of NAV each against a 10% threshold meant that selling one out
        # COMPLETELY scored 9.1% and was skipped as too small to bother
        # with, so no reduction could fire at all, in any market.
        has_position = abs(current_notional) > self._min_order_usd()
        if has_position:
            drift = abs(delta_notional) / abs(current_notional)
            if drift < self._rebalance_th:
                logger.debug(
                    "execute_signal: %s delta=%.2f is %.1f%% of the position, "
                    "below rebalance_threshold=%.0f%% — skipped",
                    sym, delta_notional, drift * 100, self._rebalance_th * 100,
                )
                return []

        # Convert to shares (signed: positive=buy, negative=sell)
        qty_signed = self._notional_to_shares(sym, delta_notional, price)

        # The whole-share floor against small positions: a trim worth less
        # than one share truncates to zero and the position never comes down,
        # however far past its target it drifts.  Measured 2026-09-21: META
        # (4 shares) and AMD (2 shares) sat 17% and 19% above target and were
        # approved as reductions every five minutes for days — each asked for
        # 0.69 and 0.39 shares, got 0, and returned from here without so much
        # as a log line.  They were the only two positions holding few enough
        # shares for a 10%-plus drift to be worth less than one of them.
        #
        # So round a SELL up to one share rather than down to none, as long as
        # the position keeps a share afterwards.  Sells only: rounding a buy
        # up adds risk nobody sized for.  The sell lands below target instead
        # of on it, which is the right direction to err in for a de-risking
        # order, and it cannot oscillate — the buy-back it implies is itself
        # worth under one share, so it truncates to zero on the next bar.
        if (
            qty_signed == 0
            and delta_notional < 0
            and has_position
            and not self._fractional
        ):
            held_shares = abs(current_notional) / price
            if held_shares >= 2.0 - 1e-6:
                logger.info(
                    "execute_signal: %s trim of %.3f shares is under the "
                    "whole-share floor — rounded up to 1 (position is %.1f%% "
                    "above target, %.0f shares held)",
                    sym, abs(delta_notional) / price,
                    abs(delta_notional) / abs(current_notional) * 100,
                    held_shares,
                )
                qty_signed = -1.0

        if qty_signed == 0:
            return []

        # Minimum notional guard
        min_usd = self._min_order_usd()
        if abs(qty_signed) * price < min_usd:
            logger.debug(
                "execute_signal: %s notional=%.2f < min=%.0f — skipped",
                sym, abs(qty_signed) * price, min_usd,
            )
            return []

        side     = "buy" if qty_signed > 0 else "sell"
        abs_qty  = abs(qty_signed)
        trade_id = str(uuid.uuid4())
        records: List[OrderRecord] = []

        if self.dry_run:
            rec = self._simulate_order(
                signal          = signal,
                price           = price,
                qty             = abs_qty,
                side            = side,
                trade_id        = trade_id,
                target_notional = target_notional,
            )
            return [rec]

        if (
            side == "buy"
            and self._use_brackets
            and not _is_fractional(abs_qty)
            and signal.stop_loss is not None
            and signal.stop_loss < price
        ):
            # Bracket path: entry + stop + optional take-profit
            rec = self.submit_bracket_order(
                signal        = signal,
                current_price = price,
                qty           = abs_qty,
                trade_id      = trade_id,
            )
        elif side == "sell":
            # Alpaca holds shares against open stop legs and rejects sells
            # of held quantity — cancel every stop first, then sell, then
            # re-protect the remainder with a fresh stop.
            # Read the ratchet BEFORE it is thrown away: the live stop is the
            # only memory of how far the trail has climbed.
            prev_stop = self._live_stop_price(sym)
            cancelled = self._cancel_stop_orders(sym)
            if cancelled:
                logger.info(
                    "execute_signal: cancelled %d open sell order(s) for %s "
                    "before reduction sell", len(cancelled), sym,
                )

            # Size the sell against the shares the broker says are actually
            # there and actually free.  `abs_qty` was derived from a notional
            # and a price, and either can be stale — asking for more shares
            # than the position holds is rejected outright, leaving the
            # position untouched and unsellable.
            free = self._free_shares(sym, abs_qty, wait=bool(cancelled))
            if free is not None:
                if free <= 0:
                    logger.error(
                        "execute_signal: %s has no sellable shares (still held "
                        "against open orders?) — sell skipped", sym,
                    )
                    return []
                if free < abs_qty:
                    logger.info(
                        "execute_signal: %s sell trimmed %.4f → %.4f shares "
                        "(broker availability)", sym, abs_qty, free,
                    )
                    abs_qty = free

            remaining = self._remaining_shares(current_notional, price, abs_qty)
            # A remainder too small to trade is a remainder that can never be
            # sold later: fold it into this order and close the position out.
            if 0 < remaining and remaining * price < min_usd:
                folded = abs_qty + remaining
                if free is not None:
                    folded = min(folded, free)
                if folded > abs_qty:
                    logger.info(
                        "execute_signal: %s remainder %.4f shares (< $%.0f) folded "
                        "into the sell — closing the position out",
                        sym, folded - abs_qty, min_usd,
                    )
                    abs_qty   = folded
                    remaining = 0.0

            rec = self.submit_order(
                signal          = signal,
                current_price   = price,
                qty             = abs_qty,
                side            = "sell",
                retry_at_market = True,
                trade_id        = trade_id,
            )
            if rec is not None and remaining > 0:
                stop_px = self._reprotect_stop(sym, signal.stop_loss, prev_stop, price)
                if stop_px > 0:
                    self._submit_stop_order(
                        symbol     = sym,
                        qty        = remaining,
                        stop_price = stop_px,
                    )
        else:
            # Simple limit buy (brackets disabled, stop invalid, or a
            # fractional quantity: Alpaca rejects those in an OTO/bracket,
            # 42210000 "fractional orders must have order_class=simple",
            # measured 2026-10-26 on the small-account profile).  The stop
            # follows on its own: the next bar's trailing pass finds the
            # position with no stop and _cover_naked_shares places one.
            rec = self.submit_order(
                signal          = signal,
                current_price   = price,
                qty             = abs_qty,
                side            = side,
                retry_at_market = False,
                trade_id        = trade_id,
            )

        if rec:
            records.append(rec)

        return records

    # ──────────────────────────────────────────────────────────────────────────
    # Public API — order submission
    # ──────────────────────────────────────────────────────────────────────────

    def submit_order(
        self,
        signal:          Signal,
        current_price:   float,
        qty:             float,
        side:            str           = "buy",
        retry_at_market: bool          = False,
        trade_id:        Optional[str] = None,
    ) -> Optional[OrderRecord]:
        """
        Submit a LIMIT order at ±0.1% of ``current_price``.

        After ``_LIMIT_TIMEOUT_SECS`` (30 s) the order is cancelled if still
        open.  When ``retry_at_market`` is True a market order is fired
        immediately after the cancellation (useful for sells / closes).

        Parameters
        ----------
        signal          : Signal
        current_price   : float   Current mid-price.
        qty             : float   Absolute share count (positive).
        side            : str     "buy" | "sell"
        retry_at_market : bool    Fire market order on timeout.
        trade_id        : str     Links signal → fill (auto-generated if None).

        Returns
        -------
        OrderRecord | None   None only on unrecoverable broker error.
        """
        _require_alpaca_py()
        trade_id = trade_id or str(uuid.uuid4())

        # Limit price: buy slightly above mid, sell slightly below
        if side == "buy":
            limit_price = round(current_price * (1.0 + _LIMIT_OFFSET), 2)
        else:
            limit_price = round(current_price * (1.0 - _LIMIT_OFFSET), 2)

        tif = AlpacaTIF.DAY if self._default_tif == "day" else AlpacaTIF.GTC

        try:
            request = LimitOrderRequest(
                symbol          = signal.symbol,
                qty             = qty,
                side            = OrderSide.BUY if side == "buy" else OrderSide.SELL,
                time_in_force   = tif,
                limit_price     = limit_price,
                client_order_id = trade_id,
            )
            order_dict = self.client.submit_order(request)
        except Exception as exc:
            logger.error(
                "submit_order failed — %s %s qty=%.4f: %s",
                side, signal.symbol, qty, exc,
            )
            return None

        record          = _dict_to_record(order_dict, trade_id=trade_id)
        record.trade_id = trade_id

        with self._lock:
            self._open_orders[record.order_id] = record

        self._schedule_cancel(record.order_id, signal, qty, side, retry_at_market)

        logger.info(
            "Limit %s submitted: %s  qty=%.4f  limit=%.2f  trade_id=%.8s…",
            side, signal.symbol, qty, limit_price, trade_id,
        )
        return record

    def submit_bracket_order(
        self,
        signal:        Signal,
        current_price: float,
        qty:           float,
        trade_id:      Optional[str] = None,
    ) -> Optional[OrderRecord]:
        """
        Submit an OCO bracket order: entry limit + stop-loss + optional take-profit.

        * Entry  : limit at ``current_price × (1 + 0.1%)``
        * Stop   : ``signal.stop_loss``  (must be < current_price)
        * Target : ``signal.take_profit`` (omitted when None)

        Parameters
        ----------
        signal        : Signal   ``stop_loss`` must be set and < current_price.
        current_price : float
        qty           : float   Absolute share count.
        trade_id      : str | None

        Returns
        -------
        OrderRecord | None
        """
        _require_alpaca_py()
        trade_id = trade_id or str(uuid.uuid4())

        if not signal.stop_loss or signal.stop_loss >= current_price:
            logger.warning(
                "submit_bracket_order: invalid stop_loss=%.4f for %s @ %.4f "
                "— falling back to simple limit",
                signal.stop_loss or 0.0, signal.symbol, current_price,
            )
            return self.submit_order(
                signal=signal, current_price=current_price,
                qty=qty, side="buy", trade_id=trade_id,
            )

        entry_limit = round(current_price * (1.0 + _LIMIT_OFFSET), 2)
        stop_price  = round(signal.stop_loss, 2)

        # Take-profit leg (optional)
        tp_request = None
        if signal.take_profit and signal.take_profit > current_price:
            tp_request = TakeProfitRequest(
                limit_price = round(signal.take_profit, 2),
            )

        # Choose order class
        order_class = OrderClass.BRACKET if tp_request else OrderClass.OTO

        try:
            kwargs: dict = dict(
                symbol          = signal.symbol,
                qty             = qty,
                side            = OrderSide.BUY,
                time_in_force   = AlpacaTIF.DAY,
                limit_price     = entry_limit,
                order_class     = order_class,
                stop_loss       = StopLossRequest(stop_price=stop_price),
                client_order_id = trade_id,
            )
            if tp_request:
                kwargs["take_profit"] = tp_request

            request    = LimitOrderRequest(**kwargs)
            order_dict = self.client.submit_order(request)
        except Exception as exc:
            logger.error(
                "submit_bracket_order failed — %s qty=%.4f stop=%.2f: %s",
                signal.symbol, qty, stop_price, exc,
            )
            return None

        record                  = _dict_to_record(order_dict, trade_id=trade_id)
        record.stop_price       = stop_price
        record.take_profit_price = signal.take_profit
        record.trade_id         = trade_id

        with self._lock:
            self._open_orders[record.order_id] = record
            # Alpaca leg ordering: OTO (stop only) → legs[0] is the stop;
            # BRACKET (take-profit + stop) → legs = [take_profit, stop_loss].
            legs = order_dict.get("legs") or []
            stop_leg = None
            if legs:
                stop_leg = legs[1] if (tp_request and len(legs) >= 2) else legs[0]
            if stop_leg:
                # Append — an add-on buy creates a second stop leg covering
                # its own quantity; both legs must remain tracked.
                self._stop_order_ids.setdefault(signal.symbol, []).append(stop_leg)

        # Same 30-second timeout every other entry gets.  Without it an
        # unfilled bracket entry sits at the broker forever while the next
        # bar, seeing a position still short of target, submits another one:
        # measured 2026-09-11, two AAPL entries for 10 shares each were open
        # simultaneously against a 29-share position, and both filling would
        # have overshot the target by more than half.  No market retry —
        # entering at market would mean entering without the stop leg that
        # makes this a bracket in the first place.
        self._schedule_cancel(
            order_id        = record.order_id,
            signal          = signal,
            qty             = qty,
            side            = "buy",
            retry_at_market = False,
        )

        logger.info(
            "Bracket order submitted: %s  qty=%.4f  entry=%.2f  stop=%.2f  "
            "tp=%s  trade_id=%.8s…",
            signal.symbol, qty, entry_limit, stop_price,
            f"{signal.take_profit:.2f}" if signal.take_profit else "None",
            trade_id,
        )
        return record

    def modify_stop(
        self,
        symbol:   str,
        new_stop: float,
    ) -> bool:
        """
        Tighten the stop-loss for an existing bracket position.

        EVERY tracked stop leg for the symbol is tightened (add-on buys
        create one leg per tranche).  Widening stops is categorically
        forbidden: legs whose current stop is already ≥ ``new_stop`` are
        left untouched.

        Shares no live leg covers get a stop of their own, so this also
        re-protects a position whose legs expired or were never placed.

        Parameters
        ----------
        symbol   : str
        new_stop : float   New stop price (applied to legs below it).

        Returns
        -------
        bool   True if at least one leg was tightened or created.
        """
        _require_alpaca_py()

        with self._lock:
            stop_ids = list(self._stop_order_ids.get(symbol) or [])

        if not stop_ids:
            # ``_stop_order_ids`` lives in memory only, so a restart forgets
            # legs the broker is still holding.  Adopt those before concluding
            # anything is unprotected, or the top-up below would duplicate
            # stops the position already has.
            self.sync_stop_orders([symbol])
            with self._lock:
                stop_ids = list(self._stop_order_ids.get(symbol) or [])

        any_tightened  = False
        covered        = 0.0
        coverage_known = True
        for stop_order_id in stop_ids:
            # Fetch current stop price to enforce the "only tighten" rule
            try:
                current_order = self.client.get_order(stop_order_id)
            except Exception as exc:
                logger.error(
                    "modify_stop: cannot fetch stop order %s for %s: %s",
                    stop_order_id, symbol, exc,
                )
                # An unreadable leg may be protecting shares or may be long
                # dead; topping up on a guess would either double the stop or
                # leave the hole open, so leave the count to the next cycle.
                coverage_known = False
                continue

            status = str(current_order.get("status") or "").lower()
            if not status or status in _LIVE_ORDER_STATES:
                try:
                    covered += float(current_order.get("qty") or 0.0)
                except (TypeError, ValueError):
                    coverage_known = False

            current_stop = current_order.get("stop_price")
            if current_stop is not None:
                current_stop = float(current_stop)
                if new_stop <= current_stop:
                    logger.warning(
                        "modify_stop: new_stop=%.4f ≤ current_stop=%.4f for %s "
                        "(leg %s) — widening stops is FORBIDDEN",
                        new_stop, current_stop, symbol, stop_order_id,
                    )
                    continue

            try:
                req = ReplaceOrderRequest(stop_price=round(new_stop, 2))
                # Access the underlying rest_client via the AlpacaClient's internals
                self.client._ensure_connected()
                replaced = self.client._with_retry(
                    self.client._rest_client.replace_order_by_id,
                    stop_order_id,
                    req,
                )
                logger.info(
                    "modify_stop: %s stop leg %s tightened %.4f → %.4f",
                    symbol, stop_order_id,
                    current_stop if current_stop is not None else 0.0,
                    new_stop,
                )
                any_tightened = True
                # Alpaca cancels the old leg and issues a new order id on
                # replace; keep tracking the id that is actually still live,
                # or the next cycle finds a dead one, undercounts coverage,
                # and plants a redundant stop over shares this leg already
                # protects (harmless — the broker rejects it — but noisy).
                new_id = None
                if replaced is not None:
                    try:
                        new_id = self.client._order_to_dict(replaced).get("id")
                    except Exception:
                        new_id = None
                if new_id and new_id != stop_order_id:
                    with self._lock:
                        ids = self._stop_order_ids.setdefault(symbol, [])
                        if stop_order_id in ids:
                            ids[ids.index(stop_order_id)] = new_id
                        elif new_id not in ids:
                            ids.append(new_id)
            except Exception as exc:
                logger.error(
                    "modify_stop: replace_order failed for %s (leg %s): %s",
                    symbol, stop_order_id, exc,
                )

        created = coverage_known and self._cover_naked_shares(
            symbol, new_stop, covered,
        )
        return any_tightened or created

    def _cover_naked_shares(
        self,
        symbol:  str,
        stop:    float,
        covered: float,
    ) -> bool:
        """
        Put a stop over the shares no live leg is standing in front of.

        A bracket's stop leg inherits the parent order's ``time_in_force``,
        and the parent is DAY so an unfilled entry cannot linger past the
        session.  The protection therefore dies at the closing bell while the
        shares live on, and Alpaca offers no per-leg TIF to fix it at source.
        Every add-on buy leaves its own tranche naked overnight: QQQ ran a day
        and a half unprotected after 2026-09-16, and the add-ons of 2026-09-17
        left 19 GOOGL and 26 AMZN shares behind them the same way, while
        ``modify_stop`` answered each cycle with a warning and nothing else.

        Topping up here covers both holes with one rule — the leg that expired
        overnight and the tranche that never had one — and it is driven by the
        broker's own share count, so a leg that is merely untracked cannot
        provoke a second stop.
        """
        try:
            pos = self.client.get_position(symbol)
        except Exception as exc:
            logger.warning(
                "_cover_naked_shares: position lookup failed for %s: %s",
                symbol, exc,
            )
            return False
        if not isinstance(pos, dict):
            return False

        held      = float(pos.get("qty") or 0.0)
        available = float(pos.get("qty_available", held) or 0.0)
        naked     = self._stoppable_shares(symbol, held, available, covered)
        if naked <= 0:
            return False

        # The level is computed from the last bar, which outside the session
        # is yesterday's close: on 2026-10-15 a restart in the pre-market put
        # NVDA at 218.60 against a 217.30 market, and Alpaca refuses a sell
        # stop at or above the price (42210000).  Submitting it only buys an
        # ERROR; returning False leaves the tracked stop unchanged, so the
        # next bar recomputes the level against a live price.
        price = float(pos.get("current_price") or 0.0)
        if 0.0 < price <= stop:
            logger.warning(
                "%s: %.4f of %.4f shares have no stop at the broker, but "
                "%.2f is not below the market (%.2f) — left to the next bar",
                symbol, naked, held, stop, price,
            )
            return False
        if self._fractional_stop_deferred(symbol, naked):
            return False

        logger.warning(
            "%s: %.4f of %.4f shares have no stop at the broker — "
            "submitting one at %.2f",
            symbol, naked, held, stop,
        )
        return self._submit_stop_order(symbol, naked, stop) is not None

    def cancel_order(self, order_id: str) -> bool:
        """
        Request cancellation of an open order.

        Cancels the 30-second timer (if still pending) before sending the
        broker cancel request.

        Returns
        -------
        bool   True if cancellation was accepted.
        """
        # Prevent the timeout callback from racing us
        with self._lock:
            timer = self._timers.pop(order_id, None)
        if timer is not None:
            timer.cancel()

        success = self.client.cancel_order(order_id)

        if success:
            with self._lock:
                rec = self._open_orders.get(order_id)
                if rec:
                    rec.status = OrderStatus.CANCELLED

        return success

    def cancel_all_open_orders(self) -> List[str]:
        """
        Cancel every open ENTRY order — never a protective stop-loss or
        take-profit leg.

        Queries the broker directly instead of ``self.open_orders``: that
        local cache is only ever updated by fill events, and if that
        pipeline stalls (measured 2026-09-09 — the fill WebSocket subscribed
        successfully but never delivered a single event for hours) it keeps
        reporting long-filled entries as still "open" indefinitely. Cancelling
        those against a stale local view reached this bot's own protective
        stops, which must never happen — better to trust what Alpaca itself
        reports right now.

        This bot only ever buys to enter a long and sells to exit one, so
        filtering by side is enough to spare every protective leg: a live
        ``sell`` order is always a stop-loss or take-profit, never an entry.

        Returns
        -------
        list[str]   Order IDs successfully cancelled.
        """
        try:
            broker_open = self.client.get_order_history(status="open", limit=500)
        except Exception as exc:
            logger.error("cancel_all_open_orders: could not list open orders: %s", exc)
            return []

        entry_ids = [o["id"] for o in broker_open if o.get("side") == "buy"]
        spared = len(broker_open) - len(entry_ids)
        if spared:
            logger.info(
                "cancel_all_open_orders: leaving %d protective sell order(s) in place", spared
            )

        cancelled: List[str] = []
        for oid in entry_ids:
            if self.cancel_order(oid):
                cancelled.append(oid)

        logger.info("cancel_all_open_orders: %d/%d entry orders cancelled",
                    len(cancelled), len(entry_ids))
        return cancelled

    def close_position(self, symbol: str) -> Optional[OrderRecord]:
        """
        Submit a market order to close the full position for a symbol.

        Also cancels any pending stop-loss leg for that symbol.

        Returns
        -------
        OrderRecord | None
        """
        _require_alpaca_py()

        # Cancel ALL stop-loss legs before closing to avoid double-fill
        # (add-on buys leave one leg per tranche)
        self._cancel_stop_orders(symbol)

        try:
            order_dict = self.client.close_position(symbol)
        except Exception as exc:
            logger.error("close_position: failed for %s: %s", symbol, exc)
            return None

        trade_id = str(uuid.uuid4())
        record   = _dict_to_record(order_dict, trade_id=trade_id)
        with self._lock:
            self._open_orders[record.order_id] = record

        logger.info("close_position: market close submitted for %s", symbol)
        return record

    def close_all_positions(self) -> List[OrderRecord]:
        """
        Close all open positions at market and cancel all open orders.

        Returns
        -------
        list[OrderRecord]   Liquidation order records.
        """
        self.cancel_all_open_orders()

        try:
            order_dicts = self.client.close_all_positions(cancel_orders=True)
        except Exception as exc:
            logger.error("close_all_positions: broker call failed: %s", exc)
            return []

        records: List[OrderRecord] = []
        for od in order_dicts:
            trade_id = str(uuid.uuid4())
            rec      = _dict_to_record(od, trade_id=trade_id)
            with self._lock:
                self._open_orders[rec.order_id] = rec
            records.append(rec)

        with self._lock:
            self._stop_order_ids.clear()

        logger.warning(
            "close_all_positions: %d liquidation orders submitted", len(records)
        )
        return records

    def refresh_order_statuses(self) -> Dict[str, OrderStatus]:
        """
        Poll the broker for updated statuses on all tracked open orders and
        update ``_open_orders`` in place.

        Returns
        -------
        dict[str, OrderStatus]   order_id → latest status.
        """
        with self._lock:
            open_ids = list(self.open_orders.keys())

        statuses: Dict[str, OrderStatus] = {}
        for oid in open_ids:
            try:
                od     = self.client.get_order(oid)
                status = _parse_status(od.get("status", ""))
                with self._lock:
                    rec = self._open_orders.get(oid)
                    if rec:
                        rec.status           = status
                        rec.filled_qty       = float(od.get("filled_qty")       or rec.filled_qty)
                        rec.filled_avg_price = od.get("filled_avg_price") or rec.filled_avg_price
                        if od.get("filled_at"):
                            rec.filled_at = pd.Timestamp(od["filled_at"]).to_pydatetime()

                statuses[oid] = status

                # If now terminal, cancel the timeout timer (if still pending)
                if status in _TERMINAL_STATUSES:
                    with self._lock:
                        timer = self._timers.pop(oid, None)
                    if timer:
                        timer.cancel()

            except Exception as exc:
                logger.warning("refresh_order_statuses: error polling %s: %s", oid, exc)

        return statuses

    def on_fill(self, fill_data: dict) -> None:
        """
        Handle a fill/update event from the TradingStream WebSocket.

        Updates the matching OrderRecord and cancels the timeout timer.
        Called by :class:`~broker.position_tracker.PositionTracker` which
        owns the WebSocket subscription.

        Parameters
        ----------
        fill_data : dict
            Normalised dict from ``AlpacaClient.subscribe_trade_updates``.
            Expected keys: event, order_id, filled_qty, filled_avg_price,
            status, timestamp.
        """
        order_id   = fill_data.get("order_id", "")
        filled_qty = float(fill_data.get("filled_qty") or 0)
        fill_price = float(fill_data.get("filled_avg_price") or 0)
        status_str = fill_data.get("status", "")
        status     = _parse_status(status_str)
        event      = fill_data.get("event", "")

        with self._lock:
            rec = self._open_orders.get(order_id)

        if rec is None:
            return   # order not tracked by this executor

        with self._lock:
            rec.status           = status
            rec.filled_qty       = filled_qty
            if fill_price > 0:
                rec.filled_avg_price = fill_price
            if fill_data.get("timestamp"):
                rec.filled_at = pd.Timestamp(fill_data["timestamp"]).to_pydatetime()

        # Cancel the timeout timer on terminal status
        if status in _TERMINAL_STATUSES:
            with self._lock:
                timer = self._timers.pop(order_id, None)
            if timer:
                timer.cancel()

        logger.info(
            "on_fill: order=%s  event=%s  status=%s  filled=%.4f @ %.4f",
            order_id, event, status.name, filled_qty, fill_price,
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Public API — order queries
    # ──────────────────────────────────────────────────────────────────────────

    @property
    def open_orders(self) -> Dict[str, OrderRecord]:
        """All orders not yet in a terminal state."""
        return {
            oid: rec
            for oid, rec in self._open_orders.items()
            if rec.status not in _TERMINAL_STATUSES
        }

    # ──────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _simulate_order(
        self,
        signal:          Signal,
        price:           float,
        qty:             float,
        side:            str,
        trade_id:        str,
        target_notional: float,
    ) -> OrderRecord:
        """
        Dry-run order: record an immediate simulated fill at ``price``.

        No broker call is made.  The simulated position book is updated and
        the trade is appended to ``logs/dry_run_trades.jsonl`` so the session
        leaves a persistent, inspectable trail.
        """
        now    = utcnow()
        record = OrderRecord(
            order_id          = f"dry-{trade_id[:8]}",
            client_order_id   = trade_id,
            symbol            = signal.symbol,
            side              = side,
            quantity          = qty,
            order_type        = "limit",
            limit_price       = round(price, 2),
            time_in_force     = self._default_tif,
            status            = OrderStatus.FILLED,
            submitted_at      = now,
            filled_at         = now,
            filled_avg_price  = price,
            filled_qty        = qty,
            stop_price        = signal.stop_loss,
            take_profit_price = signal.take_profit,
            trade_id          = trade_id,
            notes             = "dry-run simulated fill",
        )

        with self._lock:
            self._open_orders[record.order_id] = record
            self._sim_positions[signal.symbol] = target_notional

        logger.info(
            "DRY-RUN FILL: %s %s  qty=%.4f @ %.2f  notional=%.2f  "
            "stop=%s  tp=%s  trade_id=%.8s…",
            side, signal.symbol, qty, price, qty * price,
            f"{signal.stop_loss:.2f}"   if signal.stop_loss   else "None",
            f"{signal.take_profit:.2f}" if signal.take_profit else "None",
            trade_id,
        )
        self._append_dry_run_trade(record, target_notional)
        return record

    def _append_dry_run_trade(
        self,
        record:          OrderRecord,
        target_notional: float,
    ) -> None:
        """Append one simulated trade as a JSON line to the dry-run trade log."""
        entry = {
            "timestamp":       record.submitted_at.isoformat(),
            "trade_id":        record.trade_id,
            "symbol":          record.symbol,
            "side":            record.side,
            "qty":             record.quantity,
            "fill_price":      record.filled_avg_price,
            "notional":        round(record.quantity * (record.filled_avg_price or 0.0), 2),
            "target_notional": round(target_notional, 2),
            "stop_loss":       record.stop_price,
            "take_profit":     record.take_profit_price,
        }
        try:
            _DRY_RUN_TRADES_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(_DRY_RUN_TRADES_PATH, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, default=str) + "\n")
        except OSError as exc:
            logger.warning("Could not write dry-run trade log: %s", exc)

    def _compute_trades(
        self,
        target_weights:    pd.Series,
        current_notionals: Dict[str, float],
        nav:               float,
    ) -> pd.Series:
        """
        Compute signed notional delta for each symbol.

        delta = (target_weight × nav) − current_notional

        Parameters
        ----------
        target_weights    : pd.Series   symbol → target weight fraction.
        current_notionals : dict        symbol → current notional value.
        nav               : float       Current NAV.

        Returns
        -------
        pd.Series   symbol → signed notional delta (positive = buy).
        """
        current_series   = pd.Series(current_notionals)
        target_notionals = target_weights * nav
        # Align indices; symbols missing from target are treated as 0 weight
        delta = target_notionals.subtract(current_series, fill_value=0.0)
        # Positions not in target_weights should be closed
        for sym, notional in current_notionals.items():
            if sym not in target_notionals.index and notional > 0:
                delta[sym] = -notional
        return delta

    def _notional_to_shares(
        self,
        symbol:   str,
        notional: float,
        price:    float,
    ) -> float:
        """
        Convert a signed notional delta to a share count.

        Parameters
        ----------
        symbol   : str
        notional : float   Signed notional (positive = buy).
        price    : float

        Returns
        -------
        float   Signed share count.  Truncated to whole shares unless
                fractional trading is enabled.
        """
        if price <= 0:
            return 0.0
        raw = notional / price
        if self._fractional:
            return round(raw, 3)   # Alpaca fractional precision = 3 dp
        else:
            return float(int(raw))  # truncate toward zero

    def _min_order_usd(self) -> float:
        """Smallest order worth sending: ``broker.min_order_usd`` if set, else the default."""
        if self._min_order_override is not None:
            return self._min_order_override
        return _MIN_ORDER_USD

    def _cancel_stop_orders(self, symbol: str) -> List[str]:
        """
        Cancel and untrack every stop leg protecting ``symbol``.

        Covers legs this process never tracked.  ``_stop_order_ids`` lives in
        memory only, so a restart forgets every stop it ever placed while the
        legs themselves stay live at Alpaca, holding the shares (measured
        2026-09-10: 537 "no tracked stop order" warnings against nine
        positions the bot believed had no stops at all).  Cancelling only the
        tracked ids leaves those shares held and the follow-up sell rejected,
        so the broker's own open sell orders for the symbol are cancelled too.

        Returns
        -------
        list[str]   Order-ids for which the cancel request succeeded.
        """
        with self._lock:
            stop_ids = list(self._stop_order_ids.pop(symbol, None) or [])

        for oid in self._broker_sell_order_ids(symbol):
            if oid not in stop_ids:
                stop_ids.append(oid)

        cancelled: List[str] = []
        for oid in stop_ids:
            try:
                if self.client.cancel_order(oid):
                    cancelled.append(oid)
            except Exception as exc:
                logger.warning(
                    "_cancel_stop_orders: cancel failed for %s leg %s: %s",
                    symbol, oid, exc,
                )
        return cancelled

    def sync_stop_orders(
        self,
        symbols: Optional[List[str]] = None,
    ) -> Dict[str, float]:
        """
        Re-adopt the protective stop legs the broker is holding right now.

        ``_stop_order_ids`` lives in memory only, so a restart forgets every
        leg this bot placed while the legs themselves stay live at Alpaca.
        Until they are adopted back, :meth:`modify_stop` has nothing to
        tighten ("no tracked stop order", 537 times on 2026-09-10) and every
        caller reading stop state — the dashboard included — reports the
        positions as unprotected when they are not.

        Parameters
        ----------
        symbols : list[str] | None   Restrict to these symbols; None scans all.

        Returns
        -------
        dict[str, float]   symbol → tightest (highest) live stop price.
        """
        try:
            open_orders = self.client.get_order_history(
                status  = "open",
                limit   = 500,
                symbols = list(symbols) if symbols else None,
            )
        except Exception as exc:
            logger.warning("sync_stop_orders: could not list open orders: %s", exc)
            return {}
        if not isinstance(open_orders, list):
            return {}

        legs:   Dict[str, List[str]] = {}
        prices: Dict[str, float]     = {}
        for order in open_orders:
            if not isinstance(order, dict) or order.get("side") != "sell":
                continue
            stop = order.get("stop_price")
            sym  = order.get("symbol")
            oid  = order.get("id")
            if not sym or not oid or stop in (None, ""):
                continue     # a take-profit leg protects nothing on the downside
            legs.setdefault(str(sym), []).append(str(oid))
            prices[str(sym)] = max(prices.get(str(sym), 0.0), float(stop))

        with self._lock:
            # Only symbols actually scanned may be cleared — a filtered call
            # says nothing about the ones it didn't ask about.
            scope = set(symbols) if symbols else set(self._stop_order_ids) | set(legs)
            for sym in scope:
                if sym in legs:
                    self._stop_order_ids[sym] = legs[sym]
                else:
                    self._stop_order_ids.pop(sym, None)

        return prices

    def sweep_stop_coverage(
        self,
        stop_prices: Dict[str, float],
    ) -> List[str]:
        """
        Put a stop back over every position the broker no longer covers.

        :meth:`modify_stop` already repairs a missing leg, but it only runs
        when a new bar arrives, and bars stop at the closing bell — which is
        the very moment a DAY-scoped bracket leg expires.  Left to that path
        the hole stays open all night and closes on the next session's first
        bar, which is exactly the window an overnight gap would exploit.

        Two broker calls for the whole book, so this is cheap enough to ride
        the 60-second reconciliation.  ``stop_prices`` carries the level the
        bot already holds for each symbol: with no new bars there is nothing
        to recompute from, and the job here is to restore protection, not to
        revise it.

        Parameters
        ----------
        stop_prices : dict[str, float]   symbol → stop level to restore.

        Returns
        -------
        list[str]   Symbols for which a replacement stop — or, when the price
                    is already through the level, a market exit — was submitted.
        """
        try:
            open_orders = self.client.get_order_history(status="open", limit=500)
            positions   = self.client.get_positions()
        except Exception as exc:
            logger.warning("sweep_stop_coverage: broker unreachable: %s", exc)
            return []
        if not isinstance(open_orders, list) or not isinstance(positions, list):
            return []

        # Everything in an "open" listing is live by definition, so unlike the
        # tracked-leg path there is no status to second-guess here.
        covered: Dict[str, float] = {}
        for order in open_orders:
            if not isinstance(order, dict) or order.get("side") != "sell":
                continue
            if order.get("stop_price") in (None, ""):
                continue      # a take-profit leg protects nothing on the downside
            sym = str(order.get("symbol") or "")
            try:
                covered[sym] = covered.get(sym, 0.0) + float(order.get("qty") or 0.0)
            except (TypeError, ValueError):
                logger.warning(
                    "sweep_stop_coverage: unreadable qty on a %s leg — "
                    "leaving the symbol to the next pass", sym,
                )
                covered[sym] = float("inf")

        repaired: List[str] = []
        market_open: Optional[bool] = None   # asked only if a stop was crossed
        for pos in positions:
            if not isinstance(pos, dict):
                continue
            sym  = str(pos.get("symbol") or "")
            stop = float(stop_prices.get(sym) or 0.0)
            if not sym or stop <= 0:
                continue
            held      = float(pos.get("qty") or 0.0)
            available = float(pos.get("qty_available", held) or 0.0)
            naked     = self._stoppable_shares(
                sym, held, available, covered.get(sym, 0.0),
            )
            if naked <= 0:
                continue

            # A level the price has already gone through cannot be restored:
            # Alpaca refuses a sell stop at or above the market (42210000).
            # Measured 2026-10-15: the GTC stops put back over AMZN and NVDA
            # at the close were gone by the 04:00 ET pre-market, both names
            # were by then trading under them, and the sweep resubmitted
            # 219.80 against a 217.49 market once a minute, logging an ERROR
            # each time while 30 NVDA shares sat with no protection at all.
            # A stop that has been crossed has, by definition, been hit, so
            # do what the stop would have done: sell at market.  But only in
            # the regular session: a broker stop never fires on an extended-
            # hours print, and a market sell queued from the pre-market would
            # go out at the open even if the open is back above the level.
            # Outside the session wait — the 60-second sweep re-judges the
            # breach on the session's own prices from the opening minute.
            # The market sell holds the shares, so the next pass sees them as
            # unavailable and submits nothing more.
            price = float(pos.get("current_price") or 0.0)
            if 0.0 < price <= stop:
                if market_open is None:
                    try:
                        market_open = bool(self.client.is_market_open())
                    except Exception as exc:
                        logger.warning(
                            "sweep_stop_coverage: market clock unreachable: %s", exc,
                        )
                        market_open = False
                if not market_open:
                    if sym not in self._breach_deferred:
                        self._breach_deferred.add(sym)
                        logger.warning(
                            "%s: %.4f of %.4f shares lost their stop and the "
                            "price %.2f is already through it (%.2f) — market "
                            "closed, exit deferred to the session",
                            sym, naked, held, price, stop,
                        )
                    continue
                self._breach_deferred.discard(sym)
                logger.warning(
                    "%s: %.4f of %.4f shares lost their stop and the price "
                    "%.2f is already through it (%.2f) — exiting at market",
                    sym, naked, held, price, stop,
                )
                if self._submit_market_order(sym, naked, "sell") is not None:
                    repaired.append(sym)
                continue

            if self._fractional_stop_deferred(sym, naked):
                continue

            logger.warning(
                "%s: %.4f of %.4f shares lost their stop — resubmitting at %.2f",
                sym, naked, held, stop,
            )
            if self._submit_stop_order(sym, naked, stop) is not None:
                repaired.append(sym)

        return repaired

    def _broker_sell_order_ids(self, symbol: str) -> List[str]:
        """
        Open SELL order-ids the broker currently holds for ``symbol``.

        This bot only ever buys to enter and sells to exit, so every live sell
        on a held symbol is a protective leg — the same reasoning
        :meth:`cancel_all_open_orders` relies on.

        A broker that cannot be reached returns an empty list: the caller then
        cancels what it tracked locally and submits the sell anyway, which is
        the pre-existing behaviour, not a worse one.
        """
        return [
            str(o["id"]) for o in self._open_sell_orders(symbol) if o.get("id")
        ]

    def _open_sell_orders(self, symbol: str) -> List[dict]:
        """
        The broker's live SELL orders for ``symbol``, as raw dicts.

        A broker that cannot be reached returns an empty list, so every caller
        degrades to the behaviour it had before it could see these orders.
        """
        try:
            open_orders = self.client.get_order_history(
                status  = "open",
                limit   = 500,
                symbols = [symbol],
            )
            return [
                o for o in open_orders
                if isinstance(o, dict) and o.get("side") == "sell"
            ]
        except Exception as exc:
            logger.warning(
                "_open_sell_orders: could not list open orders for %s: %s",
                symbol, exc,
            )
            return []

    def _reprotect_stop(
        self,
        symbol:        str,
        signal_stop:   Optional[float],
        prev_stop:     float,
        price:         float,
    ) -> float:
        """
        Stop price for the shares a reduction leaves behind.

        The remainder used to be re-protected at ``signal.stop_loss`` alone,
        which hands back every cent the trailing stop had ratcheted up: the
        strategy stop is anchored to the EMA50 in two regimes out of three, so
        it sits far below the trail.  Measured 2026-09-21, the day trims
        started working again: META's stop fell 711.06 → 664.18 and AMD's
        577.13 → 537.04 the moment each was trimmed.  Taking the higher of the
        two keeps the trim a trim — selling some shares must not loosen the
        protection on the ones kept.

        A candidate at or above the current price is refused: a sell stop
        there fires on submission, so a trim would turn itself into a full
        exit.  That only happens if the price crossed the old stop inside the
        cancel/sell window — rare, and the fallback is the strategy stop, the
        behaviour this method replaces.

        Returns
        -------
        float   Stop price to submit, or 0.0 when there is no valid one.
        """
        floor     = float(signal_stop) if signal_stop else 0.0
        candidate = max(floor, prev_stop)

        if candidate >= price:
            if floor > 0 and floor < price:
                logger.warning(
                    "%s: ratcheted stop %.2f is at or above price %.2f — "
                    "falling back to the strategy stop %.2f",
                    symbol, candidate, price, floor,
                )
                return floor
            logger.error(
                "%s: no valid stop for the remainder (strategy=%.2f  "
                "ratcheted=%.2f  price=%.2f) — shares left unprotected!",
                symbol, floor, prev_stop, price,
            )
            return 0.0

        if candidate > floor:
            logger.info(
                "%s: remainder re-protected at the ratcheted stop %.2f, "
                "not the strategy stop %.2f (%.2f kept)",
                symbol, candidate, floor, candidate - floor,
            )
        return candidate

    def _live_stop_price(self, symbol: str) -> float:
        """
        The tightest stop price currently standing under ``symbol``.

        This is where the trailing stop's ratchet actually lives.
        :meth:`main._apply_profit_trail` is stateless — it recomputes
        ``price - mult × ATR`` from scratch on every bar — so nothing in the
        strategy remembers how high the stop has climbed.  What remembers is
        the live order at the broker, because :meth:`modify_stop` refuses to
        widen one.  Read it before cancelling, or the ratchet is gone.

        Returns
        -------
        float   Highest live stop price, or 0.0 if there is none to read.
        """
        prices = [
            float(o["stop_price"])
            for o in self._open_sell_orders(symbol)
            if o.get("stop_price")
        ]
        return max(prices) if prices else 0.0

    def _free_shares(
        self,
        symbol: str,
        wanted: float,
        wait:   bool = False,
    ) -> Optional[float]:
        """
        Shares of ``symbol`` the broker will actually let a sell take.

        With ``wait`` set, polls ``qty_available`` until it covers ``wanted``
        or ``_SHARE_RELEASE_TIMEOUT`` expires — cancelling a stop returns
        before Alpaca has released the shares it was holding, and a sell fired
        into that window is rejected for insufficient quantity.  Callers that
        cancelled nothing have nothing to wait for and read the position once.

        Returns
        -------
        float | None
            Free shares — NOT capped at ``wanted``, so the caller can also use
            it as the ceiling when folding a dust remainder into the order.
            None when the broker can't be asked: the caller then keeps its own
            price-derived quantity rather than blocking the sell on a failed
            lookup.
        """
        deadline = time.monotonic() + (_SHARE_RELEASE_TIMEOUT if wait else 0.0)
        best: Optional[float] = None

        while True:
            try:
                pos = self.client.get_position(symbol)
            except Exception as exc:
                logger.warning(
                    "_free_shares: position lookup failed for %s: %s", symbol, exc
                )
                return best
            if pos is None:
                return 0.0                      # flat — nothing left to sell
            if not isinstance(pos, dict):
                return best                     # unknown → caller's own sizing

            held      = float(pos.get("qty") or 0.0)
            available = float(pos.get("qty_available", held) or 0.0)
            # Rounded DOWN to a tradeable quantity: what the broker reports is
            # a raw balance, and asking for a hair more than exists is the
            # rejection this whole method exists to avoid.
            best      = self._floor_shares(min(available, held))

            if best >= wanted or time.monotonic() >= deadline:
                return best
            time.sleep(_SHARE_RELEASE_POLL)

    def _stoppable_shares(
        self,
        symbol:    str,
        held:      float,
        available: float,
        covered:   float,
    ) -> float:
        """
        Shares that both need a stop of their own and can actually get one.

        Needing one is ``held - covered``: the shares no live stop leg stands
        in front of.  Getting one is capped by ``qty_available``, because
        Alpaca holds shares against EVERY open sell order, not just the
        protective ones.  A share already promised to a reduction sell or to a
        take-profit leg cannot back a second order: the submission is rejected
        outright ("insufficient qty available for order", which AMD and META
        both hit once a minute through the night of 2026-09-21, a queued
        after-hours trim holding one share and the stop holding the other).

        Such a share also needs no stop — it is already on its way out — so
        capping here is not protection given up, it is an order the broker was
        never going to accept.
        """
        uncovered = held - covered
        naked     = self._floor_shares(min(uncovered, available))
        if naked <= 0 and uncovered > 0:
            logger.debug(
                "%s: %.4f of %.4f shares carry no stop, but the broker holds "
                "them against another open sell — nothing to submit",
                symbol, uncovered, held,
            )
        return naked

    def _floor_shares(self, qty: float) -> float:
        """
        Largest tradeable quantity not exceeding ``qty``.

        Same precision rule as :meth:`_notional_to_shares` — whole shares, or
        3 decimals with fractional trading enabled — but always rounding DOWN,
        because this is used on quantities that must not be overshot.
        """
        if qty <= 0:
            return 0.0
        if self._fractional:
            return math.floor(qty * 1000.0) / 1000.0
        return float(int(qty))

    def _remaining_shares(
        self,
        current_notional: float,
        price:            float,
        sold_qty:         float,
    ) -> float:
        """
        Shares remaining after a reduction sell (same rounding rules as
        :meth:`_notional_to_shares`).
        """
        if price <= 0:
            return 0.0
        current_shares = current_notional / price
        remaining = current_shares - sold_qty
        if self._fractional:
            remaining = round(remaining, 3)
            return remaining if remaining >= 0.001 else 0.0
        remaining = float(int(remaining))
        return remaining if remaining >= 1.0 else 0.0

    def _fractional_stop_deferred(self, symbol: str, qty: float) -> bool:
        """
        True when a stop over ``qty`` must wait for the regular session.

        A fractional stop can only be DAY, and one submitted after the bell
        would be refused or queued into a session it was not priced for.
        Waiting costs no protection: a broker stop never fires outside the
        regular session anyway, and from the opening minute the sweep either
        places the stop or, if the open is already through it, sells.
        """
        if not _is_fractional(qty):
            return False
        try:
            market_open = bool(self.client.is_market_open())
        except Exception as exc:
            logger.warning(
                "%s: market clock unreachable, fractional stop left to the "
                "next pass: %s", symbol, exc,
            )
            return True
        if market_open:
            self._fractional_deferred.discard(symbol)
            return False
        if symbol not in self._fractional_deferred:
            self._fractional_deferred.add(symbol)
            logger.info(
                "%s: %.4f fractional shares without a stop — Alpaca takes "
                "fractional stops as DAY only, placed when the session opens",
                symbol, qty,
            )
        return True

    def _submit_stop_order(
        self,
        symbol:     str,
        qty:        float,
        stop_price: float,
        trade_id:   Optional[str] = None,
    ) -> Optional[OrderRecord]:
        """
        Submit a standalone protective stop (sell) order and track it in
        ``_stop_order_ids``.

        Used to re-protect the remaining shares after a reduction sell has
        cancelled the original bracket stop legs.  GTC so the protection
        outlives the trading day — except for a fractional quantity, which
        Alpaca accepts only as DAY: that stop dies at the bell and the
        sweep puts it back once the next session opens.
        """
        _require_alpaca_py()
        if StopOrderRequest is None:
            logger.warning(
                "_submit_stop_order: StopOrderRequest unavailable — "
                "%s remainder left without broker-side stop!", symbol,
            )
            return None

        trade_id = trade_id or str(uuid.uuid4())
        tif = AlpacaTIF.DAY if _is_fractional(qty) else AlpacaTIF.GTC
        try:
            request = StopOrderRequest(
                symbol          = symbol,
                qty             = qty,
                side            = OrderSide.SELL,
                time_in_force   = tif,
                stop_price      = round(stop_price, 2),
                client_order_id = trade_id,
            )
            order_dict = self.client.submit_order(request)
        except Exception as exc:
            logger.error(
                "_submit_stop_order: failed for %s qty=%.4f stop=%.2f: %s",
                symbol, qty, stop_price, exc,
            )
            return None

        record            = _dict_to_record(order_dict, trade_id=trade_id)
        record.stop_price = round(stop_price, 2)
        record.trade_id   = trade_id
        # Track ONLY in _stop_order_ids — protective stops must survive
        # cancel_all_open_orders() on shutdown ("stops stay, broker-side"),
        # exactly like bracket stop legs.
        with self._lock:
            self._stop_order_ids.setdefault(symbol, []).append(record.order_id)

        logger.info(
            "Protective stop re-established: %s qty=%.4f stop=%.2f (%s)",
            symbol, qty, stop_price, tif.value.upper(),
        )
        return record

    def _submit_market_order(
        self,
        symbol:          str,
        qty:             float,
        side:            str,
        time_in_force:   str           = "day",
        trade_id:        Optional[str] = None,
        client_order_id: Optional[str] = None,
    ) -> Optional[OrderRecord]:
        """
        Submit a market order via the Alpaca client.

        Parameters
        ----------
        symbol          : str
        qty             : float   Absolute share count.
        side            : str     "buy" | "sell"
        time_in_force   : str     "day" | "gtc"
        trade_id        : str | None   Logical trade this order belongs to.
        client_order_id : str | None   Broker-side id; defaults to ``trade_id``.
            Alpaca requires it to be unique across ALL orders ever submitted,
            cancelled ones included, so a retry of an order that already used
            the trade_id must pass a distinct value here.

        Returns
        -------
        OrderRecord | None
        """
        _require_alpaca_py()
        trade_id = trade_id or str(uuid.uuid4())

        try:
            request = MarketOrderRequest(
                symbol          = symbol,
                qty             = qty,
                side            = OrderSide.BUY if side == "buy" else OrderSide.SELL,
                time_in_force   = AlpacaTIF.DAY if time_in_force == "day" else AlpacaTIF.GTC,
                client_order_id = client_order_id or trade_id,
            )
            order_dict = self.client.submit_order(request)
        except Exception as exc:
            logger.error("_submit_market_order: failed for %s: %s", symbol, exc)
            return None

        record          = _dict_to_record(order_dict, trade_id=trade_id)
        record.trade_id = trade_id
        with self._lock:
            self._open_orders[record.order_id] = record

        logger.info(
            "Market %s order: %s  qty=%.4f  trade_id=%.8s…", side, symbol, qty, trade_id
        )
        return record

    def _submit_limit_order(
        self,
        symbol:        str,
        qty:           float,
        side:          str,
        limit_price:   float,
        time_in_force: str          = "day",
        trade_id:      Optional[str] = None,
    ) -> Optional[OrderRecord]:
        """
        Submit a limit order via the Alpaca client.

        Parameters
        ----------
        symbol        : str
        qty           : float
        side          : str
        limit_price   : float
        time_in_force : str
        trade_id      : str | None

        Returns
        -------
        OrderRecord | None
        """
        _require_alpaca_py()
        trade_id = trade_id or str(uuid.uuid4())

        try:
            request = LimitOrderRequest(
                symbol          = symbol,
                qty             = qty,
                side            = OrderSide.BUY if side == "buy" else OrderSide.SELL,
                time_in_force   = AlpacaTIF.DAY if time_in_force == "day" else AlpacaTIF.GTC,
                limit_price     = limit_price,
                client_order_id = trade_id,
            )
            order_dict = self.client.submit_order(request)
        except Exception as exc:
            logger.error("_submit_limit_order: failed for %s: %s", symbol, exc)
            return None

        record = _dict_to_record(order_dict, trade_id=trade_id)
        with self._lock:
            self._open_orders[record.order_id] = record
        return record

    def _schedule_cancel(
        self,
        order_id:        str,
        signal:          Signal,
        qty:             float,
        side:            str,
        retry_at_market: bool,
    ) -> None:
        """Arm the ``_LIMIT_TIMEOUT_SECS`` cancel timer for a resting order.

        Every limit order this bot places gets one — an order left resting at
        the broker is an order the next bar cannot see, and it will happily
        submit another one just like it.
        """
        timer = threading.Timer(
            _LIMIT_TIMEOUT_SECS,
            self._cancel_if_unfilled,
            args = [order_id, signal, qty, side, retry_at_market],
        )
        timer.daemon = True
        timer.start()
        with self._lock:
            self._timers[order_id] = timer

    def _cancel_if_unfilled(
        self,
        order_id:        str,
        signal:          Signal,
        qty:             float,
        side:            str,
        retry_at_market: bool,
    ) -> None:
        """
        Timer callback — fires ``_LIMIT_TIMEOUT_SECS`` after limit submission.

        If the order is still open, cancel it.  When ``retry_at_market`` is
        True, immediately retry with a market order using the same trade_id.
        """
        # Remove timer reference
        with self._lock:
            self._timers.pop(order_id, None)
            rec = self._open_orders.get(order_id)

        if rec is None or rec.status in _TERMINAL_STATUSES:
            return   # already terminal — nothing to do

        # Live status check before cancelling (order may have just filled)
        try:
            od     = self.client.get_order(order_id)
            status = _parse_status(od.get("status", ""))
            with self._lock:
                rec.status = status
            if status in _TERMINAL_STATUSES:
                return
        except Exception:
            pass   # can't reach broker; attempt cancel anyway

        logger.info(
            "Limit %s order %s unfilled after %.0fs — cancelling%s",
            side, order_id, _LIMIT_TIMEOUT_SECS,
            " (+ market retry)" if retry_at_market else "",
        )
        cancelled = self.client.cancel_order(order_id)
        if not cancelled:
            # The order likely filled in the race window — do NOT mark it
            # CANCELLED (the fill event / refresh will set the true status)
            # and do NOT fire a market retry, which would duplicate the fill.
            logger.warning(
                "Cancel failed for %s — order may have just filled; "
                "skipping market retry, awaiting fill/refresh status.",
                order_id,
            )
            return

        with self._lock:
            rec.status = OrderStatus.CANCELLED

        if retry_at_market:
            # Same trade_id so signal→fill linking is preserved, but a
            # DIFFERENT client_order_id: Alpaca requires that id to be unique
            # across every order ever submitted, cancelled ones included, so
            # re-using the cancelled limit's id had this retry rejected
            # 40010001 "client_order_id must be unique" every single time it
            # fired (8 times on 2026-09-11 alone).  The market fallback for
            # sells and closes has never actually reached the broker.
            self._submit_market_order(
                symbol          = signal.symbol,
                qty             = qty,
                side            = side,
                trade_id        = rec.trade_id,
                client_order_id = f"{rec.trade_id}-mkt",
            )


# ─────────────────────────────────────────────────────────────────────────────
# Module-level helpers
# ─────────────────────────────────────────────────────────────────────────────

def _require_alpaca_py() -> None:
    if not _ALPACA_AVAILABLE:
        raise RuntimeError(
            "alpaca-py is not installed.\n"
            "Install it with:  pip install alpaca-py"
        )


def _parse_status(status_str: str) -> OrderStatus:
    """Map an Alpaca order status string to an OrderStatus enum value."""
    return _STATUS_MAP.get(status_str.lower(), OrderStatus.PENDING_NEW)


def _dict_to_record(order_dict: dict, trade_id: str = "") -> OrderRecord:
    """Convert an Alpaca order dict (from AlpacaClient) to an OrderRecord."""
    submitted_at = order_dict.get("submitted_at")
    filled_at    = order_dict.get("filled_at")
    return OrderRecord(
        order_id         = str(order_dict.get("id", "")),
        client_order_id  = str(order_dict.get("client_order_id") or trade_id),
        symbol           = str(order_dict.get("symbol", "")),
        side             = str(order_dict.get("side", "")),
        quantity         = float(order_dict.get("qty") or 0),
        order_type       = str(order_dict.get("order_type", "limit")),
        limit_price      = order_dict.get("limit_price"),
        time_in_force    = str(order_dict.get("time_in_force", "day")),
        status           = _parse_status(str(order_dict.get("status", ""))),
        submitted_at     = (
            pd.Timestamp(submitted_at).to_pydatetime()
            if submitted_at else utcnow()
        ),
        filled_at        = (
            pd.Timestamp(filled_at).to_pydatetime() if filled_at else None
        ),
        filled_avg_price = order_dict.get("filled_avg_price"),
        filled_qty       = float(order_dict.get("filled_qty") or 0),
        stop_price       = order_dict.get("stop_price"),
        trade_id         = trade_id,
    )
