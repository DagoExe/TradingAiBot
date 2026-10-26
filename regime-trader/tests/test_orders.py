"""
tests/test_orders.py
====================
Unit and integration tests for :class:`~broker.order_executor.OrderExecutor`
and :class:`~broker.position_tracker.PositionTracker`.

Test scope (OrderExecutor)
--------------------------
* execute_signal() generates correct buy/sell orders from weight deltas.
* Orders below rebalance_threshold are NOT submitted.
* Rejected orders (risk manager) are recorded but not submitted.
* cancel_order() calls broker client cancel endpoint.
* cancel_all_open_orders() cancels every tracked open order.
* refresh_order_statuses() updates local records from broker.

Test scope (PositionTracker)
----------------------------
* sync() correctly parses Alpaca position dicts.
* update_prices() recomputes market_value and unrealised_pl.
* get_weights() returns NAV-normalised weight Series.
* get_metrics() returns correct gross exposure and leverage.
"""

from __future__ import annotations

from timeutils import utcnow

import datetime
import threading
import uuid
from typing import Optional
from unittest.mock import MagicMock, patch, call

import pandas as pd
import pytest

from broker.alpaca_client import AlpacaClient
from broker.order_executor import OrderExecutor, OrderRecord, OrderStatus, _MIN_ORDER_USD
from broker.position_tracker import PositionTracker, Position, PortfolioMetrics
from core.risk_manager import RiskManager
from core.hmm_engine import VolRegime, RegimeState
from core.regime_strategies import Direction, Signal


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_signal(
    symbol:           str   = "SPY",
    direction:        Direction = Direction.LONG,
    position_size_pct: float   = 0.20,
    entry_price:      float   = 100.0,
    stop_loss:        float   = 95.0,
    take_profit:      float   = None,
    confidence:       float   = 0.80,
    leverage:         float   = 1.0,
) -> Signal:
    """Factory for a minimal Signal with sensible defaults."""
    mock_regime = MagicMock(spec=RegimeState)
    mock_regime.state_id         = 1
    mock_regime.probability      = confidence
    mock_regime.is_confirmed     = True
    mock_regime.regime_name      = VolRegime.LOW

    return Signal(
        symbol            = symbol,
        direction         = direction,
        confidence        = confidence,
        entry_price       = entry_price,
        stop_loss         = stop_loss,
        take_profit       = take_profit,
        position_size_pct = position_size_pct,
        leverage          = leverage,
        regime_id         = 1,
        regime_name       = "LOW",
        regime_probability= confidence,
        timestamp         = pd.Timestamp("2024-01-15 14:30:00", tz="UTC"),
        reasoning         = "Test signal",
        strategy_name     = "TestStrategy",
    )


def _make_order_dict(
    symbol:      str   = "SPY",
    order_id:    str   = None,
    trade_id:    str   = None,
    side:        str   = "buy",
    qty:         float = 10.0,
    status:      str   = "new",
    limit_price: float = 100.1,
) -> dict:
    """Return a minimal Alpaca order-dict as produced by AlpacaClient."""
    return {
        "id":               order_id or str(uuid.uuid4()),
        "client_order_id":  trade_id or str(uuid.uuid4()),
        "symbol":           symbol,
        "side":             side,
        "qty":              str(qty),
        "order_type":       "limit",
        "limit_price":      str(limit_price),
        "time_in_force":    "day",
        "status":           status,
        "submitted_at":     "2024-01-15T14:30:00Z",
        "filled_at":        None,
        "filled_avg_price": None,
        "filled_qty":       "0",
        "stop_price":       None,
        "legs":             None,
    }


def _make_alpaca_position(
    symbol:      str   = "SPY",
    qty:         float = 10.0,
    avg_entry:   float = 95.0,
    current_price: float = 100.0,
    qty_available: Optional[float] = None,
) -> dict:
    """
    Return a minimal Alpaca position dict as produced by AlpacaClient.

    ``qty_available`` defaults to the full quantity; pass it explicitly to
    model shares the broker is holding against an open sell order.
    """
    mv  = qty * current_price
    cb  = qty * avg_entry
    upl = mv - cb
    return {
        "symbol":          symbol,
        "qty":             str(qty),
        "avg_entry_price": str(avg_entry),
        "current_price":   str(current_price),
        "market_value":    str(mv),
        "unrealized_pl":   str(upl),
        "unrealized_plpc": str(upl / max(cb, 1)),
        "side":            "long",
        "qty_available":   str(qty if qty_available is None else qty_available),
    }


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_alpaca_client() -> MagicMock:
    """A MagicMock standing in for AlpacaClient."""
    client = MagicMock(spec=AlpacaClient)
    return client


@pytest.fixture
def risk_manager() -> RiskManager:
    # RiskManager reads from config["risk"] sub-section (no initial_equity param)
    config = {
        "risk": {
            "max_risk_per_trade":    0.01,
            "max_exposure":          0.80,
            "max_leverage":          1.25,
            "max_single_position":   0.15,
            "max_concurrent":        5,
            "max_daily_trades":      20,
            "daily_dd_reduce":       0.02,
            "daily_dd_halt":         0.03,
            "weekly_dd_reduce":      0.05,
            "weekly_dd_halt":        0.07,
            "max_dd_from_peak":      0.10,
        }
    }
    return RiskManager(config)


@pytest.fixture
def order_executor(mock_alpaca_client, risk_manager) -> OrderExecutor:
    config = {
        "broker":   {"timeframe": "1Day", "use_bracket_orders": False},
        "strategy": {"rebalance_threshold": 0.01},  # 1% threshold for easy testing
    }
    return OrderExecutor(mock_alpaca_client, risk_manager, config)


@pytest.fixture
def position_tracker(mock_alpaca_client) -> PositionTracker:
    return PositionTracker(mock_alpaca_client, config={})


# ---------------------------------------------------------------------------
# OrderExecutor tests
# ---------------------------------------------------------------------------

class TestOrderExecutorSignalExecution:

    def test_execute_signal_creates_buy_order(
        self, order_executor, mock_alpaca_client
    ):
        """execute_signal() submits a buy order when no current position and direction=LONG."""
        signal    = _make_signal(direction=Direction.LONG, position_size_pct=0.20)
        price     = 100.0
        nav       = 100_000.0
        trade_id  = str(uuid.uuid4())
        order_d   = _make_order_dict(symbol="SPY", side="buy")

        mock_alpaca_client.submit_order.return_value = order_d

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.LimitOrderRequest", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock(DAY="day")), \
             patch("broker.order_executor.OrderSide", MagicMock(BUY="buy", SELL="sell")):
            records = order_executor.execute_signal(
                signal            = signal,
                current_prices    = {"SPY": price},
                current_positions = {},
                portfolio_nav     = nav,
            )

        assert len(records) == 1
        assert records[0].symbol == "SPY"
        assert records[0].side   == "buy"

    def test_no_orders_below_rebalance_threshold(
        self, mock_alpaca_client, risk_manager
    ):
        """
        For an EXISTING position, a weight delta smaller than
        rebalance_threshold submits no orders (anti-churn gate).
        """
        # Use a high rebalance threshold (50%) so any normal delta is below it
        config = {
            "broker":   {"use_bracket_orders": False},
            "strategy": {"rebalance_threshold": 0.50},
            "risk":     {},
        }
        executor = OrderExecutor(mock_alpaca_client, risk_manager, config)
        signal   = _make_signal(position_size_pct=0.20)  # 20% target
        # Existing 15k → delta 5k = 33% of the position < 50% threshold → skip

        records = executor.execute_signal(
            signal            = signal,
            current_prices    = {"SPY": 100.0},
            current_positions = {"SPY": 15_000.0},
            portfolio_nav     = 100_000.0,
        )

        assert records == []
        mock_alpaca_client.submit_order.assert_not_called()

    def test_full_exit_always_clears_the_threshold(
        self, mock_alpaca_client, risk_manager
    ):
        """Selling a position out entirely is never "too small to bother with".

        Measured against NAV it was: five positions at ~9% of NAV each
        against a 10% threshold meant a complete exit scored 9.1% and got
        skipped, so no reduction could fire in any market (2026-09-11).
        Against the position it is 100% by definition.
        """
        config = {
            "broker":   {"use_bracket_orders": False},
            "strategy": {"rebalance_threshold": 0.10},
            "risk":     {},
        }
        executor = OrderExecutor(mock_alpaca_client, risk_manager, config)
        mock_alpaca_client.submit_order.return_value = _make_order_dict(side="sell")

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.LimitOrderRequest", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()), \
             patch("broker.order_executor.OrderSide", MagicMock()):
            records = executor.execute_signal(
                signal            = _make_signal(direction=Direction.FLAT),
                current_prices    = {"SPY": 100.0},
                current_positions = {"SPY": 9_000.0},     # 9% of NAV
                portfolio_nav     = 100_000.0,
            )

        assert len(records) == 1
        assert records[0].side == "sell"

    def test_drift_is_measured_against_the_position_not_nav(
        self, mock_alpaca_client, risk_manager
    ):
        """A 12%-off position is traded even though it is 6% of NAV."""
        config = {
            "broker":   {"use_bracket_orders": False},
            "strategy": {"rebalance_threshold": 0.10},
            "risk":     {},
        }
        executor = OrderExecutor(mock_alpaca_client, risk_manager, config)
        mock_alpaca_client.submit_order.return_value = _make_order_dict(side="sell")

        # Held 50k, target 44k → delta 6k: 6% of NAV (old rule: skip),
        # 12% of the position (new rule: trade).
        signal = _make_signal(position_size_pct=0.44, stop_loss=95.0)
        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.LimitOrderRequest", MagicMock()), \
             patch("broker.order_executor.StopOrderRequest", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()), \
             patch("broker.order_executor.OrderSide", MagicMock()):
            records = executor.execute_signal(
                signal            = signal,
                current_prices    = {"SPY": 100.0},
                current_positions = {"SPY": 50_000.0},
                portfolio_nav     = 100_000.0,
            )

        assert records and records[0].side == "sell"

    def test_dashboard_trim_price_is_the_price_the_executor_acts_on(
        self, mock_alpaca_client, risk_manager
    ):
        """The price the panel promises must be the one that actually trims.

        The dashboard computes it from the threshold formula; the executor
        applies the threshold. If the two ever drift apart the panel starts
        announcing trims that never happen.
        """
        import main

        trader = object.__new__(main.LiveTrader)
        trader._rebalance_threshold = 0.10
        trim_at = trader._trim_above_price(9_000.0, 100.0)   # $100/share

        config = {
            "broker":   {"use_bracket_orders": False},
            "strategy": {"rebalance_threshold": 0.10},
            "risk":     {},
        }
        executor = OrderExecutor(mock_alpaca_client, risk_manager, config)
        mock_alpaca_client.submit_order.return_value = _make_order_dict(side="sell")
        signal = _make_signal(position_size_pct=0.09)        # target $9,000 of $100k

        def _run(price):
            with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
                 patch("broker.order_executor.LimitOrderRequest", MagicMock()), \
                 patch("broker.order_executor.StopOrderRequest", MagicMock()), \
                 patch("broker.order_executor.AlpacaTIF", MagicMock()), \
                 patch("broker.order_executor.OrderSide", MagicMock()):
                return executor.execute_signal(
                    signal            = signal,
                    current_prices    = {"SPY": price},
                    current_positions = {"SPY": 100.0 * price},   # 100 shares
                    portfolio_nav     = 100_000.0,
                )

        assert _run(trim_at) != [], "at the announced price the trim must fire"
        assert _run(trim_at * 0.99) == [], "below it, nothing should happen"

    def test_small_drift_on_a_large_position_still_skipped(
        self, mock_alpaca_client, risk_manager
    ):
        """The anti-churn purpose survives: 4% off target is left alone."""
        config = {
            "broker":   {"use_bracket_orders": False},
            "strategy": {"rebalance_threshold": 0.10},
            "risk":     {},
        }
        executor = OrderExecutor(mock_alpaca_client, risk_manager, config)

        records = executor.execute_signal(
            signal            = _make_signal(position_size_pct=0.48),
            current_prices    = {"SPY": 100.0},
            current_positions = {"SPY": 50_000.0},     # target 48k → 4% drift
            portfolio_nav     = 100_000.0,
        )

        assert records == []
        mock_alpaca_client.submit_order.assert_not_called()

    def test_sub_share_trim_rounds_up_instead_of_vanishing(
        self, mock_alpaca_client, risk_manager
    ):
        """A trim worth less than one share must sell one, not nothing.

        Measured 2026-09-21: META held 4 shares at $742 and sat 17% above
        target.  The trim asked for 0.69 shares, int() made it 0, and
        execute_signal returned empty — silently, every five minutes, for
        days, while the dashboard kept promising the sale.
        """
        config = {
            "broker":   {"use_bracket_orders": False},
            "strategy": {"rebalance_threshold": 0.10},
            "risk":     {},
        }
        executor = OrderExecutor(mock_alpaca_client, risk_manager, config)
        mock_alpaca_client.submit_order.return_value = _make_order_dict(side="sell")

        # 4 shares at $750 = $3,000 held, target $2,550 → 15% drift, 0.6 shares
        signal    = _make_signal(position_size_pct=0.0255, stop_loss=700.0)
        limit_req = MagicMock()
        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.LimitOrderRequest", limit_req), \
             patch("broker.order_executor.StopOrderRequest", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()), \
             patch("broker.order_executor.OrderSide", MagicMock()):
            records = executor.execute_signal(
                signal            = signal,
                current_prices    = {"SPY": 750.0},
                current_positions = {"SPY": 3_000.0},
                portfolio_nav     = 100_000.0,
            )

        assert records, "a 15%-over-target position must not be left alone"
        assert records[0].side == "sell"
        # The record echoes the mocked broker reply, so read what was ASKED.
        assert limit_req.call_args.kwargs["qty"] == 1.0

    def test_sub_share_trim_never_flattens_a_one_share_position(
        self, mock_alpaca_client, risk_manager
    ):
        """Rounding up stops short of selling the last share.

        Trimming 1 share down to 0.8 is not a trim, it is a full exit the
        strategy never asked for.  A genuine exit arrives as a target of
        zero and clears the floor on its own.
        """
        config = {
            "broker":   {"use_bracket_orders": False},
            "strategy": {"rebalance_threshold": 0.10},
            "risk":     {},
        }
        executor = OrderExecutor(mock_alpaca_client, risk_manager, config)

        # 1 share at $750 held, target $600 → 20% drift, 0.2 shares
        records = executor.execute_signal(
            signal            = _make_signal(position_size_pct=0.006, stop_loss=700.0),
            current_prices    = {"SPY": 750.0},
            current_positions = {"SPY": 750.0},
            portfolio_nav     = 100_000.0,
        )

        assert records == []
        mock_alpaca_client.submit_order.assert_not_called()

    def test_sub_share_top_up_is_not_rounded_up(
        self, mock_alpaca_client, risk_manager
    ):
        """Only sells round up. Rounding a buy up adds risk nobody sized for."""
        config = {
            "broker":   {"use_bracket_orders": False},
            "strategy": {"rebalance_threshold": 0.10},
            "risk":     {},
        }
        executor = OrderExecutor(mock_alpaca_client, risk_manager, config)

        # 4 shares at $750 = $3,000 held, target $3,450 → +0.6 shares
        records = executor.execute_signal(
            signal            = _make_signal(position_size_pct=0.0345, stop_loss=700.0),
            current_prices    = {"SPY": 750.0},
            current_positions = {"SPY": 3_000.0},
            portfolio_nav     = 100_000.0,
        )

        assert records == []
        mock_alpaca_client.submit_order.assert_not_called()

    def test_opening_from_flat_ignores_rebalance_threshold(
        self, mock_alpaca_client, risk_manager
    ):
        """
        An opening trade from a flat book must NOT be blocked by the
        rebalance threshold — risk-capped sizes (e.g. 5% after the gap-risk
        cap) are routinely below it and would otherwise never be opened.
        """
        config = {
            "broker":   {"use_bracket_orders": False},
            "strategy": {"rebalance_threshold": 0.10},
            "risk":     {},
        }
        executor = OrderExecutor(mock_alpaca_client, risk_manager, config)
        signal   = _make_signal(position_size_pct=0.05)  # 5% target, flat book
        mock_alpaca_client.submit_order.return_value = _make_order_dict()

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.LimitOrderRequest", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock(DAY="day")), \
             patch("broker.order_executor.OrderSide", MagicMock(BUY="buy", SELL="sell")):
            records = executor.execute_signal(
                signal            = signal,
                current_prices    = {"SPY": 100.0},
                current_positions = {},
                portfolio_nav     = 100_000.0,
            )

        assert len(records) == 1, "5% opening trade must be submitted from flat"

    def test_flat_signal_submits_sell(
        self, order_executor, mock_alpaca_client
    ):
        """Direction.FLAT with existing position → sell order submitted."""
        signal   = _make_signal(direction=Direction.FLAT, position_size_pct=0.0)
        order_d  = _make_order_dict(symbol="SPY", side="sell")
        mock_alpaca_client.submit_order.return_value = order_d

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.LimitOrderRequest", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock(DAY="day")), \
             patch("broker.order_executor.OrderSide", MagicMock(BUY="buy", SELL="sell")):
            records = order_executor.execute_signal(
                signal            = signal,
                current_prices    = {"SPY": 100.0},
                current_positions = {"SPY": 20_000.0},   # existing position
                portfolio_nav     = 100_000.0,
            )

        assert len(records) == 1
        assert records[0].side == "sell"

    def test_unknown_price_skips_order(self, order_executor, mock_alpaca_client):
        """No price available → order skipped, broker not called."""
        signal = _make_signal(symbol="NOPRICE")

        records = order_executor.execute_signal(
            signal            = signal,
            current_prices    = {},               # empty price dict
            current_positions = {},
            portfolio_nav     = 100_000.0,
        )

        assert records == []
        mock_alpaca_client.submit_order.assert_not_called()

    def test_order_record_stored_in_open_orders(
        self, order_executor, mock_alpaca_client
    ):
        """After submission the OrderRecord appears in executor.open_orders."""
        order_d  = _make_order_dict(symbol="SPY", side="buy")
        mock_alpaca_client.submit_order.return_value = order_d
        signal   = _make_signal(position_size_pct=0.20)

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.LimitOrderRequest", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock(DAY="day")), \
             patch("broker.order_executor.OrderSide", MagicMock(BUY="buy", SELL="sell")):
            records = order_executor.execute_signal(
                signal            = signal,
                current_prices    = {"SPY": 100.0},
                current_positions = {},
                portfolio_nav     = 100_000.0,
            )

        assert len(records) == 1
        oid = records[0].order_id
        assert oid in order_executor.open_orders

    def test_trade_id_propagated_to_record(
        self, order_executor, mock_alpaca_client
    ):
        """trade_id generated by execute_signal is set on the OrderRecord."""
        captured_trade_id = {}

        def fake_submit_order(request):
            tid = request.client_order_id if hasattr(request, "client_order_id") else str(uuid.uuid4())
            captured_trade_id["id"] = tid
            return _make_order_dict(trade_id=tid)

        mock_alpaca_client.submit_order.side_effect = fake_submit_order

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.LimitOrderRequest") as MockReq, \
             patch("broker.order_executor.AlpacaTIF", MagicMock(DAY="day")), \
             patch("broker.order_executor.OrderSide", MagicMock(BUY="buy", SELL="sell")):

            # Make LimitOrderRequest pass through client_order_id
            MockReq.side_effect = lambda **kw: MagicMock(client_order_id=kw.get("client_order_id"))

            records = order_executor.execute_signal(
                signal            = _make_signal(position_size_pct=0.20),
                current_prices    = {"SPY": 100.0},
                current_positions = {},
                portfolio_nav     = 100_000.0,
            )

        assert len(records) == 1
        assert records[0].trade_id != ""

    def test_below_min_notional_skips_order(
        self, order_executor, mock_alpaca_client
    ):
        """
        If the computed notional is below _MIN_ORDER_USD the order is skipped.
        We simulate a tiny NAV so the target notional is below $100.
        """
        signal  = _make_signal(position_size_pct=0.001)   # 0.1% of very small NAV
        records = order_executor.execute_signal(
            signal            = signal,
            current_prices    = {"SPY": 100.0},
            current_positions = {},
            portfolio_nav     = 500.0,   # 0.1% × 500 = $0.50 < $100 minimum
        )
        assert records == []
        mock_alpaca_client.submit_order.assert_not_called()


class TestOrderExecutorCancellation:

    def test_cancel_order_calls_client(
        self, order_executor, mock_alpaca_client
    ):
        """cancel_order(id) delegates to client.cancel_order(id)."""
        oid = str(uuid.uuid4())
        # Inject a fake open order
        order_executor._open_orders[oid] = OrderRecord(
            order_id         = oid,
            client_order_id  = str(uuid.uuid4()),
            symbol           = "SPY",
            side             = "buy",
            quantity         = 10.0,
            order_type       = "limit",
            limit_price      = 100.1,
            time_in_force    = "day",
            status           = OrderStatus.NEW,
            submitted_at     = utcnow(),
            trade_id         = str(uuid.uuid4()),
        )
        mock_alpaca_client.cancel_order.return_value = True

        result = order_executor.cancel_order(oid)

        mock_alpaca_client.cancel_order.assert_called_once_with(oid)
        assert result is True
        assert order_executor._open_orders[oid].status == OrderStatus.CANCELLED

    def test_cancel_all_open_orders(
        self, order_executor, mock_alpaca_client
    ):
        """cancel_all_open_orders() cancels every open entry (buy) order,
        asking the broker directly rather than the local cache."""
        oids = [str(uuid.uuid4()) for _ in range(3)]
        mock_alpaca_client.get_order_history.return_value = [
            {"id": oid, "side": "buy"} for oid in oids
        ]
        mock_alpaca_client.cancel_order.return_value = True

        cancelled = order_executor.cancel_all_open_orders()

        mock_alpaca_client.get_order_history.assert_called_once_with(
            status="open", limit=500
        )
        assert sorted(cancelled) == sorted(oids)
        assert mock_alpaca_client.cancel_order.call_count == 3

    def test_cancel_all_open_orders_spares_protective_sell_legs(
        self, order_executor, mock_alpaca_client
    ):
        """A live 'sell' order is always a protective stop/take-profit leg for
        this long-only bot — cancel_all_open_orders() must never touch it,
        even if the local _open_orders cache is stale (measured 2026-09-09:
        a stalled fill stream left long-filled entries looking 'open' locally,
        and a cancel-by-local-cache approach reached the stops protecting
        real positions)."""
        entry_id, stop_id = str(uuid.uuid4()), str(uuid.uuid4())
        mock_alpaca_client.get_order_history.return_value = [
            {"id": entry_id, "side": "buy"},
            {"id": stop_id, "side": "sell"},
        ]
        mock_alpaca_client.cancel_order.return_value = True

        cancelled = order_executor.cancel_all_open_orders()

        assert cancelled == [entry_id]
        mock_alpaca_client.cancel_order.assert_called_once_with(entry_id)

    def test_cancel_all_open_orders_broker_error_cancels_nothing(
        self, order_executor, mock_alpaca_client
    ):
        """If the broker can't even be asked what's open, cancel nothing —
        guessing from stale local state is the failure mode being fixed."""
        mock_alpaca_client.get_order_history.side_effect = RuntimeError("timeout")

        cancelled = order_executor.cancel_all_open_orders()

        assert cancelled == []
        mock_alpaca_client.cancel_order.assert_not_called()

    def test_cancel_already_filled_is_noop(
        self, order_executor, mock_alpaca_client
    ):
        """A FILLED order is a terminal state and is not re-cancelled."""
        oid = str(uuid.uuid4())
        order_executor._open_orders[oid] = OrderRecord(
            order_id        = oid,
            client_order_id = str(uuid.uuid4()),
            symbol          = "SPY",
            side            = "buy",
            quantity        = 10.0,
            order_type      = "limit",
            limit_price     = 100.0,
            time_in_force   = "day",
            status          = OrderStatus.FILLED,       # terminal
            submitted_at    = utcnow(),
            trade_id        = str(uuid.uuid4()),
        )
        # open_orders property filters out terminal statuses
        cancelled = order_executor.cancel_all_open_orders()
        assert cancelled == []
        mock_alpaca_client.cancel_order.assert_not_called()


class TestOrderExecutorModifyStop:

    def test_modify_stop_tightens(self, order_executor, mock_alpaca_client):
        """modify_stop() with a higher stop price (tighter) is accepted."""
        symbol   = "SPY"
        stop_oid = "stop-oid-123"
        order_executor._stop_order_ids[symbol] = [stop_oid]

        # Broker returns current stop at 95.0; we're tightening to 97.0
        mock_alpaca_client.get_order.return_value = {"stop_price": "95.0"}

        # _rest_client is a private instance attribute; wire it up on the mock
        # so the internal _with_retry(self._rest_client.replace_order_by_id, ...)
        # call chain succeeds.
        mock_rest = MagicMock()
        mock_alpaca_client._rest_client = mock_rest
        mock_alpaca_client._ensure_connected = MagicMock()
        mock_alpaca_client._with_retry = MagicMock(return_value=None)

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.ReplaceOrderRequest", MagicMock()):
            result = order_executor.modify_stop(symbol, new_stop=97.0)

        assert result is True

    def test_modify_stop_widening_rejected(self, order_executor, mock_alpaca_client):
        """modify_stop() with a lower stop price (widening) is rejected silently."""
        symbol   = "SPY"
        stop_oid = "stop-oid-456"
        order_executor._stop_order_ids[symbol] = [stop_oid]

        # Broker returns current stop at 95.0; we're trying to widen to 90.0
        mock_alpaca_client.get_order.return_value = {"stop_price": "95.0"}

        with patch("broker.order_executor._ALPACA_AVAILABLE", True):
            result = order_executor.modify_stop(symbol, new_stop=90.0)

        assert result is False
        # replace_order_by_id should never be called for a widening request
        mock_alpaca_client._with_retry.assert_not_called()

    def test_modify_stop_no_tracked_order_returns_false(
        self, order_executor, mock_alpaca_client
    ):
        """modify_stop() returns False when no stop order is tracked for the symbol."""
        with patch("broker.order_executor._ALPACA_AVAILABLE", True):
            result = order_executor.modify_stop("NOSYMBOL", new_stop=50.0)
        assert result is False

    def test_modify_stop_tracks_the_replacement_order_id(
        self, order_executor, mock_alpaca_client
    ):
        """
        Alpaca's replace_order_by_id cancels the old leg and issues a new
        order id.  modify_stop() must start tracking it, or the next cycle
        finds a dead id, undercounts coverage, and plants a redundant stop
        over shares this leg already protects.
        """
        symbol  = "SPY"
        old_oid = "stop-oid-old"
        new_oid = "stop-oid-new"
        order_executor._stop_order_ids[symbol] = [old_oid]

        mock_alpaca_client.get_order.return_value = {"stop_price": "95.0"}
        mock_alpaca_client._rest_client      = MagicMock()
        mock_alpaca_client._ensure_connected = MagicMock()
        mock_alpaca_client._with_retry       = MagicMock(return_value="raw-replaced-order")
        mock_alpaca_client._order_to_dict.return_value = {"id": new_oid}
        mock_alpaca_client.get_position.return_value   = None  # skip _cover_naked_shares

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.ReplaceOrderRequest", MagicMock()):
            result = order_executor.modify_stop(symbol, new_stop=97.0)

        assert result is True
        assert order_executor._stop_order_ids[symbol] == [new_oid]


class TestModifyStopCoversNakedShares:
    """
    A bracket stop leg inherits the parent's DAY time-in-force, so it expires
    at the bell while the shares live on, and Alpaca has no per-leg TIF to fix
    that at source.  modify_stop() must therefore notice shares that no live
    leg covers and put a stop over them — the gap that left QQQ unprotected
    for a day and a half and clipped the 2026-09-17 GOOGL and AMZN add-ons.
    """

    def test_tops_up_the_tranche_no_leg_covers(
        self, order_executor, mock_alpaca_client
    ):
        """42 shares held, one live leg over 23 → a stop for the other 19."""
        order_executor._stop_order_ids["GOOGL"] = ["leg-23"]
        mock_alpaca_client.get_order.return_value = {
            "stop_price": "341.81", "qty": "23", "status": "new",
        }
        mock_alpaca_client.get_position.return_value = _make_alpaca_position(
            symbol="GOOGL", qty=42, avg_entry=344.0, current_price=353.0,
        )
        mock_alpaca_client.submit_order.return_value = _make_order_dict(
            order_id="new-stop", side="sell",
        )
        mock_alpaca_client._rest_client   = MagicMock()
        mock_alpaca_client._ensure_connected = MagicMock()
        mock_alpaca_client._with_retry    = MagicMock(return_value=None)

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.ReplaceOrderRequest", MagicMock()), \
             patch("broker.order_executor.StopOrderRequest") as stop_req, \
             patch("broker.order_executor.OrderSide", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()):
            ok = order_executor.modify_stop("GOOGL", new_stop=345.0)

        assert ok is True
        assert stop_req.call_args.kwargs["qty"] == 19

    def test_level_above_the_market_is_not_submitted(
        self, order_executor, mock_alpaca_client
    ):
        """
        The NVDA restart of 2026-10-15: a level from yesterday's close against
        a lower pre-market price.  Alpaca refuses it, so send nothing and
        report no change — the tracked stop stays as it was.
        """
        mock_alpaca_client.get_position.return_value = _make_alpaca_position(
            symbol="NVDA", qty=30, avg_entry=220.17, current_price=217.30,
        )

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.StopOrderRequest") as stop_req, \
             patch("broker.order_executor.OrderSide", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()):
            ok = order_executor.modify_stop("NVDA", new_stop=218.60)

        assert ok is False
        stop_req.assert_not_called()
        mock_alpaca_client.submit_order.assert_not_called()

    def test_expired_leg_protects_nothing(
        self, order_executor, mock_alpaca_client
    ):
        """A tracked but expired leg covers no shares: the whole lot is re-stopped."""
        order_executor._stop_order_ids["QQQ"] = ["leg-expired"]
        mock_alpaca_client.get_order.return_value = {
            "stop_price": "699.90", "qty": "10", "status": "expired",
        }
        mock_alpaca_client.get_position.return_value = _make_alpaca_position(
            symbol="QQQ", qty=10, avg_entry=703.96, current_price=721.09,
        )
        mock_alpaca_client.submit_order.return_value = _make_order_dict(
            order_id="new-stop", side="sell",
        )
        mock_alpaca_client._rest_client   = MagicMock()
        mock_alpaca_client._ensure_connected = MagicMock()
        mock_alpaca_client._with_retry    = MagicMock(return_value=None)

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.ReplaceOrderRequest", MagicMock()), \
             patch("broker.order_executor.StopOrderRequest") as stop_req, \
             patch("broker.order_executor.OrderSide", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()):
            ok = order_executor.modify_stop("QQQ", new_stop=702.77)

        assert ok is True
        assert stop_req.call_args.kwargs["qty"] == 10

    def test_fully_covered_position_gets_no_second_stop(
        self, order_executor, mock_alpaca_client
    ):
        """Every share already behind a live leg → nothing new is submitted."""
        order_executor._stop_order_ids["SPY"] = ["leg-11"]
        mock_alpaca_client.get_order.return_value = {
            "stop_price": "754.99", "qty": "11", "status": "new",
        }
        mock_alpaca_client.get_position.return_value = _make_alpaca_position(
            symbol="SPY", qty=11, avg_entry=753.0, current_price=763.0,
        )
        mock_alpaca_client._rest_client   = MagicMock()
        mock_alpaca_client._ensure_connected = MagicMock()
        mock_alpaca_client._with_retry    = MagicMock(return_value=None)

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.ReplaceOrderRequest", MagicMock()), \
             patch("broker.order_executor.StopOrderRequest") as stop_req, \
             patch("broker.order_executor.OrderSide", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()):
            order_executor.modify_stop("SPY", new_stop=760.0)

        stop_req.assert_not_called()

    def test_untracked_broker_leg_is_adopted_not_duplicated(
        self, order_executor, mock_alpaca_client
    ):
        """
        A restart forgets the legs the broker still holds.  Those must be
        adopted before counting coverage, or every restart would stack a
        second stop on top of a position that already had one.
        """
        assert "NVDA" not in order_executor._stop_order_ids
        mock_alpaca_client.get_order_history.return_value = [
            {"id": "live-leg", "symbol": "NVDA", "side": "sell", "stop_price": "211.42"},
        ]
        mock_alpaca_client.get_order.return_value = {
            "stop_price": "211.42", "qty": "32", "status": "new",
        }
        mock_alpaca_client.get_position.return_value = _make_alpaca_position(
            symbol="NVDA", qty=32, avg_entry=214.22, current_price=221.59,
        )
        mock_alpaca_client._rest_client   = MagicMock()
        mock_alpaca_client._ensure_connected = MagicMock()
        mock_alpaca_client._with_retry    = MagicMock(return_value=None)

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.ReplaceOrderRequest", MagicMock()), \
             patch("broker.order_executor.StopOrderRequest") as stop_req, \
             patch("broker.order_executor.OrderSide", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()):
            ok = order_executor.modify_stop("NVDA", new_stop=215.0)

        assert ok is True
        assert order_executor._stop_order_ids["NVDA"] == ["live-leg"]
        stop_req.assert_not_called()

    def test_unreadable_leg_defers_the_top_up(
        self, order_executor, mock_alpaca_client
    ):
        """
        A leg the broker won't describe may be protecting shares or may be
        long dead.  Guessing either way is worse than waiting a cycle, so no
        stop is submitted on an incomplete count.
        """
        order_executor._stop_order_ids["TSLA"] = ["leg-a", "leg-b"]
        mock_alpaca_client.get_order.side_effect = [
            RuntimeError("broker timeout"),
            {"stop_price": "352.89", "qty": "8", "status": "new"},
        ]
        mock_alpaca_client.get_position.return_value = _make_alpaca_position(
            symbol="TSLA", qty=15, avg_entry=363.58, current_price=368.70,
        )
        mock_alpaca_client._rest_client   = MagicMock()
        mock_alpaca_client._ensure_connected = MagicMock()
        mock_alpaca_client._with_retry    = MagicMock(return_value=None)

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.ReplaceOrderRequest", MagicMock()), \
             patch("broker.order_executor.StopOrderRequest") as stop_req, \
             patch("broker.order_executor.OrderSide", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()):
            order_executor.modify_stop("TSLA", new_stop=355.0)

        stop_req.assert_not_called()

    def test_shares_held_by_another_sell_get_no_second_stop(
        self, order_executor, mock_alpaca_client
    ):
        """
        The AMD case of 2026-09-21: 2 shares held, one behind a stop leg and
        one behind a trim sell queued after the bell.  The uncovered share is
        not free — Alpaca holds it against that sell and rejects any order
        over it — so submitting a stop can only produce the "insufficient qty
        available" error the bot then repeated every 60 seconds.
        """
        order_executor._stop_order_ids["AMD"] = ["leg-a"]
        mock_alpaca_client.get_order.return_value = {
            "stop_price": "537.04", "qty": "1", "status": "new",
        }
        mock_alpaca_client.get_position.return_value = _make_alpaca_position(
            symbol="AMD", qty=2, avg_entry=559.82, current_price=576.29,
            qty_available=0,
        )
        mock_alpaca_client._rest_client       = MagicMock()
        mock_alpaca_client._ensure_connected  = MagicMock()
        mock_alpaca_client._with_retry        = MagicMock(return_value=None)

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.ReplaceOrderRequest", MagicMock()), \
             patch("broker.order_executor.StopOrderRequest") as stop_req, \
             patch("broker.order_executor.OrderSide", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()):
            order_executor.modify_stop("AMD", new_stop=576.29)

        stop_req.assert_not_called()

    def test_free_shares_are_still_topped_up(
        self, order_executor, mock_alpaca_client
    ):
        """
        The cap is qty_available, not "any hold at all": 4 held with a leg
        over 1 and 3 free still get their stop.
        """
        order_executor._stop_order_ids["GOOGL"] = ["leg-a"]
        mock_alpaca_client.get_order.return_value = {
            "stop_price": "240.00", "qty": "1", "status": "new",
        }
        mock_alpaca_client.get_position.return_value = _make_alpaca_position(
            symbol="GOOGL", qty=4, avg_entry=248.0, current_price=255.0,
            qty_available=3,
        )
        mock_alpaca_client.submit_order.return_value = _make_order_dict(
            order_id="new-stop", side="sell",
        )
        mock_alpaca_client._rest_client       = MagicMock()
        mock_alpaca_client._ensure_connected  = MagicMock()
        mock_alpaca_client._with_retry        = MagicMock(return_value=None)

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.ReplaceOrderRequest", MagicMock()), \
             patch("broker.order_executor.StopOrderRequest") as stop_req, \
             patch("broker.order_executor.OrderSide", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()):
            order_executor.modify_stop("GOOGL", new_stop=241.0)

        assert stop_req.call_args.kwargs["qty"] == 3


class TestSweepStopCoverage:
    """
    modify_stop() only runs off a new bar, and bars stop at the closing bell —
    the moment a DAY-scoped bracket leg expires.  The 60-second sweep is what
    keeps the book covered overnight instead of from the next session's first
    bar onwards.
    """

    @staticmethod
    def _leg(symbol, qty, stop="100.0"):
        return {
            "id": f"leg-{symbol}", "symbol": symbol, "side": "sell",
            "qty": str(qty), "stop_price": stop,
        }

    def test_resubmits_for_the_shares_that_lost_their_leg(
        self, order_executor, mock_alpaca_client
    ):
        """58 held, a live leg over 32 → a stop for the remaining 26."""
        mock_alpaca_client.get_order_history.return_value = [self._leg("AMZN", 32)]
        mock_alpaca_client.get_positions.return_value = [
            _make_alpaca_position(symbol="AMZN", qty=58,
                                  avg_entry=248.08, current_price=251.87),
        ]
        mock_alpaca_client.submit_order.return_value = _make_order_dict(
            order_id="new-stop", side="sell",
        )

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.StopOrderRequest") as stop_req, \
             patch("broker.order_executor.OrderSide", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()):
            repaired = order_executor.sweep_stop_coverage({"AMZN": 249.34})

        assert repaired == ["AMZN"]
        assert stop_req.call_args.kwargs["qty"] == 26
        assert stop_req.call_args.kwargs["stop_price"] == 249.34

    def test_position_with_no_leg_at_all_is_covered(
        self, order_executor, mock_alpaca_client
    ):
        """The QQQ case: the leg expired overnight and nothing replaced it."""
        mock_alpaca_client.get_order_history.return_value = []
        mock_alpaca_client.get_positions.return_value = [
            _make_alpaca_position(symbol="QQQ", qty=10,
                                  avg_entry=703.96, current_price=721.09),
        ]
        mock_alpaca_client.submit_order.return_value = _make_order_dict(
            order_id="new-stop", side="sell",
        )

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.StopOrderRequest") as stop_req, \
             patch("broker.order_executor.OrderSide", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()):
            repaired = order_executor.sweep_stop_coverage({"QQQ": 705.95})

        assert repaired == ["QQQ"]
        assert stop_req.call_args.kwargs["qty"] == 10

    def test_fully_covered_book_is_left_alone(
        self, order_executor, mock_alpaca_client
    ):
        mock_alpaca_client.get_order_history.return_value = [self._leg("SPY", 11)]
        mock_alpaca_client.get_positions.return_value = [
            _make_alpaca_position(symbol="SPY", qty=11,
                                  avg_entry=753.0, current_price=763.0),
        ]

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.StopOrderRequest") as stop_req, \
             patch("broker.order_executor.OrderSide", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()):
            repaired = order_executor.sweep_stop_coverage({"SPY": 754.99})

        assert repaired == []
        stop_req.assert_not_called()

    def test_take_profit_leg_does_not_count_as_protection(
        self, order_executor, mock_alpaca_client
    ):
        """A sell leg without a stop price protects nothing on the downside."""
        tp = {"id": "tp", "symbol": "META", "side": "sell",
              "qty": "4", "stop_price": None}
        mock_alpaca_client.get_order_history.return_value = [tp]
        mock_alpaca_client.get_positions.return_value = [
            _make_alpaca_position(symbol="META", qty=4,
                                  avg_entry=652.54, current_price=685.89),
        ]
        mock_alpaca_client.submit_order.return_value = _make_order_dict(
            order_id="new-stop", side="sell",
        )

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.StopOrderRequest") as stop_req, \
             patch("broker.order_executor.OrderSide", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()):
            repaired = order_executor.sweep_stop_coverage({"META": 621.60})

        assert repaired == ["META"]
        assert stop_req.call_args.kwargs["qty"] == 4

    def test_symbol_without_a_known_level_is_skipped(
        self, order_executor, mock_alpaca_client
    ):
        """
        No tracked stop means no level to restore.  Inventing one here would
        be the sweep choosing a stop the strategy never chose.
        """
        mock_alpaca_client.get_order_history.return_value = []
        mock_alpaca_client.get_positions.return_value = [
            _make_alpaca_position(symbol="TSLA", qty=15,
                                  avg_entry=363.58, current_price=368.70),
        ]

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.StopOrderRequest") as stop_req, \
             patch("broker.order_executor.OrderSide", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()):
            repaired = order_executor.sweep_stop_coverage({"TSLA": 0.0})

        assert repaired == []
        stop_req.assert_not_called()

    def test_shares_held_by_a_queued_sell_are_not_swept(
        self, order_executor, mock_alpaca_client
    ):
        """
        The same hole as the modify_stop path, on the 60-second sweep: the
        share the trim sell is holding is uncovered but unavailable, and the
        sweep ran once a minute all night resubmitting a stop the broker had
        already refused.
        """
        mock_alpaca_client.get_order_history.return_value = [
            self._leg("AMD", 1, stop="537.04"),
            {"id": "queued-trim", "symbol": "AMD", "side": "sell",
             "qty": "1", "stop_price": None},
        ]
        mock_alpaca_client.get_positions.return_value = [
            _make_alpaca_position(symbol="AMD", qty=2, avg_entry=559.82,
                                  current_price=576.29, qty_available=0),
        ]

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.StopOrderRequest") as stop_req, \
             patch("broker.order_executor.OrderSide", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()):
            repaired = order_executor.sweep_stop_coverage({"AMD": 537.04})

        assert repaired == []
        stop_req.assert_not_called()

    def test_sweep_covers_only_the_shares_the_broker_will_release(
        self, order_executor, mock_alpaca_client
    ):
        """
        A partly-held position is repaired for the free part: 58 held, a leg
        over 32, and 20 of the remaining 26 free → a stop for 20, not 26.
        """
        mock_alpaca_client.get_order_history.return_value = [self._leg("AMZN", 32)]
        mock_alpaca_client.get_positions.return_value = [
            _make_alpaca_position(symbol="AMZN", qty=58, avg_entry=248.08,
                                  current_price=251.87, qty_available=20),
        ]
        mock_alpaca_client.submit_order.return_value = _make_order_dict(
            order_id="new-stop", side="sell",
        )

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.StopOrderRequest") as stop_req, \
             patch("broker.order_executor.OrderSide", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()):
            repaired = order_executor.sweep_stop_coverage({"AMZN": 249.34})

        assert repaired == ["AMZN"]
        assert stop_req.call_args.kwargs["qty"] == 20

    def test_price_already_through_the_stop_exits_at_market(
        self, order_executor, mock_alpaca_client
    ):
        """
        The NVDA case of 2026-10-15: the leg was gone and the pre-market was
        trading under its level.  Alpaca refuses that stop (42210000), so the
        sweep retried it once a minute and the shares stayed unprotected.
        A crossed stop has been hit — sell at market instead.
        """
        mock_alpaca_client.get_order_history.return_value = []
        mock_alpaca_client.get_positions.return_value = [
            _make_alpaca_position(symbol="NVDA", qty=30, avg_entry=220.16,
                                  current_price=217.49),
        ]
        mock_alpaca_client.is_market_open.return_value = True
        mock_alpaca_client.submit_order.return_value = _make_order_dict(
            order_id="exit", side="sell",
        )

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.StopOrderRequest") as stop_req, \
             patch("broker.order_executor.MarketOrderRequest") as mkt_req, \
             patch("broker.order_executor.OrderSide", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()):
            repaired = order_executor.sweep_stop_coverage({"NVDA": 219.80})

        assert repaired == ["NVDA"]
        stop_req.assert_not_called()
        assert mkt_req.call_args.kwargs["qty"] == 30

    def test_breached_exit_sells_only_the_uncovered_shares(
        self, order_executor, mock_alpaca_client
    ):
        """The AMZN case: a live leg still covers 30 of 36 — exit the other 6."""
        mock_alpaca_client.get_order_history.return_value = [
            self._leg("AMZN", 30, stop="251.92"),
        ]
        mock_alpaca_client.get_positions.return_value = [
            _make_alpaca_position(symbol="AMZN", qty=36, avg_entry=260.70,
                                  current_price=250.18, qty_available=6),
        ]
        mock_alpaca_client.is_market_open.return_value = True
        mock_alpaca_client.submit_order.return_value = _make_order_dict(
            order_id="exit", side="sell",
        )

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.StopOrderRequest") as stop_req, \
             patch("broker.order_executor.MarketOrderRequest") as mkt_req, \
             patch("broker.order_executor.OrderSide", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()):
            repaired = order_executor.sweep_stop_coverage({"AMZN": 251.92})

        assert repaired == ["AMZN"]
        stop_req.assert_not_called()
        assert mkt_req.call_args.kwargs["qty"] == 6

    def test_breach_outside_the_session_waits_for_the_open(
        self, order_executor, mock_alpaca_client
    ):
        """
        A pre-market print under the level is not a triggered stop: a broker
        stop would not fire on it, and a market sell queued now would go out
        at the open even if the open is back above.  Submit nothing yet.
        """
        mock_alpaca_client.get_order_history.return_value = []
        mock_alpaca_client.get_positions.return_value = [
            _make_alpaca_position(symbol="NVDA", qty=30, avg_entry=220.16,
                                  current_price=217.49),
        ]
        mock_alpaca_client.is_market_open.return_value = False

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.StopOrderRequest") as stop_req, \
             patch("broker.order_executor.MarketOrderRequest") as mkt_req, \
             patch("broker.order_executor.OrderSide", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()):
            repaired = order_executor.sweep_stop_coverage({"NVDA": 219.80})

        assert repaired == []
        stop_req.assert_not_called()
        mkt_req.assert_not_called()
        mock_alpaca_client.submit_order.assert_not_called()

    def test_unknown_price_falls_back_to_the_stop(
        self, order_executor, mock_alpaca_client
    ):
        """No price to compare against is not evidence of a breach."""
        mock_alpaca_client.get_order_history.return_value = []
        mock_alpaca_client.get_positions.return_value = [
            _make_alpaca_position(symbol="QQQ", qty=10, avg_entry=703.96,
                                  current_price=0.0),
        ]
        mock_alpaca_client.submit_order.return_value = _make_order_dict(
            order_id="new-stop", side="sell",
        )

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.StopOrderRequest") as stop_req, \
             patch("broker.order_executor.MarketOrderRequest") as mkt_req, \
             patch("broker.order_executor.OrderSide", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()):
            repaired = order_executor.sweep_stop_coverage({"QQQ": 705.95})

        assert repaired == ["QQQ"]
        mkt_req.assert_not_called()
        assert stop_req.call_args.kwargs["qty"] == 10

    def test_unreachable_broker_submits_nothing(
        self, order_executor, mock_alpaca_client
    ):
        """A failed listing must not be read as "nothing is protected"."""
        mock_alpaca_client.get_order_history.side_effect = RuntimeError("timeout")

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.StopOrderRequest") as stop_req, \
             patch("broker.order_executor.OrderSide", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()):
            repaired = order_executor.sweep_stop_coverage({"AAPL": 316.09})

        assert repaired == []
        stop_req.assert_not_called()


class TestOrderExecutorRefresh:

    def test_refresh_order_statuses_updates_records(
        self, order_executor, mock_alpaca_client
    ):
        """refresh_order_statuses() pulls broker state and updates local records."""
        oid = str(uuid.uuid4())
        order_executor._open_orders[oid] = OrderRecord(
            order_id        = oid,
            client_order_id = str(uuid.uuid4()),
            symbol          = "SPY",
            side            = "buy",
            quantity        = 10.0,
            order_type      = "limit",
            limit_price     = 100.0,
            time_in_force   = "day",
            status          = OrderStatus.NEW,
            submitted_at    = utcnow(),
            trade_id        = str(uuid.uuid4()),
        )
        # Broker says it's now filled
        mock_alpaca_client.get_order.return_value = {
            "id":               oid,
            "client_order_id":  order_executor._open_orders[oid].client_order_id,
            "symbol":           "SPY",
            "side":             "buy",
            "qty":              "10",
            "order_type":       "limit",
            "limit_price":      "100.0",
            "time_in_force":    "day",
            "status":           "filled",
            "submitted_at":     "2024-01-15T14:30:00Z",
            "filled_at":        "2024-01-15T14:30:15Z",
            "filled_avg_price": "100.05",
            "filled_qty":       "10",
            "stop_price":       None,
            "legs":             None,
        }

        statuses = order_executor.refresh_order_statuses()

        assert oid in statuses
        assert statuses[oid] == OrderStatus.FILLED
        assert order_executor._open_orders[oid].status == OrderStatus.FILLED


# ---------------------------------------------------------------------------
# PositionTracker tests
# ---------------------------------------------------------------------------

class TestPositionTrackerSync:

    def test_sync_parses_single_position(
        self, position_tracker, mock_alpaca_client
    ):
        """sync() correctly converts one Alpaca position dict to Position."""
        raw = _make_alpaca_position("SPY", qty=10.0, avg_entry=95.0, current_price=100.0)
        mock_alpaca_client.get_positions.return_value = [raw]
        mock_alpaca_client.get_account.return_value   = {
            "cash": "10000", "equity": "11000", "buying_power": "9000"
        }

        positions = position_tracker.sync()

        assert "SPY" in positions
        p = positions["SPY"]
        assert p.symbol          == "SPY"
        assert p.qty             == pytest.approx(10.0)
        assert p.avg_entry_price == pytest.approx(95.0)
        assert p.current_price   == pytest.approx(100.0)
        assert p.market_value    == pytest.approx(1000.0)
        assert p.unrealised_pl   == pytest.approx(50.0)

    def test_first_sync_adopts_positions_without_crying_missed_fill(
        self, position_tracker, mock_alpaca_client, caplog
    ):
        """At startup the register is empty by definition.

        Warning "a fill was missed" for every open position on every restart
        buries the case the warning exists for — a position appearing
        mid-session — in routine noise.
        """
        mock_alpaca_client.get_positions.return_value = [
            _make_alpaca_position("SPY"), _make_alpaca_position("QQQ"),
        ]
        mock_alpaca_client.get_account.return_value = {
            "cash": "10000", "equity": "11000", "buying_power": "9000"
        }

        with caplog.at_level("WARNING"):
            position_tracker.sync()

        assert "a fill was missed" not in caplog.text
        assert set(position_tracker.positions) == {"SPY", "QQQ"}

    def test_position_appearing_after_the_first_sync_is_flagged(
        self, position_tracker, mock_alpaca_client, caplog
    ):
        """Untracked AFTER a completed sync does mean a fill went missing."""
        mock_alpaca_client.get_account.return_value = {
            "cash": "10000", "equity": "11000", "buying_power": "9000"
        }
        mock_alpaca_client.get_positions.return_value = [_make_alpaca_position("SPY")]
        position_tracker.sync()                       # first sync: SPY only

        mock_alpaca_client.get_positions.return_value = [
            _make_alpaca_position("SPY"), _make_alpaca_position("QQQ"),
        ]
        with caplog.at_level("WARNING"):
            position_tracker.sync()

        assert "a fill was missed" in caplog.text
        assert "QQQ" in caplog.text
        assert "SPY" not in caplog.text.split("a fill was missed")[0][-80:]

    def test_sync_reconstructs_the_fill_the_stream_never_sent(
        self, position_tracker, mock_alpaca_client
    ):
        """A stop-out must reach the operator even with a silent fill stream.

        Measured 2026-09-11: the TradingStream subscribed cleanly and
        delivered nothing all session; 27 fills, a stop-out among them,
        produced no alert anywhere while sync quietly kept the book right.
        """
        events = []
        position_tracker.set_trade_event_callback(events.append)
        mock_alpaca_client.get_account.return_value = {
            "cash": "10000", "equity": "11000", "buying_power": "9000"
        }
        mock_alpaca_client.get_positions.return_value = [
            _make_alpaca_position("SPY", qty=10.0, avg_entry=95.0, current_price=100.0)
        ]
        position_tracker.sync()                        # adopt, no events
        assert events == []

        # The stop fires at the broker: position gone, price read back.
        mock_alpaca_client.get_positions.return_value = []
        mock_alpaca_client.get_order_history.return_value = [
            {"side": "sell", "filled_qty": "10", "filled_avg_price": "97.5"}
        ]
        position_tracker.sync()

        assert len(events) == 1
        ev = events[0]
        assert ev.kind == "CLOSE" and ev.symbol == "SPY" and ev.side == "sell"
        assert ev.qty == pytest.approx(10.0)
        assert ev.price == pytest.approx(97.5), "must use the real fill price"
        assert ev.realised_pl == pytest.approx(25.0)   # (97.5 − 95) × 10

    def test_sync_reconstructs_a_partial_sell(
        self, position_tracker, mock_alpaca_client
    ):
        events = []
        position_tracker.set_trade_event_callback(events.append)
        mock_alpaca_client.get_account.return_value = {
            "cash": "10000", "equity": "11000", "buying_power": "9000"
        }
        mock_alpaca_client.get_positions.return_value = [
            _make_alpaca_position("SPY", qty=10.0, avg_entry=95.0, current_price=100.0)
        ]
        position_tracker.sync()

        mock_alpaca_client.get_positions.return_value = [
            _make_alpaca_position("SPY", qty=4.0, avg_entry=95.0, current_price=100.0)
        ]
        mock_alpaca_client.get_order_history.return_value = [
            {"side": "sell", "filled_qty": "6", "filled_avg_price": "101.0"}
        ]
        position_tracker.sync()

        assert [e.kind for e in events] == ["REDUCE"]
        assert events[0].qty == pytest.approx(6.0)
        assert events[0].position_qty == pytest.approx(4.0)

    def test_no_broker_fill_means_no_trade_is_announced(
        self, position_tracker, mock_alpaca_client
    ):
        """A position list that comes back empty is an API hiccup, not a sale.

        The book still follows the broker — what is gated is the claim that a
        trade happened, which would otherwise announce every position as
        closed on a bad response.
        """
        events = []
        position_tracker.set_trade_event_callback(events.append)
        mock_alpaca_client.get_account.return_value = {
            "cash": "10000", "equity": "11000", "buying_power": "9000"
        }
        mock_alpaca_client.get_positions.return_value = [
            _make_alpaca_position("SPY", qty=10.0, avg_entry=95.0, current_price=100.0)
        ]
        position_tracker.sync()

        mock_alpaca_client.get_positions.return_value = []      # "everything gone"
        mock_alpaca_client.get_order_history.return_value = []  # …but nothing traded
        position_tracker.sync()

        assert events == [], "no fill record → no trade reported"
        assert position_tracker.positions == {}, "the book still follows the broker"

    def test_a_streamed_fill_is_not_reported_twice(
        self, position_tracker, mock_alpaca_client
    ):
        """The stream already moved the book, so the next sync sees no gap."""
        events = []
        position_tracker.set_trade_event_callback(events.append)
        mock_alpaca_client.get_account.return_value = {
            "cash": "10000", "equity": "11000", "buying_power": "9000"
        }
        mock_alpaca_client.get_positions.return_value = [
            _make_alpaca_position("SPY", qty=10.0, avg_entry=95.0, current_price=100.0)
        ]
        position_tracker.sync()
        position_tracker.sync()          # same book, working stream

        assert events == []

    def test_sync_clears_closed_positions(
        self, position_tracker, mock_alpaca_client
    ):
        """Positions no longer in Alpaca are removed from local state."""
        # Seed local state with SPY and QQQ
        for sym in ("SPY", "QQQ"):
            position_tracker._positions[sym] = Position(
                symbol           = sym,
                qty              = 5.0,
                avg_entry_price  = 90.0,
                current_price    = 95.0,
                market_value     = 475.0,
                unrealised_pl    = 25.0,
                unrealised_pl_pct= 25.0 / 450.0,
            )

        # Alpaca only returns SPY now (QQQ was closed externally)
        mock_alpaca_client.get_positions.return_value = [
            _make_alpaca_position("SPY", qty=5.0, avg_entry=90.0, current_price=95.0)
        ]
        mock_alpaca_client.get_account.return_value = {
            "cash": "5000", "equity": "5475", "buying_power": "4000"
        }

        positions = position_tracker.sync()

        assert "SPY" in positions
        assert "QQQ" not in positions

    def test_sync_preserves_regime_metadata(
        self, position_tracker, mock_alpaca_client
    ):
        """sync() keeps regime_at_entry and stop_price from previously tracked positions."""
        # Pre-populate with regime metadata
        position_tracker._positions["SPY"] = Position(
            symbol           = "SPY",
            qty              = 10.0,
            avg_entry_price  = 95.0,
            current_price    = 100.0,
            market_value     = 1000.0,
            unrealised_pl    = 50.0,
            unrealised_pl_pct= 50.0 / 950.0,
            regime_at_entry  = "LOW",
            stop_price       = 92.0,
            holding_bars     = 5,
        )
        mock_alpaca_client.get_positions.return_value = [
            _make_alpaca_position("SPY", qty=10.0, avg_entry=95.0, current_price=101.0)
        ]
        mock_alpaca_client.get_account.return_value = {
            "cash": "1000", "equity": "2010", "buying_power": "900"
        }

        positions = position_tracker.sync()

        p = positions["SPY"]
        assert p.regime_at_entry == "LOW"
        assert p.stop_price      == pytest.approx(92.0)
        assert p.holding_bars    == 5


class TestPositionTrackerPriceUpdate:

    def test_update_prices_recomputes_market_value(self, position_tracker):
        """update_prices() correctly recomputes market_value from qty × new_price."""
        position_tracker._positions["AAPL"] = Position(
            symbol           = "AAPL",
            qty              = 10.0,
            avg_entry_price  = 140.0,
            current_price    = 145.0,
            market_value     = 1450.0,
            unrealised_pl    = 50.0,
            unrealised_pl_pct= 50.0 / 1400.0,
        )
        position_tracker._cash   = 5000.0
        position_tracker._equity = 6450.0

        position_tracker.update_prices({"AAPL": 150.0})

        p = position_tracker._positions["AAPL"]
        assert p.current_price == pytest.approx(150.0)
        assert p.market_value  == pytest.approx(1500.0)

    def test_update_prices_recomputes_unrealised_pl(self, position_tracker):
        """update_prices() recomputes unrealised P&L as market_value − cost_basis."""
        position_tracker._positions["MSFT"] = Position(
            symbol           = "MSFT",
            qty              = 5.0,
            avg_entry_price  = 300.0,
            current_price    = 310.0,
            market_value     = 1550.0,
            unrealised_pl    = 50.0,
            unrealised_pl_pct= 50.0 / 1500.0,
        )
        position_tracker._cash   = 0.0
        position_tracker._equity = 1550.0

        # Price drops
        position_tracker.update_prices({"MSFT": 290.0})

        p = position_tracker._positions["MSFT"]
        assert p.unrealised_pl    == pytest.approx(-50.0)    # 5 × 290 − 5 × 300 = −50
        assert p.market_value     == pytest.approx(1450.0)

    def test_update_prices_ignores_unknown_symbol(self, position_tracker):
        """Prices for symbols not in the tracker are silently ignored."""
        position_tracker.update_prices({"UNKNOWN_TICKER": 999.99})
        # No exception → pass


class TestPositionTrackerMetrics:

    def _seed_positions(self, tracker: PositionTracker) -> None:
        """Seed tracker with two positions and a cash balance."""
        tracker._cash   = 5_000.0
        tracker._equity = 15_000.0
        tracker._positions = {
            "SPY": Position(
                symbol           = "SPY",
                qty              = 50.0,
                avg_entry_price  = 180.0,
                current_price    = 200.0,
                market_value     = 10_000.0,
                unrealised_pl    = 1_000.0,
                unrealised_pl_pct= 1_000.0 / 9_000.0,
            ),
            "QQQ": Position(
                symbol           = "QQQ",
                qty              = 20.0,
                avg_entry_price  = 380.0,
                current_price    = 400.0,
                market_value     = 8_000.0,
                unrealised_pl    = 400.0,
                unrealised_pl_pct= 400.0 / 7_600.0,
            ),
        }

    def test_get_weights_sums_to_nav_fraction(self, position_tracker):
        """get_weights() returns per-symbol weight that sums to gross exposure."""
        self._seed_positions(position_tracker)
        weights = position_tracker.get_weights()

        assert set(weights.index) == {"SPY", "QQQ"}
        nav = position_tracker._equity
        assert weights["SPY"] == pytest.approx(10_000.0 / nav, rel=1e-6)
        assert weights["QQQ"] == pytest.approx(8_000.0  / nav, rel=1e-6)
        # Weights sum to gross exposure fraction
        assert weights.sum()  == pytest.approx(18_000.0 / nav, rel=1e-6)

    def test_get_metrics_leverage_calculation(self, position_tracker):
        """get_metrics() leverage = gross_long_exposure / NAV."""
        self._seed_positions(position_tracker)
        m = position_tracker.get_metrics()

        assert m.gross_long_exposure == pytest.approx(18_000.0)
        assert m.leverage            == pytest.approx(18_000.0 / m.total_nav, rel=1e-6)

    def test_get_metrics_position_count(self, position_tracker):
        self._seed_positions(position_tracker)
        m = position_tracker.get_metrics()
        assert len(m.positions) == 2

    def test_get_metrics_unrealised_pl(self, position_tracker):
        self._seed_positions(position_tracker)
        m = position_tracker.get_metrics()
        # SPY: +1000, QQQ: +400
        assert m.unrealised_pl == pytest.approx(1_400.0)

    def test_metrics_empty_positions(self, position_tracker):
        """With no positions the metrics reflect cash-only state."""
        position_tracker._cash   = 100_000.0
        position_tracker._equity = 100_000.0
        m = position_tracker.get_metrics()

        assert len(m.positions)      == 0
        assert m.gross_long_exposure == pytest.approx(0.0)
        assert m.leverage            == pytest.approx(0.0)
        assert m.unrealised_pl       == pytest.approx(0.0)


class TestPositionTrackerHoldingBars:

    def test_increment_holding_bars_specific_symbol(self, position_tracker):
        """increment_holding_bars('SPY') only increments SPY."""
        for sym in ("SPY", "QQQ"):
            position_tracker._positions[sym] = Position(
                symbol=sym, qty=1.0, avg_entry_price=100.0,
                current_price=100.0, market_value=100.0,
                unrealised_pl=0.0, unrealised_pl_pct=0.0,
            )

        position_tracker.increment_holding_bars("SPY")

        assert position_tracker._positions["SPY"].holding_bars == 1
        assert position_tracker._positions["QQQ"].holding_bars == 0

    def test_increment_holding_bars_all(self, position_tracker):
        """increment_holding_bars(None) increments every position."""
        for sym in ("SPY", "QQQ", "AAPL"):
            position_tracker._positions[sym] = Position(
                symbol=sym, qty=1.0, avg_entry_price=100.0,
                current_price=100.0, market_value=100.0,
                unrealised_pl=0.0, unrealised_pl_pct=0.0,
            )

        position_tracker.increment_holding_bars(None)

        for sym in ("SPY", "QQQ", "AAPL"):
            assert position_tracker._positions[sym].holding_bars == 1


class TestPositionTrackerRegime:

    def test_update_regime_sets_current_regime(self, position_tracker):
        """update_regime() sets current_regime on the named position."""
        position_tracker._positions["SPY"] = Position(
            symbol="SPY", qty=5.0, avg_entry_price=90.0,
            current_price=95.0, market_value=475.0,
            unrealised_pl=25.0, unrealised_pl_pct=25.0/450.0,
        )
        position_tracker.update_regime("SPY", "HIGH")
        assert position_tracker._positions["SPY"].current_regime == "HIGH"

    def test_update_regime_unknown_symbol_noop(self, position_tracker):
        """update_regime() for an untracked symbol does not raise."""
        position_tracker.update_regime("NOTEXIST", "MID")
        # No exception → pass


# ─────────────────────────────────────────────────────────────────────────────
# Paper-trading integration tests (require real Alpaca paper credentials)
#
# These tests are SKIPPED unless the environment variables
#     APCA_API_KEY_ID, APCA_API_SECRET_KEY
# are set AND the variable
#     RUN_PAPER_TRADING_TESTS=1
# is also set.
#
# They are intentionally EXCLUDED from CI.  Run them manually on a machine
# with live paper-trading credentials before any live-trading deployment.
#
# To run:
#     export APCA_API_KEY_ID=...
#     export APCA_API_SECRET_KEY=...
#     export RUN_PAPER_TRADING_TESTS=1
#     pytest tests/test_orders.py::TestPaperTrading -v
# ─────────────────────────────────────────────────────────────────────────────

import os as _os

_PAPER_TRADING_ENABLED = (
    _os.environ.get("RUN_PAPER_TRADING_TESTS", "0") == "1"
    and _os.environ.get("APCA_API_KEY_ID")
    and _os.environ.get("APCA_API_SECRET_KEY")
)

_PAPER_SKIP = pytest.mark.skipif(
    not _PAPER_TRADING_ENABLED,
    reason=(
        "Paper-trading tests skipped. "
        "Set RUN_PAPER_TRADING_TESTS=1, APCA_API_KEY_ID, and "
        "APCA_API_SECRET_KEY to run."
    ),
)


@_PAPER_SKIP
class TestPaperTrading:
    """
    Integration tests against the Alpaca paper-trading environment.

    Pre-conditions
    --------------
    • APCA_API_KEY_ID and APCA_API_SECRET_KEY must point to a **paper**
      account (never live).
    • The paper account must have > $10 000 in buying power.
    • SPY must be a tradeable symbol at the time of the test.

    These tests execute real REST calls.  They are idempotent: each test
    cleans up any positions or orders it creates.
    """

    @pytest.fixture(scope="class")
    def paper_client(self):
        """Real AlpacaClient connected to paper environment."""
        from broker.alpaca_client import build_client_from_settings
        config = {
            "broker": {
                "paper_trading": True,
                "api_key":    _os.environ.get("APCA_API_KEY_ID",     ""),
                "api_secret": _os.environ.get("APCA_API_SECRET_KEY", ""),
                "base_url":   "https://paper-api.alpaca.markets",
            }
        }
        client = build_client_from_settings(config)
        yield client

    @pytest.fixture(scope="class")
    def paper_executor(self, paper_client):
        """OrderExecutor wired to the paper client."""
        from broker.order_executor import OrderExecutor
        from core.risk_manager import RiskManager
        cfg = {
            "risk": {
                "max_risk_per_trade":   0.01,
                "max_exposure":         0.80,
                "max_leverage":         1.25,
                "max_single_position":  0.15,
                "max_concurrent":       5,
                "max_daily_trades":     20,
                "daily_dd_reduce":      0.02,
                "daily_dd_halt":        0.03,
                "weekly_dd_reduce":     0.05,
                "weekly_dd_halt":       0.07,
                "max_dd_from_peak":     0.10,
            }
        }
        rm = RiskManager(cfg)
        return OrderExecutor(paper_client, rm)

    @pytest.fixture(scope="class")
    def paper_tracker(self, paper_client):
        """PositionTracker wired to the paper client."""
        from broker.position_tracker import PositionTracker
        return PositionTracker(paper_client)

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _wait_for_fill(self, executor, order_id: str, timeout_s: float = 30.0) -> bool:
        """Poll until the order is filled or timeout expires."""
        import time
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            statuses = executor.refresh_order_statuses()
            record   = statuses.get(order_id)
            if record and record.get("status") in ("filled", "partially_filled"):
                return True
            time.sleep(2)
        return False

    # ── Tests ─────────────────────────────────────────────────────────────────

    def test_bracket_order_placement(self, paper_executor):
        """
        Place a bracket order for 1 share of SPY with stop-loss and
        take-profit legs.  Verify all three legs are submitted.
        Clean up by cancelling all open orders.
        """
        from core.regime_strategies import Signal, Direction
        import uuid

        sig = Signal(
            symbol="SPY",
            direction=Direction.LONG,
            confidence=0.80,
            entry_price=1.0,           # limit near market — will be adjusted live
            stop_loss=0.01,
            take_profit=None,
            position_size_pct=0.01,
            leverage=1.0,
            regime_id=0,
            regime_name="BULL",
            regime_probability=0.80,
            timestamp=pd.Timestamp.now(tz="UTC"),
            reasoning="paper-trading integration test",
            strategy_name="TestStrategy",
            metadata={"test_run": True},
        )

        try:
            # Fetch a real quote so the limit price is sensible
            snapshot = paper_executor._client.get_snapshot("SPY")
            mid_price = snapshot.get("mid_price", 500.0)
            sig = sig.__class__(
                **{
                    **sig.__dict__,
                    "entry_price": round(mid_price * 0.995, 2),
                    "stop_loss":   round(mid_price * 0.970, 2),
                    "take_profit": round(mid_price * 1.020, 2),
                }
            )

            result = paper_executor.execute_signal(sig, qty=1)
            assert result is not None, "execute_signal returned None for bracket order."
            assert "order_id" in result, "Result does not contain order_id."
        finally:
            paper_executor.cancel_all_orders()

    def test_stop_tighten_only(self, paper_executor):
        """
        Verify that modify_stop() accepts a tighter stop (higher price)
        and rejects a wider stop (lower price).
        """
        from core.regime_strategies import Signal, Direction

        # We need an open position — skip if none exists
        positions = paper_executor._client.list_positions()
        if not positions:
            pytest.skip("No open positions in paper account — cannot test modify_stop.")

        sym   = list(positions.keys())[0]
        pos   = positions[sym]
        entry = float(pos.get("avg_entry_price", 500.0))
        current_stop = entry * 0.97

        # Tighten: should succeed
        tighter_stop = entry * 0.975
        result_ok = paper_executor.modify_stop(sym, new_stop=tighter_stop)
        assert result_ok is not False, "modify_stop rejected a tighter stop."

        # Widen: should be rejected (returns False or raises)
        wider_stop = entry * 0.960
        result_bad = paper_executor.modify_stop(sym, new_stop=wider_stop)
        assert result_bad is False, (
            "modify_stop should reject a wider stop (tighten-only policy)."
        )

    def test_order_cancel_and_state_clean(self, paper_executor):
        """
        Submit a far-away limit order, then immediately cancel it.
        Verify the order disappears from the tracked order state.
        """
        from core.regime_strategies import Signal, Direction

        snapshot  = paper_executor._client.get_snapshot("SPY")
        mid_price = snapshot.get("mid_price", 500.0)
        limit_far = round(mid_price * 0.80, 2)   # will not fill

        try:
            order_id = paper_executor._client.submit_order(
                symbol       = "SPY",
                qty          = 1,
                side         = "buy",
                order_type   = "limit",
                limit_price  = limit_far,
                time_in_force= "day",
            )
            assert order_id, "submit_order returned empty order_id."

            cancelled = paper_executor.cancel_order(order_id)
            assert cancelled, f"cancel_order failed for order {order_id}."

            # Verify the order is no longer in active state
            statuses = paper_executor.refresh_order_statuses()
            record   = statuses.get(order_id)
            if record:
                assert record.get("status") in ("cancelled", "canceled", "expired"), (
                    f"Order {order_id} still active after cancellation."
                )
        finally:
            paper_executor.cancel_all_orders()

    def test_close_all_positions(self, paper_executor, paper_tracker):
        """
        After close_all_positions(), the position tracker must report
        zero open positions.

        Only runs if there are positions to close.
        """
        positions_before = paper_tracker.get_all_positions()
        if not positions_before:
            pytest.skip("No open positions in paper account — nothing to close.")

        paper_executor.close_all_positions()

        import time
        time.sleep(5)   # allow fills to propagate

        paper_tracker.sync()
        positions_after = paper_tracker.get_all_positions()
        assert len(positions_after) == 0, (
            f"Expected 0 positions after close_all, got {len(positions_after)}."
        )

    def test_position_tracker_sync_on_startup(self, paper_tracker):
        """
        PositionTracker.sync() must populate internal state to match the
        live paper account without raising.
        """
        paper_tracker.sync()
        snapshot = paper_tracker.get_portfolio_snapshot()
        assert snapshot is not None
        assert "equity" in snapshot or hasattr(snapshot, "equity"), (
            "Portfolio snapshot must include equity."
        )

    def test_fill_notification_updates_portfolio_state(
        self, paper_executor, paper_tracker
    ):
        """
        After a fill event, PortfolioState returned by build_portfolio_state()
        must reflect the updated position.

        This test places a market order for 1 share of SPY, waits for the
        fill, then verifies the portfolio state is updated.
        """
        import time
        from broker.position_tracker import build_portfolio_state as _bps

        # Place a market order
        try:
            order_id = paper_executor._client.submit_order(
                symbol        = "SPY",
                qty           = 1,
                side          = "buy",
                order_type    = "market",
                time_in_force = "day",
            )
            assert order_id, "Market order submission failed."

            # Wait up to 30 s for fill
            filled = self._wait_for_fill(paper_executor, order_id, timeout_s=30.0)
            assert filled, f"Order {order_id} was not filled within 30 seconds."

            # Sync tracker and build portfolio state
            paper_tracker.sync()
            port_state = paper_tracker.build_portfolio_state()
            assert port_state is not None

            # SPY should appear in positions
            assert "SPY" in port_state.positions, (
                "SPY not found in PortfolioState.positions after market fill."
            )
        finally:
            paper_executor.close_all_positions()


# ---------------------------------------------------------------------------
# Regression tests — Alpaca fill events report CUMULATIVE filled_qty
# ---------------------------------------------------------------------------

class TestCumulativeFillAccounting:
    """
    Alpaca TradingStream events carry filled_qty / filled_avg_price as
    CUMULATIVE order totals.  A partial_fill followed by the final fill must
    not double-count shares (fix #4).
    """

    @staticmethod
    def _fill(order_id, qty, price, event="partial_fill", side="buy", symbol="SPY"):
        return {
            "event":            event,
            "order_id":         order_id,
            "symbol":           symbol,
            "side":             side,
            "qty":              100.0,
            "filled_qty":       qty,      # cumulative
            "filled_avg_price": price,    # cumulative average
            "status":           "partially_filled" if event == "partial_fill" else "filled",
            "timestamp":        pd.Timestamp("2024-06-03 14:30:00"),
        }

    def test_partial_then_final_fill_not_double_counted(self, position_tracker):
        oid = "order-cum-1"
        position_tracker.on_fill(self._fill(oid, qty=50.0, price=100.0))
        position_tracker.on_fill(self._fill(oid, qty=100.0, price=100.5, event="fill"))

        pos = position_tracker.positions["SPY"]
        assert pos.qty == pytest.approx(100.0), (
            f"Expected 100 shares, got {pos.qty} — cumulative fill double-counted"
        )
        # Cost basis must equal the order's cumulative average price
        assert pos.avg_entry_price == pytest.approx(100.5, rel=1e-9)

    def test_duplicate_fill_event_ignored(self, position_tracker):
        oid = "order-cum-2"
        position_tracker.on_fill(self._fill(oid, qty=100.0, price=100.0, event="fill"))
        # Broker resends the same terminal event
        position_tracker.on_fill(self._fill(oid, qty=100.0, price=100.0, event="fill"))

        assert position_tracker.positions["SPY"].qty == pytest.approx(100.0)

    def test_incremental_price_reconstruction(self, position_tracker):
        """50 @ 100 then cumulative 100 @ 101 → second tranche filled @ 102."""
        oid = "order-cum-3"
        position_tracker.on_fill(self._fill(oid, qty=50.0, price=100.0))
        position_tracker.on_fill(self._fill(oid, qty=100.0, price=101.0, event="fill"))

        pos = position_tracker.positions["SPY"]
        assert pos.qty == pytest.approx(100.0)
        assert pos.avg_entry_price == pytest.approx(101.0, rel=1e-9)

    def test_sells_use_incremental_delta(self, position_tracker):
        buy_oid, sell_oid = "order-cum-4", "order-cum-5"
        position_tracker.on_fill(self._fill(buy_oid, qty=100.0, price=100.0, event="fill"))
        # Partial sell 40, then final cumulative 80
        position_tracker.on_fill(self._fill(sell_oid, qty=40.0, price=105.0, side="sell"))
        position_tracker.on_fill(
            self._fill(sell_oid, qty=80.0, price=105.0, side="sell", event="fill")
        )
        pos = position_tracker.positions["SPY"]
        assert pos.qty == pytest.approx(20.0), (
            f"Expected 20 residual shares, got {pos.qty}"
        )

    def test_events_without_order_id_fall_back_to_incremental(self, position_tracker):
        """Legacy/test events without order_id keep the old incremental semantics."""
        fill = self._fill("", qty=10.0, price=100.0, event="fill")
        fill.pop("order_id")
        position_tracker.on_fill(fill)
        position_tracker.on_fill(dict(fill))
        assert position_tracker.positions["SPY"].qty == pytest.approx(20.0)


# ---------------------------------------------------------------------------
# Regression tests — multi-stop-leg tracking (fix #9)
# ---------------------------------------------------------------------------

class TestMultiStopLegTracking:
    """
    Add-on buys create one stop leg per tranche: every leg must be tracked,
    tightened and cancelled together.  Reduction sells must cancel the stop
    legs first (Alpaca holds shares against them) and re-protect the
    remainder with a fresh stop.
    """

    def _submit_bracket(self, order_executor, mock_alpaca_client,
                        stop_leg_id, take_profit=None):
        sig = _make_signal(take_profit=take_profit)
        od  = _make_order_dict()
        od["legs"] = (
            [stop_leg_id] if take_profit is None else ["tp-leg", stop_leg_id]
        )
        mock_alpaca_client.submit_order.return_value = od
        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.LimitOrderRequest", MagicMock()), \
             patch("broker.order_executor.StopLossRequest", MagicMock()), \
             patch("broker.order_executor.TakeProfitRequest", MagicMock()), \
             patch("broker.order_executor.OrderClass", MagicMock()), \
             patch("broker.order_executor.OrderSide", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()):
            return order_executor.submit_bracket_order(
                sig, current_price=100.0, qty=10.0
            )

    def test_addon_bracket_appends_second_leg(
        self, order_executor, mock_alpaca_client
    ):
        self._submit_bracket(order_executor, mock_alpaca_client, "stop-leg-1")
        self._submit_bracket(order_executor, mock_alpaca_client, "stop-leg-2")
        assert order_executor._stop_order_ids["SPY"] == ["stop-leg-1", "stop-leg-2"], (
            "Add-on bracket must APPEND its stop leg, not overwrite the first"
        )

    def test_bracket_with_take_profit_tracks_stop_not_tp(
        self, order_executor, mock_alpaca_client
    ):
        """For BRACKET orders Alpaca returns legs=[take_profit, stop_loss]."""
        self._submit_bracket(
            order_executor, mock_alpaca_client, "stop-leg-x", take_profit=110.0
        )
        assert order_executor._stop_order_ids["SPY"] == ["stop-leg-x"]

    def test_bracket_entry_gets_the_same_cancel_timer_as_every_other_entry(
        self, order_executor, mock_alpaca_client
    ):
        """An entry left resting is an entry the next bar cannot see.

        Bracket entries had no timeout, so an unfilled one sat at the broker
        while the next bar — still seeing a position short of its target —
        submitted another: measured 2026-09-11, two AAPL entries of 10 shares
        each were open at once against a 29-share position.
        """
        rec = self._submit_bracket(order_executor, mock_alpaca_client, "stop-leg-t")

        try:
            assert rec.order_id in order_executor._timers
        finally:
            for timer in order_executor._timers.values():
                timer.cancel()

    def test_close_position_cancels_all_stop_legs(
        self, order_executor, mock_alpaca_client
    ):
        order_executor._stop_order_ids["SPY"] = ["leg-a", "leg-b"]
        mock_alpaca_client.cancel_order.return_value  = True
        mock_alpaca_client.close_position.return_value = _make_order_dict(side="sell")

        with patch("broker.order_executor._ALPACA_AVAILABLE", True):
            order_executor.close_position("SPY")

        cancelled = [c.args[0] for c in mock_alpaca_client.cancel_order.call_args_list]
        assert "leg-a" in cancelled and "leg-b" in cancelled
        assert "SPY" not in order_executor._stop_order_ids

    def test_modify_stop_tightens_every_leg(
        self, order_executor, mock_alpaca_client
    ):
        order_executor._stop_order_ids["SPY"] = ["leg-a", "leg-b"]
        mock_alpaca_client.get_order.return_value = {"stop_price": "95.0"}
        mock_alpaca_client._rest_client = MagicMock()
        mock_alpaca_client._ensure_connected = MagicMock()
        mock_alpaca_client._with_retry = MagicMock(return_value=None)

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.ReplaceOrderRequest", MagicMock()):
            ok = order_executor.modify_stop("SPY", new_stop=97.0)

        assert ok is True
        # One replace call per leg
        assert mock_alpaca_client._with_retry.call_count == 2

    def test_reduction_sell_cancels_stops_and_reprotects(
        self, order_executor, mock_alpaca_client
    ):
        """Sell delta: cancel stop legs → sell → fresh stop for the remainder."""
        order_executor._stop_order_ids["SPY"] = ["old-leg"]
        mock_alpaca_client.cancel_order.return_value = True

        sell_od = _make_order_dict(order_id="sell-oid", side="sell")
        stop_od = _make_order_dict(order_id="new-stop-oid", side="sell")
        mock_alpaca_client.submit_order.side_effect = [sell_od, stop_od]

        # Position: $10,000 notional at $100 = 100 shares.
        # Target: 20% of $10,000 NAV = $2,000 → sell 80 → 20 shares remain.
        sig = _make_signal(position_size_pct=0.20, entry_price=100.0, stop_loss=95.0)
        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.LimitOrderRequest", MagicMock()), \
             patch("broker.order_executor.MarketOrderRequest", MagicMock()), \
             patch("broker.order_executor.StopOrderRequest", MagicMock()), \
             patch("broker.order_executor.OrderSide", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()):
            records = order_executor.execute_signal(
                signal            = sig,
                current_prices    = {"SPY": 100.0},
                current_positions = {"SPY": 10_000.0},
                portfolio_nav     = 10_000.0,
            )

        assert records, "Sell order was not submitted"
        # Old leg cancelled
        cancelled = [c.args[0] for c in mock_alpaca_client.cancel_order.call_args_list]
        assert "old-leg" in cancelled
        # Remainder re-protected with a fresh tracked stop …
        assert order_executor._stop_order_ids.get("SPY") == ["new-stop-oid"]
        # … which must NOT be in _open_orders (it has to survive
        # cancel_all_open_orders on shutdown, like bracket legs)
        assert "new-stop-oid" not in order_executor._open_orders

    # ── The trailing-stop ratchet across a trim ──────────────────────────
    #
    # The profit trail is stateless, so the live broker order IS the
    # ratchet.  A reduction cancels that order; re-protecting at the strategy
    # stop alone therefore hands the whole climbed trail back (2026-09-21:
    # META 711.06 → 664.18, AMD 577.13 → 537.04).

    def _trim_with_live_stop(
        self, order_executor, mock_alpaca_client, live_stop, strategy_stop,
        price=100.0,
    ):
        """Trim SPY 100 → 20 shares while ``live_stop`` stands at the broker."""
        live = _make_order_dict(order_id="old-leg", side="sell")
        live["stop_price"] = str(live_stop) if live_stop else None
        mock_alpaca_client.get_order_history.return_value = [live]
        mock_alpaca_client.cancel_order.return_value = True

        sell_od = _make_order_dict(order_id="sell-oid",     side="sell")
        stop_od = _make_order_dict(order_id="new-stop-oid", side="sell")
        mock_alpaca_client.submit_order.side_effect = [sell_od, stop_od]

        sig = _make_signal(
            position_size_pct=0.20, entry_price=100.0, stop_loss=strategy_stop,
        )
        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.LimitOrderRequest", MagicMock()), \
             patch("broker.order_executor.MarketOrderRequest", MagicMock()), \
             patch("broker.order_executor.StopOrderRequest", MagicMock()), \
             patch("broker.order_executor.OrderSide", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()):
            order_executor.execute_signal(
                signal            = sig,
                current_prices    = {"SPY": price},
                current_positions = {"SPY": 10_000.0},
                portfolio_nav     = 10_000.0,
            )

        calls = mock_alpaca_client.submit_order.call_args_list
        return calls[1] if len(calls) > 1 else None

    def test_trim_keeps_the_ratcheted_stop(
        self, order_executor, mock_alpaca_client
    ):
        """The climbed trail must survive the trim that cancels it."""
        with patch.object(
            order_executor, "_submit_stop_order", wraps=order_executor._submit_stop_order
        ) as spy:
            self._trim_with_live_stop(
                order_executor, mock_alpaca_client,
                live_stop=97.5,      # where the trail had ratcheted to
                strategy_stop=95.0,  # EMA50-anchored, far below
            )

        assert spy.called, "Remainder was left without any stop"
        assert spy.call_args.kwargs["stop_price"] == pytest.approx(97.5), (
            "Trim handed back the trailing stop: re-protected at the strategy "
            "stop instead of the ratcheted one"
        )

    def test_trim_uses_the_strategy_stop_when_it_is_the_tighter_one(
        self, order_executor, mock_alpaca_client
    ):
        """The ratchet takes the higher stop — it does not always win."""
        with patch.object(
            order_executor, "_submit_stop_order", wraps=order_executor._submit_stop_order
        ) as spy:
            self._trim_with_live_stop(
                order_executor, mock_alpaca_client,
                live_stop=93.0, strategy_stop=96.0,
            )

        assert spy.call_args.kwargs["stop_price"] == pytest.approx(96.0)

    def test_trim_reprotects_even_without_a_strategy_stop(
        self, order_executor, mock_alpaca_client
    ):
        """No strategy stop used to mean no stop at all — shares left naked."""
        with patch.object(
            order_executor, "_submit_stop_order", wraps=order_executor._submit_stop_order
        ) as spy:
            self._trim_with_live_stop(
                order_executor, mock_alpaca_client,
                live_stop=97.5, strategy_stop=None,
            )

        assert spy.called, "Remainder left unprotected although a stop existed"
        assert spy.call_args.kwargs["stop_price"] == pytest.approx(97.5)

    def test_trim_refuses_a_stop_at_or_above_the_current_price(
        self, order_executor, mock_alpaca_client
    ):
        """A sell stop above market fires on submission — a trim is not an exit."""
        with patch.object(
            order_executor, "_submit_stop_order", wraps=order_executor._submit_stop_order
        ) as spy:
            self._trim_with_live_stop(
                order_executor, mock_alpaca_client,
                live_stop=101.0, strategy_stop=95.0, price=100.0,
            )

        assert spy.call_args.kwargs["stop_price"] == pytest.approx(95.0), (
            "Must fall back to the strategy stop, not submit one above market"
        )

    def test_reprotect_stop_reports_nothing_valid(self, order_executor):
        """Neither stop usable → 0.0, and the caller submits nothing."""
        assert order_executor._reprotect_stop(
            "SPY", signal_stop=None, prev_stop=0.0, price=100.0,
        ) == 0.0

    def test_full_close_does_not_reprotect(
        self, order_executor, mock_alpaca_client
    ):
        """Selling the whole position leaves no remainder → no new stop."""
        order_executor._stop_order_ids["SPY"] = ["old-leg"]
        mock_alpaca_client.cancel_order.return_value = True
        mock_alpaca_client.submit_order.return_value = _make_order_dict(side="sell")

        sig = _make_signal(direction=Direction.FLAT)   # target notional 0
        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.LimitOrderRequest", MagicMock()), \
             patch("broker.order_executor.OrderSide", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()):
            order_executor.execute_signal(
                signal            = sig,
                current_prices    = {"SPY": 100.0},
                current_positions = {"SPY": 10_000.0},
                portfolio_nav     = 10_000.0,
            )

        # Only the sell limit was submitted — no protective stop for qty 0
        assert mock_alpaca_client.submit_order.call_count == 1
        assert order_executor._stop_order_ids.get("SPY") in (None, [])

    def test_reduction_sell_cancels_untracked_broker_stop_legs(
        self, order_executor, mock_alpaca_client
    ):
        """Stops this process never tracked still hold the shares.

        ``_stop_order_ids`` is in-memory only: a restart forgets every stop
        the bot placed while the legs stay live at Alpaca, holding the shares
        against any sell (measured 2026-09-10 — 537 'no tracked stop order'
        warnings, nine positions the bot thought were unprotected).  The sell
        path has to ask the broker what is open, not just its own memory.
        """
        assert not order_executor._stop_order_ids          # nothing tracked
        mock_alpaca_client.get_order_history.return_value = [
            {"id": "broker-stop", "side": "sell"},
            {"id": "broker-entry", "side": "buy"},
        ]
        mock_alpaca_client.get_position.return_value = {
            "qty": 100.0, "qty_available": 100.0,
        }
        mock_alpaca_client.cancel_order.return_value = True
        mock_alpaca_client.submit_order.side_effect = [
            _make_order_dict(order_id="sell-oid", side="sell"),
            _make_order_dict(order_id="new-stop-oid", side="sell"),
        ]

        sig = _make_signal(position_size_pct=0.20, entry_price=100.0, stop_loss=95.0)
        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor._SHARE_RELEASE_TIMEOUT", 0.0), \
             patch("broker.order_executor.LimitOrderRequest", MagicMock()), \
             patch("broker.order_executor.StopOrderRequest", MagicMock()), \
             patch("broker.order_executor.OrderSide", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()):
            records = order_executor.execute_signal(
                signal            = sig,
                current_prices    = {"SPY": 100.0},
                current_positions = {"SPY": 10_000.0},
                portfolio_nav     = 10_000.0,
            )

        assert records, "Sell order was not submitted"
        cancelled = [c.args[0] for c in mock_alpaca_client.cancel_order.call_args_list]
        assert "broker-stop" in cancelled
        # The entry leg is not a protective stop and is none of this path's
        # business — only the shares held against sells matter here.
        assert "broker-entry" not in cancelled

    def test_sell_qty_clamped_to_available_shares(
        self, order_executor, mock_alpaca_client
    ):
        """Ask for more shares than are free and Alpaca rejects the lot."""
        mock_alpaca_client.get_order_history.return_value = []
        mock_alpaca_client.get_position.return_value = {
            "qty": 100.0, "qty_available": 30.0,     # 70 still held by a stop
        }
        mock_alpaca_client.submit_order.side_effect = [
            _make_order_dict(order_id="sell-oid", side="sell"),
            _make_order_dict(order_id="new-stop-oid", side="sell"),
        ]

        limit_request = MagicMock()
        sig = _make_signal(position_size_pct=0.20, entry_price=100.0, stop_loss=95.0)
        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor._SHARE_RELEASE_TIMEOUT", 0.0), \
             patch("broker.order_executor.LimitOrderRequest", limit_request), \
             patch("broker.order_executor.StopOrderRequest", MagicMock()), \
             patch("broker.order_executor.OrderSide", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()):
            records = order_executor.execute_signal(
                signal            = sig,
                current_prices    = {"SPY": 100.0},
                current_positions = {"SPY": 10_000.0},
                portfolio_nav     = 10_000.0,
            )

        assert records, "Sell order was not submitted"
        assert limit_request.call_args.kwargs["qty"] == 30.0   # 80 wanted, 30 free

    def test_sell_skipped_when_no_shares_are_free(
        self, order_executor, mock_alpaca_client
    ):
        """Zero available → submitting anything is a guaranteed rejection."""
        mock_alpaca_client.get_order_history.return_value = []
        mock_alpaca_client.get_position.return_value = {
            "qty": 100.0, "qty_available": 0.0,
        }

        sig = _make_signal(position_size_pct=0.20, entry_price=100.0, stop_loss=95.0)
        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor._SHARE_RELEASE_TIMEOUT", 0.0), \
             patch("broker.order_executor.LimitOrderRequest", MagicMock()), \
             patch("broker.order_executor.OrderSide", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()):
            records = order_executor.execute_signal(
                signal            = sig,
                current_prices    = {"SPY": 100.0},
                current_positions = {"SPY": 10_000.0},
                portfolio_nav     = 10_000.0,
            )

        assert records == []
        mock_alpaca_client.submit_order.assert_not_called()

    def test_dust_remainder_is_folded_into_the_sell(
        self, order_executor, mock_alpaca_client
    ):
        """A remainder too small to trade would never be sellable again."""
        mock_alpaca_client.get_order_history.return_value = []
        mock_alpaca_client.get_position.return_value = {
            "qty": 100.0, "qty_available": 100.0,
        }
        mock_alpaca_client.submit_order.return_value = _make_order_dict(side="sell")

        # 100 shares at $100; target 0.5% of $10,000 NAV = $50 → sell 99,
        # leaving 1 share worth $100 — under the floor patched to $150 here.
        limit_request = MagicMock()
        sig = _make_signal(position_size_pct=0.005, entry_price=100.0, stop_loss=95.0)
        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor._MIN_ORDER_USD", 150.0), \
             patch("broker.order_executor._SHARE_RELEASE_TIMEOUT", 0.0), \
             patch("broker.order_executor.LimitOrderRequest", limit_request), \
             patch("broker.order_executor.StopOrderRequest", MagicMock()), \
             patch("broker.order_executor.OrderSide", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()):
            order_executor.execute_signal(
                signal            = sig,
                current_prices    = {"SPY": 100.0},
                current_positions = {"SPY": 10_000.0},
                portfolio_nav     = 10_000.0,
            )

        assert limit_request.call_args.kwargs["qty"] == 100.0     # whole position
        assert mock_alpaca_client.submit_order.call_count == 1    # no re-protect

    def test_sync_stop_orders_readopts_broker_legs(
        self, order_executor, mock_alpaca_client
    ):
        """A restart forgets the legs; the broker still has them.

        Until they are adopted back, modify_stop() has nothing to tighten and
        every stop-state reader — the dashboard included — calls a protected
        position unprotected.
        """
        mock_alpaca_client.get_order_history.return_value = [
            {"id": "spy-stop", "symbol": "SPY", "side": "sell", "stop_price": 380.0},
            {"id": "spy-tp",   "symbol": "SPY", "side": "sell", "stop_price": None},
            {"id": "qqq-stop", "symbol": "QQQ", "side": "sell", "stop_price": 700.0},
            {"id": "buy-1",    "symbol": "SPY", "side": "buy",  "stop_price": None},
        ]

        prices = order_executor.sync_stop_orders()

        assert prices == {"SPY": 380.0, "QQQ": 700.0}
        assert order_executor._stop_order_ids["SPY"] == ["spy-stop"]
        assert order_executor._stop_order_ids["QQQ"] == ["qqq-stop"]

    def test_sync_stop_orders_drops_legs_the_broker_no_longer_has(
        self, order_executor, mock_alpaca_client
    ):
        """A filled or cancelled stop must not stay tracked as live."""
        order_executor._stop_order_ids["SPY"] = ["dead-leg"]
        mock_alpaca_client.get_order_history.return_value = []

        prices = order_executor.sync_stop_orders()

        assert prices == {}
        assert "SPY" not in order_executor._stop_order_ids

    def test_sync_stop_orders_keeps_state_on_broker_error(
        self, order_executor, mock_alpaca_client
    ):
        """Unreachable broker → say nothing, forget nothing."""
        order_executor._stop_order_ids["SPY"] = ["leg-1"]
        mock_alpaca_client.get_order_history.side_effect = RuntimeError("timeout")

        assert order_executor.sync_stop_orders() == {}
        assert order_executor._stop_order_ids["SPY"] == ["leg-1"]

    def test_free_shares_rounds_down_to_a_tradeable_quantity(
        self, order_executor, mock_alpaca_client
    ):
        """A raw broker balance is not necessarily a sellable quantity."""
        mock_alpaca_client.get_position.return_value = {
            "qty": 30.7, "qty_available": 30.7,
        }

        assert order_executor._free_shares("SPY", 80.0) == 30.0

        order_executor._fractional = True
        assert order_executor._free_shares("SPY", 80.0) == pytest.approx(30.7)

    def test_free_shares_waits_for_the_cancel_to_settle(
        self, order_executor, mock_alpaca_client
    ):
        """Cancelling a stop returns before Alpaca frees the shares."""
        mock_alpaca_client.get_position.side_effect = [
            {"qty": 100.0, "qty_available": 0.0},     # cancel still pending
            {"qty": 100.0, "qty_available": 80.0},    # released
        ]

        with patch("broker.order_executor._SHARE_RELEASE_POLL", 0.0):
            available = order_executor._free_shares("SPY", 80.0, wait=True)

        assert available == 80.0
        assert mock_alpaca_client.get_position.call_count == 2


# ---------------------------------------------------------------------------
# Regression tests — cancel race in _cancel_if_unfilled (fix #20)
# ---------------------------------------------------------------------------

class TestCancelIfUnfilledRace:
    """A failed cancel (order just filled) must not fake CANCELLED status
    nor fire the market retry (which would duplicate the fill)."""

    def _seed_open_order(self, order_executor, oid):
        order_executor._open_orders[oid] = OrderRecord(
            order_id        = oid,
            client_order_id = str(uuid.uuid4()),
            symbol          = "SPY",
            side            = "sell",
            quantity        = 10.0,
            order_type      = "limit",
            limit_price     = 99.9,
            time_in_force   = "day",
            status          = OrderStatus.NEW,
            submitted_at    = utcnow(),
            trade_id        = str(uuid.uuid4()),
        )

    def test_failed_cancel_keeps_status_and_skips_retry(
        self, order_executor, mock_alpaca_client
    ):
        oid = "race-oid-1"
        self._seed_open_order(order_executor, oid)
        # Broker still reports it open, but the cancel fails (just filled)
        mock_alpaca_client.get_order.return_value    = {"status": "new"}
        mock_alpaca_client.cancel_order.return_value = False
        sig = _make_signal()

        order_executor._cancel_if_unfilled(oid, sig, 10.0, "sell",
                                           retry_at_market=True)

        assert order_executor._open_orders[oid].status != OrderStatus.CANCELLED, (
            "Status must not be faked to CANCELLED when the cancel failed"
        )
        mock_alpaca_client.submit_order.assert_not_called()

    def test_successful_cancel_sets_status_and_retries(
        self, order_executor, mock_alpaca_client
    ):
        oid = "race-oid-2"
        self._seed_open_order(order_executor, oid)
        mock_alpaca_client.get_order.return_value    = {"status": "new"}
        mock_alpaca_client.cancel_order.return_value = True
        mock_alpaca_client.submit_order.return_value = _make_order_dict(side="sell")
        sig = _make_signal()

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.MarketOrderRequest", MagicMock()), \
             patch("broker.order_executor.OrderSide", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()):
            order_executor._cancel_if_unfilled(oid, sig, 10.0, "sell",
                                               retry_at_market=True)

        assert order_executor._open_orders[oid].status == OrderStatus.CANCELLED
        mock_alpaca_client.submit_order.assert_called_once()

    def test_market_retry_uses_a_fresh_client_order_id(
        self, order_executor, mock_alpaca_client
    ):
        """Alpaca requires client_order_id to be unique across ALL orders.

        Re-using the cancelled limit's id had the broker reject every single
        retry with 40010001 "client_order_id must be unique" — eight times on
        2026-09-11 — so the market fallback for sells and closes never
        actually reached Alpaca. The trade_id must still be recoverable from
        it, or signal → fill linking breaks.
        """
        oid = "race-oid-3"
        self._seed_open_order(order_executor, oid)
        trade_id = order_executor._open_orders[oid].trade_id
        mock_alpaca_client.get_order.return_value    = {"status": "new"}
        mock_alpaca_client.cancel_order.return_value = True
        mock_alpaca_client.submit_order.return_value = _make_order_dict(side="sell")
        market_request = MagicMock()

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.MarketOrderRequest", market_request), \
             patch("broker.order_executor.OrderSide", MagicMock()), \
             patch("broker.order_executor.AlpacaTIF", MagicMock()):
            order_executor._cancel_if_unfilled(oid, _make_signal(), 10.0, "sell",
                                               retry_at_market=True)

        sent = market_request.call_args.kwargs["client_order_id"]
        assert sent != trade_id, "the cancelled order's id would be rejected"
        assert trade_id in sent, "the retry must stay traceable to its trade"


# ---------------------------------------------------------------------------
# Regression: the 2026-09-14 phantom drawdown
# ---------------------------------------------------------------------------

class TestEquityEstimateBetweenSyncs:
    """Equity must not move when cash merely changes form.

    ``_cash`` used to be refreshed only by ``sync()``, while ``long_mv`` moved
    with every partial fill.  Between two syncs a buy therefore inflated the
    equity estimate by its full notional and a liquidation deflated it by the
    same amount.  On 2026-09-14 that read 116,106 mid-buy and 43,872
    mid-liquidation against a real 97,207: the high latched ``_peak_equity``
    and the low then measured -11.16% against it, firing HALT_ALL on a book
    that was flat on the day.
    """

    def test_buy_fill_moves_cash_into_shares(self, position_tracker):
        pt = position_tracker
        pt._cash = pt._equity = 100_000.0

        pt._record_fill("SPY", 100.0, 500.0, "buy")

        assert pt._cash   == pytest.approx(50_000.0)
        assert pt._equity == pytest.approx(100_000.0)

    def test_sell_fill_moves_shares_back_into_cash(self, position_tracker):
        pt = position_tracker
        pt._cash = pt._equity = 100_000.0
        pt._record_fill("SPY", 100.0, 500.0, "buy")

        pt._record_fill("SPY", 100.0, 500.0, "sell")

        assert pt._cash   == pytest.approx(100_000.0)
        assert pt._equity == pytest.approx(100_000.0)
        assert "SPY" not in pt._positions

    def test_liquidation_does_not_fabricate_a_drawdown(self, position_tracker):
        """The incident itself: deploy, then liquidate, both between syncs."""
        pt = position_tracker
        pt._cash = pt._equity = pt._peak_equity = 97_000.0

        # 13:38 — ~37k deployed across two names.
        pt._record_fill("NVDA", 70.0, 209.0, "buy")
        pt._record_fill("AMZN", 47.0, 254.0, "buy")
        assert pt._equity == pytest.approx(97_000.0)   # read 116_106 before the fix

        # 13:48 — circuit breaker liquidates the book.
        pt._record_fill("NVDA", 70.0, 209.0, "sell")
        pt._record_fill("AMZN", 47.0, 254.0, "sell")
        assert pt._equity == pytest.approx(97_000.0)   # read 43_872 before the fix
        assert pt._positions == {}

    def test_update_prices_never_raises_the_peak(self, position_tracker):
        """Only broker-confirmed equity may advance _peak_equity.

        ``max()`` never walks back, so a single bad intrabar estimate poisons
        the denominator of every drawdown for the rest of the session.
        """
        pt = position_tracker
        pt._cash = pt._equity = pt._peak_equity = 100_000.0
        pt._record_fill("SPY", 100.0, 500.0, "buy")

        pt.update_prices({"SPY": 600.0})

        assert pt._equity      == pytest.approx(110_000.0)
        assert pt._peak_equity == pytest.approx(100_000.0)


class TestCloseAllPositionsResponseShape:
    """``close_all_positions`` returns ClosePositionResponse, not Order.

    Handing one to ``_order_to_dict`` raised ``'ClosePositionResponse' object
    has no attribute 'id'``; the executor caught it and returned [], reporting
    a failed liquidation for orders the broker had in fact accepted — twice on
    2026-09-14, at the two moments the book most needed to be known.
    """

    def test_unwraps_the_order_from_the_response_body(self):
        order = MagicMock()
        order.id = "abc"
        resp = MagicMock(spec=["symbol", "status", "body"])
        resp.body = order
        assert AlpacaClient._close_response_order(resp) is order

    def test_passes_a_bare_order_through(self):
        order = MagicMock()
        order.id = "abc"
        assert AlpacaClient._close_response_order(order) is order

    def test_a_refused_close_yields_none(self):
        resp = MagicMock(spec=["symbol", "status", "body"])
        resp.body = None
        assert AlpacaClient._close_response_order(resp) is None


class TestTradeEventCarriesOrderId:
    """A fill must say which order it belongs to.

    The daily trade budget is charged on fills so that orders expiring
    unfilled cost nothing (commit aafdb03), but without an order id every
    partial fill looked like a separate trade: on 2026-09-14 six entry orders
    arrived as 25 fills and spent a 20/day budget in one cycle.
    """

    def test_partial_fills_of_one_order_share_its_id(self, position_tracker):
        pt = position_tracker
        pt._cash = pt._equity = 100_000.0

        first  = pt._record_fill("SPY", 10.0, 500.0, "buy", order_id="order-1")
        second = pt._record_fill("SPY", 15.0, 500.0, "buy", order_id="order-1")

        assert first.order_id  == "order-1"
        assert second.order_id == "order-1"

    def test_a_reconstructed_event_has_no_order_id(self, position_tracker):
        """A broker-side change carries no order of ours — and must still count."""
        pt = position_tracker
        pt._cash = pt._equity = 100_000.0
        pt._record_fill("SPY", 10.0, 500.0, "buy", order_id="order-1")

        # A stop-out seen only as a difference between two syncs.
        event = pt._record_fill("SPY", 10.0, 490.0, "sell")

        assert event.order_id is None


# ---------------------------------------------------------------------------
# Fractional quantities — the small-account profile (2026-10-26)
# ---------------------------------------------------------------------------

class TestFractionalStops:
    """
    Alpaca refuses a fractional quantity in an OTO/bracket (42210000
    "fractional orders must have order_class=simple") and takes fractional
    stops as DAY only.  On the 200 USD paper account every entry is a
    fraction of a share, so every bracket was rejected and nothing traded.
    """

    @pytest.fixture
    def executor(self, mock_alpaca_client, risk_manager):
        config = {
            "broker": {
                "timeframe": "1Day", "use_bracket_orders": True,
                "fractional_shares": True, "min_order_usd": 5,
            },
            "strategy": {"rebalance_threshold": 0.01},
        }
        return OrderExecutor(mock_alpaca_client, risk_manager, config)

    def test_fractional_entry_goes_out_as_a_simple_limit(
        self, executor, mock_alpaca_client
    ):
        """0.15 × 200 USD at 763 → 0.039 SPY: no bracket, no order_class."""
        mock_alpaca_client.submit_order.return_value = _make_order_dict(qty=0.0393)
        signal = _make_signal(position_size_pct=0.15, entry_price=763.0,
                              stop_loss=756.24)

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch("broker.order_executor.LimitOrderRequest") as limit_req, \
             patch.object(executor, "submit_bracket_order") as bracket, \
             patch.object(executor, "_schedule_cancel"):
            records = executor.execute_signal(
                signal            = signal,
                current_prices    = {"SPY": 763.0},
                current_positions = {},
                portfolio_nav     = 200.0,
            )

        assert len(records) == 1
        bracket.assert_not_called()
        assert "order_class" not in limit_req.call_args.kwargs
        assert 0 < limit_req.call_args.kwargs["qty"] < 1

    def test_whole_share_entry_keeps_the_bracket(
        self, executor, mock_alpaca_client
    ):
        signal = _make_signal(position_size_pct=0.15, entry_price=100.0,
                              stop_loss=95.0)

        with patch("broker.order_executor._ALPACA_AVAILABLE", True), \
             patch.object(executor, "submit_bracket_order") as bracket:
            executor.execute_signal(
                signal            = signal,
                current_prices    = {"SPY": 100.0},
                current_positions = {},
                portfolio_nav     = 2_000.0,     # 300 USD → exactly 3 shares
            )

        bracket.assert_called_once()

    @pytest.mark.parametrize("qty, tif", [(0.039, "day"), (3.0, "gtc")])
    def test_stop_tif_follows_the_quantity(
        self, executor, mock_alpaca_client, qty, tif
    ):
        mock_alpaca_client.submit_order.return_value = _make_order_dict(side="sell")

        with patch("broker.order_executor.StopOrderRequest") as stop_req:
            executor._submit_stop_order("SPY", qty, 756.24)

        assert stop_req.call_args.kwargs["time_in_force"].value == tif

    def test_sweep_waits_for_the_session_and_says_so_once(
        self, executor, mock_alpaca_client, caplog
    ):
        """After the bell the DAY stop has expired; resubmitting it each
        minute would only collect rejections until the open."""
        mock_alpaca_client.get_order_history.return_value = []
        mock_alpaca_client.get_positions.return_value = [
            _make_alpaca_position(symbol="SPY", qty=0.039,
                                  avg_entry=763.0, current_price=765.0),
        ]
        mock_alpaca_client.is_market_open.return_value = False

        with patch("broker.order_executor.StopOrderRequest") as stop_req, \
             caplog.at_level("INFO", logger="broker.order_executor"):
            assert executor.sweep_stop_coverage({"SPY": 756.24}) == []
            assert executor.sweep_stop_coverage({"SPY": 756.24}) == []

        stop_req.assert_not_called()
        assert sum("placed when the session opens" in r.message
                   for r in caplog.records) == 1

        mock_alpaca_client.is_market_open.return_value = True
        mock_alpaca_client.submit_order.return_value = _make_order_dict(side="sell")
        with patch("broker.order_executor.StopOrderRequest") as stop_req:
            assert executor.sweep_stop_coverage({"SPY": 756.24}) == ["SPY"]
        assert stop_req.call_args.kwargs["time_in_force"].value == "day"

    def test_crossed_fractional_stop_still_exits_at_the_open(
        self, executor, mock_alpaca_client
    ):
        """The deferral must not swallow a gap through the stop."""
        mock_alpaca_client.get_order_history.return_value = []
        mock_alpaca_client.get_positions.return_value = [
            _make_alpaca_position(symbol="SPY", qty=0.039,
                                  avg_entry=763.0, current_price=750.0),
        ]
        mock_alpaca_client.is_market_open.return_value = True

        with patch.object(executor, "_submit_market_order") as market:
            executor.sweep_stop_coverage({"SPY": 756.24})

        market.assert_called_once_with("SPY", pytest.approx(0.039), "sell")
