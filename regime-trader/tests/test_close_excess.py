"""
tests/test_close_excess.py
==========================
Tests for ``LiveTrader._close_excess_positions`` — the only path in the live
loop that CLOSES a position rather than shrinking it.

Why it exists
-------------
Every live strategy emits ``Direction.LONG`` and nothing else, so the per-bar
pipeline can reduce a position toward a target but can never take it to zero.
A position over ``max_concurrent`` therefore stays open indefinitely and
rejects every new entry with MAX_CONCURRENT_POSITIONS — which is exactly where
this bot ended up on 2026-09-10 with nine positions against a limit of five.

Ordering rule: worst unrealised P&L closes first.
"""

from __future__ import annotations

import collections
import datetime
from unittest.mock import MagicMock, patch

import pytest

import main
from broker.position_tracker import Position


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _position(symbol: str, pl_pct: float, qty: float = 10.0) -> Position:
    """A position marked at ``pl_pct`` against a $100 cost basis."""
    entry   = 100.0
    price   = entry * (1.0 + pl_pct)
    mv      = qty * price
    cost    = qty * entry
    return Position(
        symbol            = symbol,
        qty               = qty,
        avg_entry_price   = entry,
        current_price     = price,
        market_value      = mv,
        unrealised_pl     = mv - cost,
        unrealised_pl_pct = pl_pct,
    )


def _trader(positions: dict, max_concurrent: int = 5, **overrides):
    """A LiveTrader with only the attributes this one method touches."""
    trader = object.__new__(main.LiveTrader)
    trader.dry_run              = False
    trader._close_excess_by_pnl = True
    trader._max_concurrent      = max_concurrent
    trader._closing             = set()
    trader._last_targets        = {}
    trader._rebalance_threshold = 0.10
    trader._recent_events       = collections.deque(maxlen=50)
    trader.telegram             = MagicMock()
    trader.order_executor       = MagicMock()
    trader.order_executor.close_position.return_value = MagicMock(trade_id="tid")
    trader.position_tracker     = MagicMock()
    trader.position_tracker.positions = positions
    for key, value in overrides.items():
        setattr(trader, key, value)
    return trader


def _closed(trader) -> list[str]:
    return [c.args[0] for c in trader.order_executor.close_position.call_args_list]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestCloseExcessPositions:

    def test_closes_worst_performers_down_to_the_limit(self):
        positions = {
            "SPY":   _position("SPY",   +0.05),
            "QQQ":   _position("QQQ",   -0.12),   # worst
            "AAPL":  _position("AAPL",  +0.01),
            "NVDA":  _position("NVDA",  -0.08),   # second worst
            "MSFT":  _position("MSFT",  +0.03),
            "AMD":   _position("AMD",   -0.02),   # third worst
        }
        trader = _trader(positions, max_concurrent=4)

        with patch("main._is_market_hours", return_value=True):
            trader._close_excess_positions()

        # Six open, limit four → the two deepest losers go, in that order
        assert _closed(trader) == ["QQQ", "NVDA"]

    def test_winners_are_never_closed_to_make_room(self):
        """Closing a winner to free a slot for an untested entry is the wrong trade."""
        positions = {
            "SPY":  _position("SPY",  +0.20),
            "QQQ":  _position("QQQ",  +0.15),
            "AMD":  _position("AMD",  -0.01),
        }
        trader = _trader(positions, max_concurrent=2)

        with patch("main._is_market_hours", return_value=True):
            trader._close_excess_positions()

        assert _closed(trader) == ["AMD"]

    def test_noop_when_within_the_limit(self):
        positions = {"SPY": _position("SPY", -0.30), "QQQ": _position("QQQ", -0.20)}
        trader = _trader(positions, max_concurrent=5)

        with patch("main._is_market_hours", return_value=True):
            trader._close_excess_positions()

        trader.order_executor.close_position.assert_not_called()

    def test_pending_close_is_not_submitted_twice(self):
        """The position stays visible until the fill lands.

        Re-sending the close on the next 60-second sync would sell shares
        that are already on their way out.
        """
        positions = {
            "SPY":  _position("SPY",  +0.05),
            "QQQ":  _position("QQQ",  -0.12),
            "AMD":  _position("AMD",  -0.02),
        }
        trader = _trader(positions, max_concurrent=2)

        with patch("main._is_market_hours", return_value=True):
            trader._close_excess_positions()
            trader._close_excess_positions()

        assert _closed(trader) == ["QQQ"]

    def test_filled_close_leaves_the_in_flight_set(self):
        """Once the position is gone the symbol must not stay marked forever."""
        positions = {"SPY": _position("SPY", +0.05), "QQQ": _position("QQQ", -0.12)}
        trader = _trader(positions, max_concurrent=1)

        with patch("main._is_market_hours", return_value=True):
            trader._close_excess_positions()
            assert trader._closing == {"QQQ"}

            del positions["QQQ"]                 # the close filled
            trader._close_excess_positions()

        assert trader._closing == set()

    def test_failed_close_is_retried_not_substituted(self):
        """A failed close must not hand the slot to another position.

        Falling through to the next-worst symbol would close something that
        was never selected — here a winner — because an unrelated request
        failed.
        """
        positions = {
            "SPY":  _position("SPY",  +0.05),
            "QQQ":  _position("QQQ",  -0.12),
        }
        trader = _trader(positions, max_concurrent=1)
        trader.order_executor.close_position.return_value = None

        with patch("main._is_market_hours", return_value=True):
            trader._close_excess_positions()
            assert trader._closing == set()      # nothing is in flight
            trader._close_excess_positions()

        assert _closed(trader) == ["QQQ", "QQQ"]

    def test_skipped_outside_market_hours(self):
        """A market close outside RTH is just a rejection."""
        positions = {
            "SPY":  _position("SPY",  +0.05),
            "QQQ":  _position("QQQ",  -0.12),
        }
        trader = _trader(positions, max_concurrent=1)

        with patch("main._is_market_hours", return_value=False):
            trader._close_excess_positions()

        trader.order_executor.close_position.assert_not_called()

    def test_disabled_by_config(self):
        positions = {
            "SPY":  _position("SPY",  +0.05),
            "QQQ":  _position("QQQ",  -0.12),
        }
        trader = _trader(positions, max_concurrent=1, _close_excess_by_pnl=False)

        with patch("main._is_market_hours", return_value=True):
            trader._close_excess_positions()

        trader.order_executor.close_position.assert_not_called()

    def test_dry_run_closes_nothing(self):
        positions = {
            "SPY":  _position("SPY",  +0.05),
            "QQQ":  _position("QQQ",  -0.12),
        }
        trader = _trader(positions, max_concurrent=1, dry_run=True)

        with patch("main._is_market_hours", return_value=True):
            trader._close_excess_positions()

        trader.order_executor.close_position.assert_not_called()


# ---------------------------------------------------------------------------
# What the dashboard tells the operator about each position's exits
# ---------------------------------------------------------------------------

class TestSellInfoForTheDashboard:
    """"When does this sell?" used to be unanswerable from the panel."""

    def _metrics(self, positions, nav=100_000.0):
        m = MagicMock()
        m.positions  = positions
        m.total_nav  = nav
        return m

    def test_trim_price_is_where_the_position_outgrows_its_target(self):
        trader = _trader({})
        trader._rebalance_threshold = 0.10
        # Target $9,000 over 100 shares: the position is 10% above target
        # once it is worth $10,000, i.e. at $100/share.
        assert trader._trim_above_price(9_000.0, 100.0) == pytest.approx(100.0)

    def test_trim_price_is_unknown_without_a_target_or_shares(self):
        trader = _trader({})
        trader._rebalance_threshold = 0.10
        assert trader._trim_above_price(None, 100.0) is None
        assert trader._trim_above_price(0.0, 100.0) is None
        assert trader._trim_above_price(9_000.0, 0.0) is None

    def test_rows_carry_both_exits(self):
        positions = {"SPY": _position("SPY", +0.05, qty=100.0)}
        positions["SPY"].stop_price = 95.0
        trader = _trader(positions)
        trader._rebalance_threshold = 0.10
        trader._last_targets = {"SPY": 9_000.0}

        row = trader._positions_detail(self._metrics(positions))[0]

        assert row["stop_price"]       == pytest.approx(95.0)
        assert row["target_value"]     == pytest.approx(9_000.0)
        assert row["trim_above_price"] == pytest.approx(100.0)
        assert row["closing_next"] is False

    def test_unevaluated_symbol_says_nothing_rather_than_guessing(self):
        positions = {"SPY": _position("SPY", +0.05, qty=100.0)}
        trader = _trader(positions)
        trader._last_targets = {}

        row = trader._positions_detail(self._metrics(positions))[0]

        assert row["target_value"] is None
        assert row["trim_above_price"] is None

    def test_closing_next_names_the_position_that_actually_goes(self):
        """The panel and the closing loop read the same decision.

        Anything else and the dashboard announces one position while the bot
        closes another.
        """
        positions = {
            "SPY":  _position("SPY",  +0.05),
            "QQQ":  _position("QQQ",  -0.12),   # worst → this one goes
            "AMD":  _position("AMD",  -0.02),
        }
        trader = _trader(positions, max_concurrent=2)

        rows    = {r["symbol"]: r for r in trader._positions_detail(self._metrics(positions))}
        with patch("main._is_market_hours", return_value=True):
            trader._close_excess_positions()
        closed  = [c.args[0] for c in trader.order_executor.close_position.call_args_list]

        assert [s for s, r in rows.items() if r["closing_next"]] == closed == ["QQQ"]


# ---------------------------------------------------------------------------
# The daily trade budget
# ---------------------------------------------------------------------------

class TestDailyTradeCounting:
    """Counted on fills, not on submissions.

    Charging the budget at submission billed the bot for orders that never
    traded: on 2026-09-11, 11 of 38 limit orders expired unfilled, the 20/day
    cap was reached at 18:43 and the last 1h15m of the session was blocked,
    including any re-entry after GOOGL stopped out.
    """

    def _trader(self):
        trader = object.__new__(main.LiveTrader)
        trader.dry_run        = False
        trader._daily_trades  = 0
        trader._charged_orders = set()
        trader._recent_events = collections.deque(maxlen=50)
        trader.telegram       = MagicMock()
        return trader

    def _event(self, kind="CLOSE", symbol="SPY", qty=10.0, price=100.0,
               order_id=None):
        # order_id defaults to None: that is a broker-side event, one no order
        # of ours produced.  Left as a bare MagicMock it would be a distinct
        # auto-created attribute per event, which counts correctly by accident
        # and hides what the budget is actually keyed on.
        event = MagicMock()
        event.kind, event.symbol, event.qty, event.price = kind, symbol, qty, price
        event.realised_pl, event.realised_pl_pct = 25.0, 0.025
        event.order_id = order_id
        return event

    def test_a_fill_spends_one_trade(self):
        trader = self._trader()

        trader._on_trade_event(self._event(order_id="order-1"))

        assert trader._daily_trades == 1

    def test_further_fills_of_the_same_order_spend_nothing(self):
        """The venue decides how an order is sliced; the budget must not."""
        trader = self._trader()

        for _ in range(8):
            trader._on_trade_event(self._event(order_id="order-1"))

        assert trader._daily_trades == 1

    def test_a_broker_side_stop_out_counts_too(self):
        """The bot never submitted it, but it is still a trade that happened."""
        trader = self._trader()

        trader._on_trade_event(self._event(kind="CLOSE"))
        trader._on_trade_event(self._event(kind="REDUCE", symbol="QQQ"))

        assert trader._daily_trades == 2

    def test_submitting_an_order_does_not_spend_the_budget(self):
        """Only fills do — an order that expires unfilled costs nothing."""
        import inspect
        source = inspect.getsource(main.LiveTrader._execute_signals)

        assert "_daily_trades +=" not in source, (
            "the budget must be charged in _on_trade_event, not at submission"
        )


class TestRealisedTodaySurvivesARestart:
    """The day's realised P&L must not reset when the process does.

    PositionTracker tallies only the fills THIS session saw, so reading it
    straight after a restart reports zero however much was banked earlier in
    the day.  A figure that silently resets is worse on a panel than no figure,
    so what the snapshot recorded is carried and added to the live tally.
    """

    def _trader(self, before=0.0, dry_run=False):
        trader = object.__new__(main.LiveTrader)
        trader.dry_run = dry_run
        trader._realised_before_restart = before
        trader._dry_realised_today = 0.0
        return trader

    def _metrics(self, realised):
        m = MagicMock()
        m.realised_pl_today = realised
        return m

    def test_a_fresh_session_reports_only_its_own_fills(self):
        trader = self._trader(before=0.0)
        assert trader._realised_today(self._metrics(25.0)) == 25.0

    def test_earlier_profit_is_carried_across_the_restart(self):
        trader = self._trader(before=487.71)
        assert trader._realised_today(self._metrics(25.0)) == pytest.approx(512.71)

    def test_a_loss_banked_before_the_restart_keeps_its_sign(self):
        trader = self._trader(before=-138.33)
        assert trader._realised_today(self._metrics(0.0)) == pytest.approx(-138.33)

    def test_dry_run_uses_its_own_simulated_tally(self):
        """Simulated fills never reach the tracker, so it must not be added in."""
        trader = self._trader(before=999.0, dry_run=True)
        trader._dry_realised_today = 42.0
        assert trader._realised_today(self._metrics(123.0)) == 42.0


class TestEventFeedSurvivesARestart:
    """recent_events was written to the snapshot and never read back.

    Every restart therefore wiped the operator's record of what the bot had
    just done — including the exits the feed is the main surface for.  Today
    that happened five times in one session.
    """

    def _trader(self):
        trader = object.__new__(main.LiveTrader)
        trader.dry_run = False
        trader._daily_trades = 0
        trader._dry_realised_today = 0.0
        trader._realised_before_restart = 0.0
        trader._recent_events = collections.deque(maxlen=50)
        trader._regime_history = []
        return trader

    def test_events_are_restored_from_the_snapshot(self, tmp_path, monkeypatch):
        events = [
            {"time": "2026-09-14T15:38:53", "kind": "position",
             "text": "REDUCE TSLA qty=5.0000 @ 362.73  P&L +21.70 (+1.21%)"},
            {"time": "2026-09-14T15:58:57", "kind": "order",
             "text": "sell TSLA qty=2.0000 (limit)"},
        ]
        snap = {"trading_date": "2026-09-14", "recent_events": events}
        monkeypatch.setattr(main, "_load_snapshot", lambda: snap)
        trader = self._trader()

        trader._recover_snapshot()

        assert len(trader._recent_events) == 2
        assert "P&L +21.70" in trader._recent_events[0]["text"]

    def test_a_snapshot_without_events_leaves_an_empty_feed(self, monkeypatch):
        monkeypatch.setattr(main, "_load_snapshot", lambda: {"trading_date": "2026-09-14"})
        trader = self._trader()

        trader._recover_snapshot()

        assert list(trader._recent_events) == []

    def test_malformed_entries_are_skipped(self, monkeypatch):
        """A hand-edited or truncated snapshot must not take the bot down."""
        snap = {"trading_date": "2026-09-14",
                "recent_events": [{"kind": "position", "text": "ok"}, "not-a-dict", None]}
        monkeypatch.setattr(main, "_load_snapshot", lambda: snap)
        trader = self._trader()

        trader._recover_snapshot()

        assert len(trader._recent_events) == 1
