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
