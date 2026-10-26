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
import types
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
        # Counting is under test, not logging: without this the fills would
        # be appended to the real logs/ of whoever runs the suite.
        trader._append_trade_log = MagicMock()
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


class TestEquityBaselinesSurviveARestart:
    """The denominators the CircuitBreaker is measured against.

    PositionTracker.sync() seeds daily/weekly/peak open equity from the
    broker's account equity whenever they are still 0.0 — every process
    start — so a restart used to rebase all three onto that moment's equity:
    a drawdown in progress read as 0 from the restart on, and the peak the
    HALT_ALL breaker measures from was forgotten.  The tell was in every
    snapshot written after a restart: three identical baselines.

    Restoring them makes a halt reachable at startup, and every HALT level
    closes all positions, so what may come back is deliberately narrow.
    """

    RISK = {"daily_dd_halt": 0.03, "weekly_dd_halt": 0.07, "max_dd_from_peak": 0.10}

    def _tracker(self, equity: float):
        from broker.position_tracker import PositionTracker
        pt = PositionTracker(MagicMock(), config={})
        # What sync() leaves behind on a fresh process: everything rebased
        # onto the equity it just read.
        pt._equity = pt._cash = equity
        pt._daily_open_equity = pt._weekly_open_equity = pt._peak_equity = equity
        return pt

    def _trader(self, equity: float = 100_000.0):
        trader = object.__new__(main.LiveTrader)
        trader.dry_run = False
        trader._daily_trades = 0
        trader._dry_realised_today = 0.0
        trader._realised_before_restart = 0.0
        trader._recent_events = collections.deque(maxlen=50)
        trader._regime_history = []
        trader._risk_cfg = dict(self.RISK)
        trader.position_tracker = self._tracker(equity)
        return trader

    @staticmethod
    def _snap(date_, **over):
        snap = {
            "trading_date":       str(date_),
            "daily_open_equity":  101_000.0,
            "weekly_open_equity": 102_000.0,
            "peak_equity":        103_000.0,
        }
        snap.update(over)
        return snap

    def test_a_same_day_restart_gets_all_three_back(self, monkeypatch):
        today = datetime.date.today()
        monkeypatch.setattr(main, "_load_snapshot", lambda: self._snap(today))
        trader = self._trader()

        trader._recover_snapshot()

        pt = trader.position_tracker
        assert pt._daily_open_equity  == pytest.approx(101_000.0)
        assert pt._weekly_open_equity == pytest.approx(102_000.0)
        assert pt._peak_equity        == pytest.approx(103_000.0)
        # …and LiveTrader's own copies, which the snapshot publishes.
        assert trader._peak_equity    == pytest.approx(103_000.0)

    def test_yesterdays_daily_open_is_not_todays(self, monkeypatch):
        """A new session date opens at today's equity, not at yesterday's."""
        today     = datetime.date.today()
        yesterday = today - datetime.timedelta(days=1)
        same_week = yesterday.isocalendar()[:2] == today.isocalendar()[:2]
        monkeypatch.setattr(main, "_load_snapshot", lambda: self._snap(yesterday))
        trader = self._trader()

        trader._recover_snapshot()

        pt = trader.position_tracker
        assert pt._daily_open_equity == pytest.approx(100_000.0)   # left alone
        assert pt._peak_equity       == pytest.approx(103_000.0)   # always carries
        assert pt._weekly_open_equity == pytest.approx(
            102_000.0 if same_week else 100_000.0
        )

    def test_a_snapshot_from_last_week_keeps_only_the_peak(self, monkeypatch):
        today = datetime.date.today()
        monkeypatch.setattr(
            main, "_load_snapshot", lambda: self._snap(today - datetime.timedelta(days=9))
        )
        trader = self._trader()

        trader._recover_snapshot()

        pt = trader.position_tracker
        assert pt._daily_open_equity  == pytest.approx(100_000.0)
        assert pt._weekly_open_equity == pytest.approx(100_000.0)
        assert pt._peak_equity        == pytest.approx(103_000.0)

    def test_a_snapshot_alone_cannot_liquidate_the_book(self, monkeypatch, caplog):
        """
        The reason the clamp exists.

        A peak of 120k against 100k of equity is a 16.7% drawdown — past the
        10% HALT_ALL limit, which closes every position and writes the lock
        file.  At startup that number has been verified against nothing, so
        it is allowed to bring the breaker to the line and no further.
        """
        today = datetime.date.today()
        monkeypatch.setattr(
            main, "_load_snapshot",
            lambda: self._snap(today, peak_equity=120_000.0),
        )
        trader = self._trader(equity=100_000.0)

        with caplog.at_level("WARNING"):
            trader._recover_snapshot()

        peak = trader.position_tracker._peak_equity
        assert peak < 120_000.0
        assert "clamped" in caplog.text
        # The implied drawdown stops just short of the 10% halt…
        implied = (100_000.0 - peak) / peak
        assert implied == pytest.approx(-(0.10 - main._BASELINE_HALT_MARGIN), abs=1e-9)
        assert implied > -0.10
        # …so a breaker fed this state does not halt on the restart alone.
        from core.risk_manager import CircuitBreakerLevel, CircuitBreaker
        cb = CircuitBreaker(dict(self.RISK))
        assert cb.check(
            types.SimpleNamespace(daily_pnl=0.0, weekly_pnl=0.0,
                                  drawdown_from_peak=implied)
        ) is not CircuitBreakerLevel.HALT_ALL

    def test_the_drawdown_that_continues_still_halts(self, monkeypatch):
        """Clamping arms the breaker; it does not disarm it."""
        today = datetime.date.today()
        monkeypatch.setattr(
            main, "_load_snapshot",
            lambda: self._snap(today, peak_equity=120_000.0),
        )
        trader = self._trader(equity=100_000.0)
        trader._recover_snapshot()

        peak = trader.position_tracker._peak_equity
        from core.risk_manager import CircuitBreakerLevel, CircuitBreaker
        cb = CircuitBreaker(dict(self.RISK))
        # One more percent of equity after the restart, and it fires.
        worse = (99_000.0 - peak) / peak
        assert cb.check(
            types.SimpleNamespace(daily_pnl=0.0, weekly_pnl=0.0,
                                  drawdown_from_peak=worse)
        ) is CircuitBreakerLevel.HALT_ALL

    def test_zeros_from_an_older_snapshot_change_nothing(self, monkeypatch):
        """Every snapshot written before 25/09 carries 0.0 for all three."""
        today = datetime.date.today()
        monkeypatch.setattr(
            main, "_load_snapshot",
            lambda: self._snap(today, daily_open_equity=0.0,
                               weekly_open_equity=0.0, peak_equity=0.0),
        )
        trader = self._trader()

        trader._recover_snapshot()

        pt = trader.position_tracker
        assert pt._daily_open_equity  == pytest.approx(100_000.0)
        assert pt._weekly_open_equity == pytest.approx(100_000.0)
        assert pt._peak_equity        == pytest.approx(100_000.0)

    def test_nothing_is_restored_before_the_first_sync(self, monkeypatch, caplog):
        """With no broker equity there is nothing to sanity-check against."""
        today = datetime.date.today()
        monkeypatch.setattr(main, "_load_snapshot", lambda: self._snap(today))
        trader = self._trader()
        trader.position_tracker._equity = 0.0
        trader.position_tracker._daily_open_equity = 0.0

        with caplog.at_level("WARNING"):
            trader._recover_snapshot()

        assert trader.position_tracker._daily_open_equity == 0.0
        assert "equity unknown" in caplog.text


class TestProfitLockingTrail:
    """The trail that makes a profitable exit possible at all.

    Strategy stops are anchored to EMA50 in two regimes out of three, so a
    rising price left them following a slow average and they climbed above the
    entry so rarely that the operator never saw a sale close in profit.  This
    trail is anchored to the price and applied ON TOP of the strategy stop:
    it may only ever tighten what the strategy asked for.
    """

    CFG = {
        "enabled": True,
        "activation_atr": 1.0,
        "distance_atr": {"low": 2.5, "mid": 2.0, "high": 3.0},
    }

    def _trader(self, cfg=None):
        trader = object.__new__(main.LiveTrader)
        trader._trailing_cfg = self.CFG if cfg is None else cfg
        return trader

    def _call(self, trader, entry, price, atr=1.0, stop=None, regime=None):
        # The live ratchet (and the back-tester's) applies the trail through
        # core.regime_strategies.profit_trail_stop with the trader's config.
        from core.hmm_engine import VolRegime
        from core.regime_strategies import profit_trail_stop
        regime = regime if regime is not None else VolRegime.MID
        return profit_trail_stop(
            entry, price, atr, regime.value.lower(),
            entry - 5.0 if stop is None else stop,
            trader._trailing_cfg,
        )

    # ── the trail stays out of the way until it has earned the right ────────
    def test_disabled_leaves_the_strategy_stop_alone(self):
        trader = self._trader({"enabled": False})
        assert self._call(trader, entry=100.0, price=120.0) == 95.0

    def test_a_trade_not_yet_ahead_keeps_the_strategy_stop(self):
        """Entry risk must stay exactly what position sizing assumed."""
        trader = self._trader()
        # +0.5 ATR of gain, activation is 1.0 ATR
        assert self._call(trader, entry=100.0, price=100.5, atr=1.0) == 95.0

    def test_a_losing_trade_keeps_the_strategy_stop(self):
        trader = self._trader()
        assert self._call(trader, entry=100.0, price=97.0) == 95.0

    def test_it_never_loosens_a_tighter_strategy_stop(self):
        """max(), not replacement: protection may only ever improve."""
        trader = self._trader()
        # price 110, mid trail = 110 - 2*1 = 108; strategy stop already 109
        assert self._call(trader, entry=100.0, price=110.0, atr=1.0, stop=109.0) == 109.0

    # ── and does its job once armed ─────────────────────────────────────────
    def test_it_tightens_once_the_trade_is_ahead(self):
        trader = self._trader()
        # gain 10 ATR ≥ activation; mid trail = 110 - 2*1 = 108 > 95
        assert self._call(trader, entry=100.0, price=110.0, atr=1.0) == pytest.approx(108.0)

    def test_it_locks_the_stop_above_the_entry(self):
        """The whole point: the exit becomes a sale in profit."""
        trader = self._trader()
        stop = self._call(trader, entry=100.0, price=110.0, atr=1.0)
        assert stop > 100.0, "a stop-out here would book a gain, not a loss"

    def test_each_regime_uses_its_own_distance(self):
        from core.hmm_engine import VolRegime
        trader = self._trader()
        low  = self._call(trader, 100.0, 120.0, atr=2.0, regime=VolRegime.LOW)
        mid  = self._call(trader, 100.0, 120.0, atr=2.0, regime=VolRegime.MID)
        high = self._call(trader, 100.0, 120.0, atr=2.0, regime=VolRegime.HIGH)
        assert low  == pytest.approx(120.0 - 2.5 * 2.0)   # 115.0
        assert mid  == pytest.approx(120.0 - 2.0 * 2.0)   # 116.0
        assert high == pytest.approx(120.0 - 3.0 * 2.0)   # 114.0
        assert high < low < mid, "HIGH vol must give the position the most room"

    def test_the_trail_ratchets_and_never_gives_ground(self):
        """Feeding a rising then falling price must never lower the stop."""
        trader = self._trader()
        stop = 95.0
        for price in (108.0, 112.0, 118.0, 115.0, 111.0):
            proposed = self._call(trader, 100.0, price, atr=1.0, stop=stop)
            stop = max(stop, proposed)        # modify_stop refuses to widen
        assert stop == pytest.approx(116.0)   # the high-water mark, 118 - 2

    # ── degenerate inputs must not move anything ────────────────────────────
    def test_a_missing_atr_changes_nothing(self):
        trader = self._trader()
        assert self._call(trader, entry=100.0, price=120.0, atr=0.0) == 95.0

    def test_an_unknown_entry_price_changes_nothing(self):
        trader = self._trader()
        assert self._call(trader, entry=0.0, price=120.0) == -5.0

    def test_a_malformed_distance_falls_back_instead_of_raising(self):
        trader = self._trader({
            "enabled": True, "activation_atr": 1.0,
            "distance_atr": {"mid": "non-un-numero"},
        })
        assert self._call(trader, entry=100.0, price=110.0, atr=1.0) == pytest.approx(108.0)


class TestShippedTrailingConfig:
    """The shipped defaults must keep the property they were chosen for.

    distance_atr <= activation_atr in every regime, so the moment the trail
    arms the stop sits at or above the entry: arming means the trade can no
    longer end as a loss.  A well-meant tweak to one number could quietly undo
    that, and nothing else in the system would notice.
    """

    def _cfg(self):
        import yaml, pathlib
        root = pathlib.Path(__file__).resolve().parent.parent
        cfg = yaml.safe_load((root / "config" / "settings.yaml").read_text(encoding="utf-8"))
        return cfg["strategy"]["trailing_stop"]

    def test_arming_can_never_leave_the_stop_below_entry(self):
        cfg = self._cfg()
        activation = float(cfg["activation_atr"])
        for regime, distance in cfg["distance_atr"].items():
            assert float(distance) <= activation, (
                f"{regime}: distance {distance} > activation {activation} — "
                "the trail would arm with the stop still under water"
            )

    def test_every_regime_has_a_distance(self):
        assert set(self._cfg()["distance_atr"]) == {"low", "mid", "high"}

    def test_high_vol_is_given_at_least_as_much_room_as_mid(self):
        d = self._cfg()["distance_atr"]
        assert float(d["high"]) >= float(d["mid"])
