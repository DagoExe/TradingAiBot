"""
tests/test_daily_session.py
===========================
With timeframe=1Day the poller re-delivers today's unfinished bar every five
minutes.  The regime and the signals must be computed once per session, from
completed bars only, and then reused — never re-sized on each intraday poll.
"""

from __future__ import annotations

import collections
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

import main
from core.regime_strategies import StopPolicy


SYMS = ["SPY", "GOOGL"]
DAY1 = pd.Timestamp("2026-09-29")
DAY2 = pd.Timestamp("2026-09-30")


def _bar(sym, day, close):
    return {"symbol": sym, "timestamp": day + pd.Timedelta(hours=4),
            "open": close, "high": close, "low": close, "close": close,
            "volume": 1_000.0}


@pytest.fixture
def bot(monkeypatch):
    monkeypatch.setattr(main, "_is_market_hours", lambda: True)
    b = object.__new__(main.LiveTrader)
    b.today = DAY2
    monkeypatch.setattr(main, "_ny_today", lambda: b.today)
    b.symbols        = SYMS
    b._broker_cfg    = {"timeframe": "1Day"}
    b._bar_buffers   = {s: collections.deque(maxlen=main._BAR_BUFFER_SIZE) for s in SYMS}
    days = pd.bdate_range(end=DAY1, periods=main._FEATURE_MIN_BARS)
    for s in SYMS:
        for d in days:
            b._bar_buffers[s].append({**_bar(s, d, 100.0), "timestamp": d})
    b._current_regime_state = None
    b._last_regime_name     = "UNKNOWN"
    b._regime_asof          = None
    b._day_signals          = {}
    b._gap_logged           = set()
    b._planned_slots        = None
    b._stop_outs            = {}
    b._stop_policy          = StopPolicy()
    b._signals_paused       = False
    b._bar_count            = 0
    b.position_tracker = MagicMock()
    b.hmm_engine       = MagicMock(is_flickering=MagicMock(return_value=False))
    for name in ("_roll_session_counters", "_update_trailing_stops",
                 "_check_circuit_breaker", "_refresh_dashboard",
                 "_save_snapshot_now", "_retrain_weekly"):
        setattr(b, name, MagicMock())
    b._should_retrain = MagicMock(return_value=False)

    b.regime_calls = []

    def _regime(primary, bars_df=None):
        b.regime_calls.append(bars_df.index[-1])
        b._current_regime_state = SimpleNamespace(is_confirmed=True)
        b._last_regime_name = "BULL"
        return True
    b._update_market_regime = _regime

    b.signal_inputs = []

    def _gen(symbols, bars_by_symbol, regime_state, is_flickering):
        df = bars_by_symbol[symbols[0]]
        b.signal_inputs.append((symbols[0], df.index[-1], float(df["close"].iloc[-1])))
        return [SimpleNamespace(symbol=symbols[0], stop_loss=90.0,
                                direction="LONG", position_size_pct=0.10)]
    b.orchestrator = SimpleNamespace(generate_signals=_gen)
    b._execute_signals = MagicMock()
    return b


def test_signals_computed_once_per_session_on_completed_bars(bot):
    for close in (101.0, 102.5, 99.8, 103.0):          # four intraday polls
        for s in SYMS:
            bot._process_bar(_bar(s, DAY2, close))

    # One regime pass and one signal pass per symbol, all on bars through DAY1.
    assert bot.regime_calls == [DAY1]
    assert bot.signal_inputs == [("SPY", DAY1, 100.0), ("GOOGL", DAY1, 100.0)]
    # The cached signals are still handed to the executor on every poll.
    assert bot._execute_signals.call_count == 4 * len(SYMS)


def test_new_session_recomputes(bot):
    for s in SYMS:
        bot._process_bar(_bar(s, DAY2, 101.0))
    day3 = pd.Timestamp("2026-10-01")
    bot.today = day3
    for s in SYMS:
        bot._process_bar(_bar(s, day3, 104.0))
    assert bot.regime_calls == [DAY1, DAY2]
    assert [x[1] for x in bot.signal_inputs] == [DAY1, DAY1, DAY2, DAY2]
    assert bot.signal_inputs[-1][2] == 101.0            # DAY2's final close


def test_stale_symbol_does_not_roll_regime_back(bot):
    bot._process_bar(_bar("SPY", DAY2, 101.0))
    bot._process_bar(_bar("GOOGL", DAY1, 100.0))       # no print yet today
    assert bot.regime_calls == [DAY1]


def test_no_signals_outside_market_hours(bot, monkeypatch):
    monkeypatch.setattr(main, "_is_market_hours", lambda: False)
    for s in SYMS:
        bot._process_bar(_bar(s, DAY2, 101.0))
    assert bot.signal_inputs == []
    bot._execute_signals.assert_not_called()


def test_gap_below_signal_stop_skips_buy(bot):
    bot._process_bar(_bar("SPY", DAY2, 89.0))          # below the 90.0 stop
    bot._execute_signals.assert_not_called()


def test_intraday_update_does_not_count_as_holding_bar(bot):
    for close in (101.0, 102.0, 103.0):
        bot._process_bar(_bar("SPY", DAY2, close))
    assert bot.position_tracker.increment_holding_bars.call_count == 1


def test_yesterdays_bar_at_the_open_is_not_this_session(bot):
    """At 13:30 the poller still hands back yesterday's bar."""
    bot.today = pd.Timestamp("2026-10-01")
    for s in SYMS:
        bot._process_bar(_bar(s, DAY2, 101.0))
    assert bot.signal_inputs == []
    bot._execute_signals.assert_not_called()


def test_yesterdays_cached_signals_are_not_replayed(bot):
    for s in SYMS:
        bot._process_bar(_bar(s, DAY2, 101.0))
    bot._execute_signals.reset_mock()
    bot.today = pd.Timestamp("2026-10-01")
    for s in SYMS:
        bot._process_bar(_bar(s, DAY2, 101.0))   # still yesterday's bar
    bot._execute_signals.assert_not_called()


def test_session_plan_counts_every_symbol_before_the_first_order(bot):
    """The first order of the day must already be sized against the full plan."""
    seen = []
    bot._execute_signals.side_effect = lambda sigs, rs: seen.append(bot._planned_slots)
    bot._process_bar(_bar("SPY", DAY2, 101.0))         # GOOGL has no bar yet today
    assert seen == [(DAY2, 2)]


def _correlated_book(bot):
    """SPY and QQQ moving together, GOOGL on its own."""
    import numpy as np
    rng   = np.random.default_rng(7)
    days  = pd.bdate_range(end=DAY1, periods=main._FEATURE_MIN_BARS)
    walk  = 100 * np.cumprod(1 + rng.normal(0, 0.01, len(days)))
    other = 100 * np.cumprod(1 + rng.normal(0, 0.01, len(days)))
    series = {"SPY": walk, "QQQ": walk * 1.5, "GOOGL": other}
    bot.symbols = list(series)
    bot._bar_buffers = {}
    for sym, closes in series.items():
        bot._bar_buffers[sym] = collections.deque(
            ({**_bar(sym, d, float(c)), "timestamp": d} for d, c in zip(days, closes)),
            maxlen=main._BAR_BUFFER_SIZE,
        )


def test_plan_leaves_out_a_symbol_correlation_will_refuse(bot):
    _correlated_book(bot)
    bot.position_tracker.get_notionals.return_value = {}
    bot._process_bar(_bar("SPY", DAY2, 101.0))
    # SPY goes out first and is admitted; QQQ would then be refused.
    assert bot._planned_slots == (DAY2, 2)


def test_plan_counts_the_held_one_not_the_newcomer(bot):
    _correlated_book(bot)
    bot.position_tracker.get_notionals.return_value = {"QQQ": 5_000.0}
    bot._process_bar(_bar("SPY", DAY2, 101.0))
    # QQQ is held, so SPY is the one refused: QQQ + GOOGL.
    assert bot._planned_slots == (DAY2, 2)
