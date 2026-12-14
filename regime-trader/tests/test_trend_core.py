"""
tests/test_trend_core.py
========================
strategy.mode: trend_core — the band rule (core/trend_core.py) and the live
loop's use of it (main.LiveTrader._trend_core_step).
"""

from __future__ import annotations

import collections
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

import main
from core.regime_strategies import Direction
from core.trend_core import (
    DOWN,
    UP,
    TrendCoreConfig,
    band_state,
    decide,
    target_weights,
)

CFG = TrendCoreConfig(signal_symbol="SPY", sma_days=5, band=0.02,
                      holdings={"SSO": 1.0}, cash_buffer=0.02)


def _closes(values, end="2026-12-11"):
    return pd.Series(values, index=pd.bdate_range(end=end, periods=len(values)), dtype=float)


# ── the rule ─────────────────────────────────────────────────────────────────

class TestBandState:
    def test_cash_until_the_average_exists(self):
        s = band_state(_closes([200, 200, 200, 200]), 5, 0.02)
        assert (s == 0.0).all()

    def test_goes_in_only_above_the_upper_band(self):
        flat = [100.0] * 5
        # SMA of the last five closes, upper band 2 % above it
        assert band_state(_closes(flat + [101.5]), 5, 0.02).iloc[-1] == 0.0   # inside the band
        assert band_state(_closes(flat + [103.0]), 5, 0.02).iloc[-1] == 1.0   # SMA 100.6, upper 102.6

    def test_inside_the_band_the_previous_state_stands(self):
        up   = band_state(_closes([100.0] * 5 + [103.0, 102.0]), 5, 0.02)       # SMA ~101, close 102
        down = band_state(_closes([100.0] * 5 + [97.0, 99.5]), 5, 0.02)         # SMA ~99.3, close 99.5
        assert up.iloc[-1] == 1.0
        assert down.iloc[-1] == 0.0

    def test_goes_out_only_below_the_lower_band(self):
        s = band_state(_closes([100.0] * 5 + [103.0, 99.0, 96.0]), 5, 0.02)
        assert list(s.iloc[-3:]) == [1.0, 1.0, 0.0]


class TestDecide:
    def test_none_with_too_little_history(self):
        assert decide(_closes([100.0] * 5), CFG) is None                  # needs sma_days + 1

    def test_reports_the_numbers_behind_the_state(self):
        d = decide(_closes([100.0] * 5 + [103.0]), CFG)
        assert d.invested and d.label == UP
        assert d.close == 103.0
        assert d.sma == pytest.approx(100.6)
        assert d.upper == pytest.approx(100.6 * 1.02)
        assert d.lower == pytest.approx(100.6 * 0.98)
        assert d.asof == pd.Timestamp("2026-12-11")


class TestTargets:
    def test_invested_holds_the_holdings_less_the_cash_buffer(self):
        d = decide(_closes([100.0] * 5 + [103.0]), CFG)
        assert target_weights(d, CFG) == {"SSO": pytest.approx(0.98)}

    def test_out_holds_nothing(self):
        d = decide(_closes([100.0] * 6), CFG)
        assert d.label == DOWN
        assert target_weights(d, CFG) == {"SSO": 0.0}

    def test_anything_else_held_is_sold(self):
        d = decide(_closes([100.0] * 5 + [103.0]), CFG)
        t = target_weights(d, CFG, held=["iwm", "SSO"])
        assert t == {"SSO": pytest.approx(0.98), "IWM": 0.0}


class TestConfig:
    def test_defaults(self):
        c = TrendCoreConfig.from_config({"strategy": {}})
        assert (c.signal_symbol, c.sma_days, c.band, c.holdings, c.cash_buffer) == \
               ("SPY", 200, 0.02, {"SSO": 1.0}, 0.02)

    @pytest.mark.parametrize("raw", [
        {"sma_days": 1},
        {"band": 0.6},
        {"band": -0.01},
        {"cash_buffer": 1.0},
        {"holdings": {}},
        {"holdings": {"SSO": -0.1}},
        {"holdings": {"SSO": 0.7, "SPY": 0.5}},
    ])
    def test_bad_values_are_refused(self, raw):
        with pytest.raises(ValueError):
            TrendCoreConfig.from_config({"strategy": {"trend_core": raw}})

    def test_the_shipped_profile_loads(self):
        config = main.load_config("config/settings_trend_core.yaml")
        assert config["strategy"]["mode"] == "trend_core"
        c = TrendCoreConfig.from_config(config)
        assert c.holdings == {"SSO": 1.0} and c.sma_days == 200 and c.band == 0.02
        assert set(config["broker"]["symbols"]) >= {"SPY", "SSO"}
        # a 2× fund must not trip the breaker on an ordinary bad day
        assert config["risk"]["daily_dd_halt"] > 0.5
        assert config["risk"]["max_dd_from_peak"] >= 0.45


# ── the live loop ────────────────────────────────────────────────────────────

DAY1 = pd.Timestamp("2026-12-11")
DAY2 = pd.Timestamp("2026-12-14")


def _bar(sym, day, close):
    return {"symbol": sym, "timestamp": day + pd.Timedelta(hours=5),
            "open": close, "high": close, "low": close, "close": close, "volume": 1.0}


@pytest.fixture
def bot(monkeypatch):
    monkeypatch.setattr(main, "_is_market_hours", lambda: True)
    b = object.__new__(main.LiveTrader)
    b.today = DAY2
    monkeypatch.setattr(main, "_ny_today", lambda: b.today)
    b.symbols      = ["SPY", "SSO"]
    b._broker_cfg  = {"timeframe": "1Day"}
    b._risk_cfg    = {"max_daily_trades": 150}
    b._trend_cfg   = CFG
    b._trend_decision = None
    b._last_regime_name = "CRASH"
    b._signals_paused   = False
    b._daily_trades     = 0
    b._bar_count        = 0
    b._last_targets     = {}
    b._bar_buffers = {s: collections.deque(maxlen=main._BAR_BUFFER_SIZE) for s in b.symbols}
    b.dry_run = False

    b.positions = {}
    b.position_tracker = MagicMock()
    b.position_tracker.get_notionals.side_effect = lambda: dict(b.positions)
    b.position_tracker.get_metrics.return_value = SimpleNamespace(total_nav=200.0)
    b.market_data = MagicMock()
    b.market_data.get_latest_prices.side_effect = lambda syms: {s: 50.0 for s in syms}
    b.circuit_breaker = MagicMock()
    b.circuit_breaker.is_lock_file_present.return_value = False
    b.order_executor = MagicMock()
    b.order_executor.execute_signal.return_value = []
    b.telegram = MagicMock()
    for name in ("_roll_session_counters", "_refresh_dashboard", "_save_snapshot_now",
                 "_record_event", "_report_orders", "_update_market_regime",
                 "_check_circuit_breaker", "_update_trailing_stops"):
        setattr(b, name, MagicMock())
    return b


def _history(bot, closes):
    days = pd.bdate_range(end=DAY1, periods=len(closes))
    for d, c in zip(days, closes):
        bot._bar_buffers["SPY"].append({**_bar("SPY", d, c), "timestamp": d})
        bot._bar_buffers["SSO"].append({**_bar("SSO", d, 50.0), "timestamp": d})


def _signals(bot):
    return [c.kwargs["signal"] for c in bot.order_executor.execute_signal.call_args_list]


def test_uptrend_buys_the_holding_and_skips_the_regime_pipeline(bot):
    _history(bot, [100.0] * 5 + [103.0])
    bot._process_bar(_bar("SPY", DAY2, 104.0))
    sigs = _signals(bot)
    assert [(s.symbol, s.direction, s.position_size_pct) for s in sigs] == \
           [("SSO", Direction.LONG, pytest.approx(0.98))]
    assert sigs[0].stop_loss is None                         # no protective stop in this mode
    assert bot._last_regime_name == UP
    bot._update_market_regime.assert_not_called()
    bot._check_circuit_breaker.assert_not_called()
    bot._update_trailing_stops.assert_not_called()
    bot.telegram.notify_regime_change.assert_called_once()  # CRASH → TREND_UP


def test_decided_once_per_session_on_completed_bars(bot):
    _history(bot, [100.0] * 5 + [103.0])                    # through DAY1: invested
    for close in (90.0, 80.0, 70.0):                        # today's unfinished bar crashes
        bot._process_bar(_bar("SPY", DAY2, close))
    assert bot._trend_decision[1].asof == DAY1
    assert all(s.direction == Direction.LONG for s in _signals(bot))
    assert bot.order_executor.execute_signal.call_count == 3   # handed back on every poll
    assert bot.telegram.notify_regime_change.call_count == 1


def test_downtrend_sells_the_holding_and_any_leftover(bot):
    _history(bot, [100.0] * 6)
    bot.positions = {"SSO": 150.0, "IWM": 30.0}
    bot._process_bar(_bar("SPY", DAY2, 100.0))
    got = {s.symbol: (s.direction, s.position_size_pct) for s in _signals(bot)}
    assert got == {"SSO": (Direction.FLAT, 0.0), "IWM": (Direction.FLAT, 0.0)}


def test_halt_lock_blocks_buys_not_sells(bot):
    bot.circuit_breaker.is_lock_file_present.return_value = True
    _history(bot, [100.0] * 5 + [103.0])
    bot.positions = {"IWM": 30.0}
    bot._process_bar(_bar("SPY", DAY2, 104.0))
    assert [s.symbol for s in _signals(bot)] == ["IWM"]


def test_nothing_outside_hours_before_todays_bar_or_when_paused(bot, monkeypatch):
    _history(bot, [100.0] * 5 + [103.0])
    bot._process_bar(_bar("SPY", DAY1, 103.0))              # yesterday's bar still served
    bot._signals_paused = True
    bot._process_bar(_bar("SPY", DAY2, 104.0))
    bot._signals_paused = False
    monkeypatch.setattr(main, "_is_market_hours", lambda: False)
    bot._process_bar(_bar("SPY", DAY2, 104.0))
    bot.order_executor.execute_signal.assert_not_called()


def test_too_little_history_decides_nothing(bot):
    _history(bot, [100.0] * 4)
    bot._process_bar(_bar("SPY", DAY2, 104.0))
    assert bot._trend_decision is None
    bot.order_executor.execute_signal.assert_not_called()


def test_init_checks_symbols_and_timeframe():
    import copy
    base = main.load_config("config/settings_trend_core.yaml")
    bad_syms = copy.deepcopy(base)
    bad_syms["broker"]["symbols"] = ["SPY"]
    with pytest.raises(ValueError, match="SSO"):
        main.LiveTrader(bad_syms, dry_run=True)
    bad_tf = copy.deepcopy(base)
    bad_tf["broker"]["timeframe"] = "5Min"
    with pytest.raises(ValueError, match="daily"):
        main.LiveTrader(bad_tf, dry_run=True)
    bad_mode = copy.deepcopy(base)
    bad_mode["strategy"]["mode"] = "momentum"
    with pytest.raises(ValueError, match="strategy.mode"):
        main.LiveTrader(bad_mode, dry_run=True)


def test_backtest_and_stress_refuse_this_mode(caplog):
    config = main.load_config("config/settings_trend_core.yaml")
    args = SimpleNamespace(start=None, end=None, compare=False, export=None, verbose=False)
    main.run_backtest(config, args)
    main.run_stress(config, args)
    assert sum("tools/trend_core_backtest.py" in r.getMessage() for r in caplog.records) == 2
