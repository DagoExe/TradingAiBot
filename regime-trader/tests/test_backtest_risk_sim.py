"""Backtester: protective stops and the drawdown circuit breaker (backtest.simulate_*)."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from backtest.backtester import Backtester, FoldIndices, SimulationState
from core.regime_strategies import Direction, Signal

SLIP = 0.0005


def _cfg(stops=False, breaker=False, **risk):
    return {
        "backtest": {"train_window": 120, "test_window": 60, "step_size": 60,
                     "slippage_pct": SLIP, "initial_capital": 100_000,
                     "simulate_stops": stops, "simulate_circuit_breaker": breaker,
                     "halt_all_resume_bars": 5},
        "hmm": {}, "broker": {"timeframe": "1Day"},
        "strategy": {"rebalance_threshold": 0.10,
                     "trailing_stop": {"enabled": True, "activation_atr": 1.5,
                                       "distance_atr": {"low": 1.5, "mid": 1.5, "high": 1.5}}},
        "risk": {"max_risk_per_trade": 0.01, "max_exposure": 0.80, "max_leverage": 1.0,
                 "max_single_position": 0.90, "max_concurrent": 5,
                 "daily_dd_reduce": 0.02, "daily_dd_halt": 0.03,
                 "weekly_dd_reduce": 0.05, "weekly_dd_halt": 0.07,
                 "max_dd_from_peak": 0.10, **risk},
    }


def _state(syms=("SPY",), cash=100_000.0):
    return SimulationState(equity=cash, cash=cash, positions={s: 0.0 for s in syms},
                           current_allocation=0.0, pending_rebalance=False,
                           pending_allocation=0.0, peak_equity=cash, daily_open_equity=cash)


# ── profit trail ─────────────────────────────────────────────────────────────

class TestProfitTrail:
    def test_trail_arms_once_far_enough_ahead_and_only_tightens(self):
        bt = Backtester(_cfg(stops=True), ["SPY"])
        # entry 100, atr 2: arms at +3.  price 106 -> trail 106 - 1.5*2 = 103 > strategy stop 95
        assert bt._profit_trail(100, 106, 2, "mid", 95) == pytest.approx(103)
        # not armed yet
        assert bt._profit_trail(100, 102, 2, "mid", 95) == 95
        # trail looser than the strategy stop -> the strategy stop stays
        assert bt._profit_trail(100, 106, 2, "mid", 104) == 104

    def test_disabled_trail_leaves_the_strategy_stop(self):
        cfg = _cfg(stops=True)
        cfg["strategy"]["trailing_stop"]["enabled"] = False
        assert Backtester(cfg, ["SPY"])._profit_trail(100, 120, 2, "mid", 95) == 95


# ── stop fills ───────────────────────────────────────────────────────────────

class TestCheckStops:
    def _hit(self, open_, low, stop=95.0, qty=100.0):
        bt = Backtester(_cfg(stops=True), ["SPY"])
        st = _state(cash=0.0)
        st.positions["SPY"], st.stops["SPY"], st.entry_prices["SPY"] = qty, stop, 100.0
        n = bt._check_stops(st, pd.Timestamp("2024-03-01"), {"SPY": open_}, {"SPY": low}, 0)
        return bt, st, n

    def test_touch_fills_at_the_stop(self):
        bt, st, n = self._hit(open_=100.0, low=94.0)
        assert n == 1 and st.positions["SPY"] == 0.0
        assert st.cash == pytest.approx(100 * 95.0 * (1 - SLIP))
        assert "SPY" in st.stopped and "SPY" not in st.stops
        assert bt._events[0]["type"] == "stop" and not bt._events[0]["gap"]

    def test_gap_through_the_stop_fills_at_the_open(self):
        bt, st, _ = self._hit(open_=90.0, low=88.0)
        assert st.cash == pytest.approx(100 * 90.0 * (1 - SLIP))
        assert bt._events[0]["gap"] is True

    def test_low_above_the_stop_does_nothing(self):
        _, st, n = self._hit(open_=100.0, low=95.5)
        assert n == 0 and st.positions["SPY"] == 100.0


class TestStopBookkeeping:
    def test_ratchet_only_moves_up_and_respects_the_price_ceiling(self):
        bt = Backtester(_cfg(stops=True), ["SPY"])
        st = _state()
        st.positions["SPY"], st.entry_prices["SPY"], st.stops["SPY"] = 10.0, 100.0, 95.0

        def sig(stop):
            return Signal(symbol="SPY", direction=Direction.LONG, confidence=0.9, entry_price=100.0,
                          stop_loss=stop, take_profit=None, position_size_pct=0.5, leverage=1.0,
                          regime_id=0, regime_name="BULL", regime_probability=0.9, timestamp=None,
                          reasoning="", strategy_name="MidVolCautious",
                          metadata={"atr": 2.0, "vol_tier": "MID"})

        bt._ratchet_stops(st, {"SPY": sig(97.0)}, {"SPY": 101.0})
        assert st.stops["SPY"] == pytest.approx(97.0)
        bt._ratchet_stops(st, {"SPY": sig(90.0)}, {"SPY": 101.0})      # looser: ignored
        assert st.stops["SPY"] == pytest.approx(97.0)
        bt._ratchet_stops(st, {"SPY": sig(120.0)}, {"SPY": 101.0})     # above price - 0.5 atr
        assert st.stops["SPY"] == pytest.approx(100.0)

    def test_entry_tracking_averages_adds_and_clears_on_exit(self):
        st = _state()
        Backtester._track_entry(st, "SPY", 0.0, 10.0, 100.0, 95.0)
        Backtester._track_entry(st, "SPY", 10.0, 20.0, 110.0, 99.0)
        assert st.entry_prices["SPY"] == pytest.approx(105.0)
        assert st.stops["SPY"] == 99.0                                  # the tighter of the two
        Backtester._track_entry(st, "SPY", 20.0, 0.0, 120.0, None)
        assert "SPY" not in st.entry_prices and "SPY" not in st.stops


# ── full simulation on synthetic bars ────────────────────────────────────────

def _bars(n=260, shock_at=None, shock=(1.0, 0.85, 0.90), seed=1):
    """Flat price near 100 with a little noise; one optional crash bar (open, low, close ratios)."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-01-02", periods=n)
    close = 100 + rng.normal(0, 0.05, n)
    opn, low = close.copy(), close - 0.1
    if shock_at is not None:
        o, lo, c = shock
        opn[shock_at], low[shock_at], close[shock_at] = 100 * o, 100 * lo, 100 * c
    return pd.DataFrame({"open": opn, "high": np.maximum(opn, close) + 0.1, "low": low,
                         "close": close, "volume": 1e6}, index=idx)


def _stub_orchestrator(stop_gap):
    def generate(symbols, current_bars, regime_state, flicker):
        out = []
        for s in symbols:
            px = float(current_bars[s]["close"].iloc[-1])
            out.append(Signal(symbol=s, direction=Direction.LONG, confidence=0.9, entry_price=px,
                              stop_loss=px - stop_gap, take_profit=None, position_size_pct=0.95,
                              leverage=1.0, regime_id=0, regime_name="BULL",
                              regime_probability=0.9, timestamp=None, reasoning="",
                              strategy_name="MidVolCautious",
                              metadata={"atr": max(stop_gap / 2, 0.01), "vol_tier": "MID"}))
        return out
    return SimpleNamespace(generate_signals=generate)


def _stub_engine():
    eng = MagicMock()
    eng.update_regime_online.return_value = SimpleNamespace(
        label="BULL", probability=0.9, is_confirmed=True, vol_regime="MID")
    eng.is_flickering.return_value = False
    return eng


def _simulate(cfg, bars, stop_gap):
    bt = Backtester(cfg, ["SPY"])
    fi = FoldIndices(0, 0, 200, 200, len(bars))
    nav, _, trades = bt._run_oos_simulation({"SPY": bars}, fi, _stub_engine(),
                                            _stub_orchestrator(stop_gap), 100_000.0)
    return bt, nav, trades


SHOCK_AT = 215


class TestStopsInTheSimulation:
    def test_stop_out_is_logged_filled_at_the_stop_and_then_bought_back(self):
        bars = _bars(shock_at=SHOCK_AT, shock=(1.0, 0.90, 0.95))
        bt, nav, trades = _simulate(_cfg(stops=True), bars, stop_gap=2.0)
        stops = [e for e in bt._events if e["type"] == "stop"]
        assert len(stops) >= 1
        first = stops[0]
        assert first["timestamp"] == bars.index[SHOCK_AT]
        assert first["price"] == pytest.approx((bars["close"].iloc[SHOCK_AT - 1] - 2.0) * (1 - SLIP), rel=0.02)
        # the loss is the stop distance, not the 10% low of the bar
        assert -0.04 < first["pnl_pct"] < 0
        # flat while the signal stays LONG -> bought back (a trade after the stop-out)
        assert (trades["timestamp"] > bars.index[SHOCK_AT]).any()

    def test_without_the_flag_there_are_no_stops_and_the_crash_is_taken_in_full(self):
        bars = _bars(shock_at=SHOCK_AT, shock=(1.0, 0.90, 0.95))
        bt_off, nav_off, _ = _simulate(_cfg(stops=False), bars, stop_gap=2.0)
        bt_on,  nav_on,  _ = _simulate(_cfg(stops=True),  bars, stop_gap=2.0)
        assert bt_off._events == []
        day = bars.index[SHOCK_AT]
        assert nav_on.loc[day] > nav_off.loc[day]          # the stop saved the difference

    def test_gap_down_through_the_stop_fills_at_the_open(self):
        bars = _bars(shock_at=SHOCK_AT, shock=(0.93, 0.90, 0.92))
        bt, *_ = _simulate(_cfg(stops=True), bars, stop_gap=2.0)
        ev = [e for e in bt._events if e["type"] == "stop"][0]
        assert ev["gap"] is True
        assert ev["price"] == pytest.approx(93.0 * (1 - SLIP), rel=0.01)


class TestBreakerInTheSimulation:
    def test_big_down_day_liquidates_at_the_threshold_and_stays_flat(self):
        bars = _bars(shock_at=SHOCK_AT, shock=(1.0, 0.88, 0.90))     # -10% day, ~80% invested
        bt, nav, trades = _simulate(_cfg(breaker=True), bars, stop_gap=0.5)
        ev = [e for e in bt._events if e["type"] == "breaker"]
        assert ev and ev[0]["level"] in ("HALT_DAILY", "HALT_WEEKLY")
        day, prev = bars.index[SHOCK_AT], bars.index[SHOCK_AT - 1]
        loss = nav.loc[day] / nav.loc[prev] - 1
        assert -0.075 < loss < -0.02            # capped near the breaker, far from the 8% close loss
        assert nav.loc[bars.index[SHOCK_AT + 1]] == pytest.approx(nav.loc[day])   # flat next day

    def test_no_breaker_takes_the_whole_loss(self):
        bars = _bars(shock_at=SHOCK_AT, shock=(1.0, 0.88, 0.90))
        _, nav, _ = _simulate(_cfg(breaker=False), bars, stop_gap=0.5)
        day, prev = bars.index[SHOCK_AT], bars.index[SHOCK_AT - 1]
        assert nav.loc[day] / nav.loc[prev] - 1 < -0.07

    def test_moderate_loss_halves_the_next_target(self):
        bars = _bars(shock_at=SHOCK_AT, shock=(1.0, 0.96, 0.965))    # -3.5% day -> ~-2.8% NAV
        bt, nav, trades = _simulate(_cfg(breaker=True), bars, stop_gap=0.5)
        assert not [e for e in bt._events if e["type"] == "breaker"]  # reduce, not halt
        after = trades[trades["timestamp"] > bars.index[SHOCK_AT]]
        before = trades[trades["timestamp"] <= bars.index[SHOCK_AT]]
        assert not after.empty
        assert after["target_alloc"].iloc[0] == pytest.approx(0.5 * before["target_alloc"].iloc[-1], rel=0.05)

    def test_halt_all_waits_then_restarts_from_a_fresh_peak(self):
        cfg = _cfg(breaker=True, daily_dd_halt=0.5, weekly_dd_halt=0.5,
                   daily_dd_reduce=0.5, weekly_dd_reduce=0.5, max_dd_from_peak=0.05)
        bars = _bars(shock_at=SHOCK_AT, shock=(1.0, 0.88, 0.90))
        bt, nav, trades = _simulate(cfg, bars, stop_gap=0.5)
        ev = [e for e in bt._events if e["type"] == "breaker"]
        assert ev and ev[0]["level"] == "HALT_ALL"
        halt_day = bars.index[SHOCK_AT]
        flat = nav.loc[halt_day:].iloc[:5]
        assert flat.nunique() == 1                                   # flat for halt_all_resume_bars
        assert len([e for e in ev if e["level"] == "HALT_ALL"]) == 1  # not re-fired on resume
        assert (trades["timestamp"] > bars.index[SHOCK_AT + 5]).any()   # trading resumes


class TestFlagsOffAreInert:
    def test_default_config_records_no_events(self):
        bars = _bars(shock_at=SHOCK_AT, shock=(1.0, 0.90, 0.95))
        bt, *_ = _simulate(_cfg(), bars, stop_gap=2.0)
        assert bt._events == []
        assert bt._bt_config.simulate_stops is False
        assert bt._bt_config.simulate_circuit_breaker is False
