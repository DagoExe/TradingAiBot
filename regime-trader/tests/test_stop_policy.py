"""
Stop churn controls: the shared stop formula and ratchet, re-entry rules after
a stop-out, the per-symbol back-test sizing, the exposure share, the SMA200
trend filter and the volatility-rank regime source.

Every setting defaults to the behaviour from before it existed; the tests
check both that default and what the setting changes.
"""
from __future__ import annotations

import collections
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

import main
from backtest.backtester import Backtester, FoldIndices
from core.hmm_engine import HMMEngine, VolRankEngine, VolRegime, build_regime_engine
from core.regime_strategies import (
    Direction,
    HighVolDefensiveStrategy,
    LowVolBullStrategy,
    MidVolCautiousStrategy,
    Signal,
    StopPolicy,
    ratchet_stop,
)
from core.risk_manager import (
    CircuitBreakerLevel,
    PortfolioState,
    Position,
    RejectionReason,
    RiskManager,
    plan_slots,
)

SLIP = 0.0005
TRAIL = {"enabled": True, "activation_atr": 1.5, "distance_atr": {"low": 1.5, "mid": 1.5, "high": 1.5}}


def _cfg(stops=None, sizing="pooled", sim_stops=True, **risk):
    return {
        "backtest": {"train_window": 120, "test_window": 60, "step_size": 60,
                     "slippage_pct": SLIP, "initial_capital": 100_000,
                     "simulate_stops": sim_stops, "simulate_circuit_breaker": False,
                     "sizing": sizing},
        "hmm": {}, "broker": {"timeframe": "1Day"},
        "strategy": {"rebalance_threshold": 0.10, "trailing_stop": dict(TRAIL),
                     "stops": stops or {}},
        "risk": {"max_risk_per_trade": 0.01, "max_exposure": 0.80, "max_leverage": 1.0,
                 "max_single_position": 0.90, "max_concurrent": 10, "max_daily_trades": 1000,
                 "daily_dd_reduce": 0.02, "daily_dd_halt": 0.03,
                 "weekly_dd_reduce": 0.05, "weekly_dd_halt": 0.07,
                 "max_dd_from_peak": 0.10, **risk},
    }


def _sig(sym="SPY", price=100.0, stop=99.0, size=0.95, tier="MID", **meta):
    return Signal(symbol=sym, direction=Direction.LONG, confidence=0.9, entry_price=price,
                  stop_loss=stop, take_profit=None, position_size_pct=size, leverage=1.0,
                  regime_id=0, regime_name="BULL", regime_probability=0.9, timestamp=None,
                  reasoning="", strategy_name="MidVolCautious",
                  metadata={"atr": 2.0, "vol_tier": tier, "ema50": price, **meta})


# ── StopPolicy ───────────────────────────────────────────────────────────────

class TestStopPolicy:
    def test_defaults_are_the_old_behaviour(self):
        p = StopPolicy.from_config({})
        assert p == StopPolicy(min_distance_atr=0.5, entry_grace_bars=0,
                               reentry_cooldown_bars=0, reentry_rule="none")
        assert not p.gates_reentry
        assert p.reentry_allowed(-1, 90.0, 100.0, 95.0)       # even inside the stop's session

    def test_read_from_the_strategy_section(self):
        p = StopPolicy.from_config({"strategy": {"stops": {
            "min_distance_atr": 2, "entry_grace_bars": 5,
            "reentry_cooldown_bars": 3, "reentry_rule": "RECLAIM_EMA50"}}})
        assert (p.min_distance_atr, p.entry_grace_bars, p.reentry_cooldown_bars, p.reentry_rule) \
            == (2.0, 5, 3, "reclaim_ema50")

    def test_unknown_rule_is_refused(self):
        with pytest.raises(ValueError):
            StopPolicy.from_config({"strategy": {"stops": {"reentry_rule": "someday"}}})

    def test_clamp_keeps_the_floor_below_the_price(self):
        p = StopPolicy(min_distance_atr=1.5)
        assert p.clamp(99.0, 100.0, 2.0) == pytest.approx(97.0)
        assert p.clamp(90.0, 100.0, 2.0) == 90.0               # already further away

    def test_cooldown_counts_completed_bars_after_the_stop_bar(self):
        p = StopPolicy(reentry_cooldown_bars=3)
        assert not p.reentry_allowed(-1, 100, 90, 95)          # same session (live)
        assert not p.reentry_allowed(0, 100, 90, 95)           # the stop bar's own close
        assert not p.reentry_allowed(2, 100, 90, 95)
        assert p.reentry_allowed(3, 100, 90, 95)
        assert p.reentry_allowed(None, 100, 90, 95)            # no stop-out on record

    def test_reclaim_rules_look_at_the_decision_close(self):
        ema = StopPolicy(reentry_rule="reclaim_ema50")
        assert not ema.reentry_allowed(0, 99.0, 100.0, 95.0)
        assert ema.reentry_allowed(0, 101.0, 100.0, 95.0)
        assert not ema.reentry_allowed(-1, 101.0, 100.0, 95.0)  # never inside the stop's session
        stp = StopPolicy(reentry_rule="reclaim_stop")
        assert not stp.reentry_allowed(4, 94.0, 90.0, 95.0)
        assert stp.reentry_allowed(4, 96.0, 99.0, 95.0)


# ── the one stop formula ─────────────────────────────────────────────────────

class TestStrategyStops:
    @pytest.mark.parametrize("cls", [LowVolBullStrategy, MidVolCautiousStrategy, HighVolDefensiveStrategy])
    def test_default_floor_is_half_an_atr(self, cls):
        s = cls({})
        # price well below EMA50: every EMA-anchored formula sits above the price
        assert s.stop_from(100.0, 120.0, 2.0) == pytest.approx(99.0)

    @pytest.mark.parametrize("cls", [LowVolBullStrategy, MidVolCautiousStrategy, HighVolDefensiveStrategy])
    def test_floor_follows_the_setting(self, cls):
        s = cls({"strategy": {"stops": {"min_distance_atr": 2.0}}})
        assert s.stop_from(100.0, 120.0, 2.0) == pytest.approx(96.0)

    def test_formulas_unchanged_above_the_floor(self):
        assert LowVolBullStrategy({}).stop_from(100.0, 90.0, 2.0) == pytest.approx(94.0)   # price − 3 ATR
        assert MidVolCautiousStrategy({}).stop_from(100.0, 90.0, 2.0) == pytest.approx(89.0)
        assert HighVolDefensiveStrategy({}).stop_from(100.0, 90.0, 2.0) == pytest.approx(88.0)

    def test_signal_stop_is_stop_from(self):
        idx = pd.bdate_range("2023-01-02", periods=80)
        close = pd.Series(np.linspace(120, 100, 80), index=idx)
        bars = pd.DataFrame({"open": close, "high": close + 1, "low": close - 1,
                             "close": close, "volume": 1e6})
        rs = SimpleNamespace(label="BEAR", probability=0.9, state_id=0, timestamp=idx[-1],
                             consecutive_bars=5, in_transition=False)
        s = MidVolCautiousStrategy({"strategy": {"stops": {"min_distance_atr": 1.5}}})
        sig = s.generate_signal("SPY", bars, rs)
        assert sig.stop_loss == pytest.approx(
            s.stop_from(100.0, sig.metadata["ema50"], sig.metadata["atr"]))
        assert sig.stop_loss <= 100.0 - 1.5 * sig.metadata["atr"] + 1e-9


class TestRatchet:
    def _r(self, current, strat, bars_held, grace=0, price=100.0, entry=100.0):
        return ratchet_stop(current, strat, entry=entry, price=price, atr=2.0, tier="MID",
                            trailing_cfg=TRAIL, policy=StopPolicy(entry_grace_bars=grace),
                            bars_held=bars_held)

    def test_tightens_to_the_strategy_stop_and_never_loosens(self):
        assert self._r(90.0, 95.0, 0) == 95.0
        assert self._r(95.0, 90.0, 0) == 95.0

    def test_stays_half_an_atr_under_the_price(self):
        assert self._r(90.0, 120.0, 0) == pytest.approx(99.0)

    def test_grace_holds_the_entry_stop(self):
        assert self._r(90.0, 95.0, bars_held=2, grace=5) == 90.0
        assert self._r(90.0, 95.0, bars_held=5, grace=5) == 95.0

    def test_profit_trail_still_arms_during_grace(self):
        # 4 ATR ahead: trail = 108 − 1.5 × 2 = 105
        assert self._r(90.0, 95.0, bars_held=1, grace=5, price=108.0) == pytest.approx(105.0)


# ── back-test: re-entry after a stop-out ────────────────────────────────────

def _bars(n=260, shock_at=None, shock=(1.0, 0.90, 0.95), seed=1):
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
            out.append(_sig(s, price=px, stop=px - stop_gap, ema50=px - 1.0,
                            atr=max(stop_gap / 2, 0.01)))
        return out
    return SimpleNamespace(generate_signals=generate)


def _stub_engine():
    eng = MagicMock()
    eng.update_regime_online.return_value = SimpleNamespace(
        label="BULL", probability=0.9, is_confirmed=True, vol_regime="MID")
    eng.is_flickering.return_value = False
    eng.get_regime_flicker_rate.return_value = 0
    return eng


def _simulate(cfg, bars, stop_gap, syms=("SPY",)):
    bt = Backtester(cfg, list(syms))
    fi = FoldIndices(0, 0, 200, 200, len(bars))
    # independent noise per symbol: identical bars would be 100 % correlated
    # and the correlation check would refuse every symbol after the first
    by_sym = {s: (bars if i == 0 else _bars(len(bars), seed=i + 1)) for i, s in enumerate(syms)}
    nav, _, trades = bt._run_oos_simulation(by_sym, fi, _stub_engine(),
                                            _stub_orchestrator(stop_gap), 100_000.0)
    return bt, nav, trades


SHOCK_AT = 215


class TestBacktestReentry:
    def _first_buy_after_stop(self, cfg):
        bars = _bars(shock_at=SHOCK_AT)
        bt, nav, trades = _simulate(cfg, bars, stop_gap=2.0)
        stop_day = [e for e in bt._events if e["type"] == "stop"][0]["timestamp"]
        after = trades[trades["timestamp"] > stop_day]["timestamp"]
        return bars.index.get_loc(stop_day), bars.index.get_loc(after.iloc[0])

    def test_default_buys_back_at_the_next_open(self):
        stop_bar, buy_bar = self._first_buy_after_stop(_cfg())
        assert buy_bar == stop_bar + 1

    @pytest.mark.parametrize("n", [1, 3])
    def test_cooldown_waits_n_completed_bars(self, n):
        stop_bar, buy_bar = self._first_buy_after_stop(_cfg({"reentry_cooldown_bars": n}))
        assert buy_bar == stop_bar + n + 1

    def test_reclaim_stop_waits_for_a_close_above_the_fill(self):
        # after the shock the price returns near 100, above the ~98 fill: next open again
        stop_bar, buy_bar = self._first_buy_after_stop(_cfg({"reentry_rule": "reclaim_stop"}))
        assert buy_bar == stop_bar + 2           # the stop bar closes at 95, below the fill

    def test_stop_out_is_recorded_and_cleared_on_reentry(self):
        bars = _bars(shock_at=SHOCK_AT)
        bt = Backtester(_cfg({"reentry_cooldown_bars": 1000}), ["SPY"])
        fi = FoldIndices(0, 0, 200, 200, len(bars))
        bt._run_oos_simulation({"SPY": bars}, fi, _stub_engine(), _stub_orchestrator(2.0), 1e5)
        # cooldown never ends: the name stays flat, nothing traded after the stop
        assert len([e for e in bt._events if e["type"] == "stop"]) == 1


# ── back-test: per-symbol sizing through the live risk rules ─────────────────

class TestPerSymbolSizing:
    def test_unknown_mode_is_refused(self):
        with pytest.raises(ValueError):
            Backtester(_cfg(sizing="magic"), ["SPY"])

    def test_targets_come_from_validate_signal(self):
        cfg = _cfg(sizing="per_symbol", max_single_position=0.15, max_portfolio_risk=0.0)
        bt, nav, trades = _simulate(cfg, _bars(), stop_gap=2.0, syms=("AAA", "BBB"))
        first = trades.iloc[0]
        assert first["n_symbols_traded"] == 2
        assert first["target_alloc"] == pytest.approx(0.30, rel=1e-6)      # 15 % each, not 80 % / 2

    def test_first_come_fills_the_cap_in_symbol_order(self):
        cfg = _cfg(sizing="per_symbol", max_single_position=0.50, max_portfolio_risk=0.0,
                   max_exposure=0.80)
        bt, _, trades = _simulate(cfg, _bars(), stop_gap=2.0, syms=("AAA", "BBB", "CCC"))
        # each sized at the 33 % gap-risk cap: AAA and BBB fit under 80 %, CCC is refused
        assert trades.iloc[0]["n_symbols_traded"] == 2
        assert trades.iloc[0]["target_alloc"] == pytest.approx(2 / 3, rel=1e-2)

    def test_equal_share_splits_the_cap(self):
        cfg = _cfg(sizing="per_symbol", max_single_position=0.50, max_portfolio_risk=0.0,
                   max_exposure=0.90, exposure_split="equal_share")
        bt, _, trades = _simulate(cfg, _bars(), stop_gap=2.0, syms=("AAA", "BBB", "CCC"))
        assert trades.iloc[0]["n_symbols_traded"] == 3
        assert trades.iloc[0]["target_alloc"] == pytest.approx(0.90, rel=1e-6)

    @pytest.mark.parametrize("multi, expected", [(False, "pooled"), (True, "per_symbol")])
    def test_one_series_copied_to_every_symbol_is_sized_pooled(self, monkeypatch, multi, expected):
        bt, seen = Backtester(_cfg(sizing="per_symbol"), ["AAA", "BBB"]), {}

        def fold(*_a, **_k):
            seen["sizing"] = bt._sizing
            raise StopIteration
        monkeypatch.setattr(bt, "run_single_fold", fold)
        bars = _bars(400)
        if multi:
            bars = pd.concat({"AAA": bars, "BBB": _bars(400, seed=2)}, names=["symbol", "timestamp"])
        with pytest.raises(StopIteration):
            bt.run(bars, verbose=False)
        assert seen["sizing"] == expected

    def test_a_buy_the_open_has_gapped_below_its_stop_is_skipped(self):
        bt = Backtester(_cfg(sizing="per_symbol"), ["SPY"])
        from backtest.backtester import SimulationState
        st = SimulationState(equity=1e5, cash=1e5, positions={"SPY": 0.0}, current_allocation=0.0,
                             pending_rebalance=False, pending_allocation=0.0,
                             peak_equity=1e5, daily_open_equity=1e5)
        st.pending_orders["SPY"] = (0.15, 97.0)
        assert bt._execute_orders(st, {"SPY": 96.5}, pd.Timestamp("2024-01-02")) is None
        assert st.positions["SPY"] == 0.0
        st.pending_orders["SPY"] = (0.15, 97.0)
        assert bt._execute_orders(st, {"SPY": 99.0}, pd.Timestamp("2024-01-03")) is not None
        assert st.positions["SPY"] > 0


# ── risk manager: exposure share, trend filter, session plan ────────────────

def _port(equity=100_000.0, positions=None, planned=None):
    return PortfolioState(
        equity=equity, cash=equity, buying_power=2 * equity, positions=positions or {},
        daily_pnl=0.0, weekly_pnl=0.0, peak_equity=equity, daily_open_equity=equity,
        weekly_open_equity=equity, drawdown_from_peak=0.0,
        circuit_breaker_status=CircuitBreakerLevel.NONE, flicker_rate=0.0,
        daily_trades_count=0, timestamp=pd.Timestamp("2024-01-02"), planned_slots=planned,
    )


def _rm(**kw):
    strat = kw.pop("strategy", {})
    cfg = _cfg(max_single_position=0.15, max_portfolio_risk=0.0, **kw)
    cfg["strategy"].update(strat)
    rm = RiskManager(cfg)
    rm._circuit_breaker.update = lambda *_: None
    return rm


class TestExposureShare:
    def test_first_come_is_the_default(self):
        d = _rm().validate_signal(_sig(), _port(planned=10))
        assert d.approved and d.modified_signal.position_size_pct == pytest.approx(0.15)

    def test_equal_share_caps_at_cap_over_slots(self):
        d = _rm(exposure_split="equal_share").validate_signal(_sig(), _port(planned=10))
        assert d.modified_signal.position_size_pct == pytest.approx(0.08)

    def test_equal_share_without_a_plan_does_nothing(self):
        d = _rm(exposure_split="equal_share").validate_signal(_sig(), _port(planned=None))
        assert d.modified_signal.position_size_pct == pytest.approx(0.15)

    def test_bad_value_is_refused(self):
        with pytest.raises(ValueError):
            _rm(exposure_split="whoever_asks_first")


class TestTrendFilter:
    def test_off_by_default(self):
        d = _rm().validate_signal(_sig(below_sma200=True), _port())
        assert d.approved and d.modified_signal.position_size_pct == pytest.approx(0.15)

    def test_scale_shrinks_the_size(self):
        rm = _rm(strategy={"trend_filter": {"below_sma200": "scale", "below_sma200_mult": 0.5}})
        assert rm.validate_signal(_sig(below_sma200=True), _port()).modified_signal \
            .position_size_pct == pytest.approx(0.075)
        assert rm.validate_signal(_sig("QQQ", below_sma200=False), _port()).modified_signal \
            .position_size_pct == pytest.approx(0.15)

    def test_hold_refuses_entries_and_adds_but_not_trims(self):
        rm = _rm(strategy={"trend_filter": {"below_sma200": "hold"}})
        d = rm.validate_signal(_sig(below_sma200=True), _port())
        assert not d.approved and d.rejection_code == RejectionReason.TREND_FILTER
        held = Position("SPY", shares=300, entry_price=100, stop_loss=99, current_price=100,
                        entry_time=pd.Timestamp("2024-01-01"))
        d = rm.validate_signal(_sig(below_sma200=True), _port(positions={"SPY": held}))
        assert d.approved and d.modified_signal.position_size_pct == pytest.approx(0.15)

    def test_strategies_publish_the_sma200(self):
        idx = pd.bdate_range("2022-01-03", periods=230)
        close = pd.Series(np.r_[np.full(200, 120.0), np.linspace(120, 100, 30)], index=idx)
        bars = pd.DataFrame({"open": close, "high": close + 1, "low": close - 1,
                             "close": close, "volume": 1e6})
        rs = SimpleNamespace(label="BULL", probability=0.9, state_id=0, timestamp=idx[-1],
                             consecutive_bars=5, in_transition=False)
        sig = MidVolCautiousStrategy({}).generate_signal("SPY", bars, rs)
        assert sig.metadata["below_sma200"] is True
        assert sig.metadata["sma200"] == pytest.approx(close.iloc[-200:].mean())
        short = MidVolCautiousStrategy({}).generate_signal("SPY", bars.iloc[-100:], rs)
        assert short.metadata["below_sma200"] is False                # no SMA, no filter


class TestPlanSlots:
    def test_refuses_the_correlated_newcomer(self):
        idx = pd.bdate_range("2024-01-01", periods=80)
        a = pd.Series(np.cumprod(1 + np.random.default_rng(0).normal(0, 0.01, 80)), index=idx)
        b = pd.Series(np.cumprod(1 + np.random.default_rng(1).normal(0, 0.01, 80)), index=idx)
        planned, refused = plan_slots(["QQQ", "SPY", "XLE"], ["QQQ"], {"QQQ": a, "SPY": a * 2, "XLE": b})
        assert planned == ["QQQ", "XLE"] and refused[0][0] == "SPY"


# ── live loop: the same stop and the same re-entry rules ────────────────────

class TestLiveTrailingStop:
    def _bot(self, n_states_map, holding_bars=0, grace=0, ratchet_on="intraday"):
        bot = object.__new__(main.LiveTrader)
        cfg = {"strategy": {"trailing_stop": {"enabled": False},
                            "stops": {"entry_grace_bars": grace, "ratchet_on": ratchet_on}}}
        bot._trailing_cfg = {"enabled": False}
        bot._stop_policy  = StopPolicy.from_config(cfg)
        bot._broker_cfg   = {"timeframe": "1Day"}
        bot.dry_run = False
        orch = MagicMock()
        strategies = {"low": LowVolBullStrategy(cfg), "mid": MidVolCautiousStrategy(cfg),
                      "high": HighVolDefensiveStrategy(cfg)}
        orch.strategy_for.side_effect = lambda rid: strategies[n_states_map[rid]]
        bot.orchestrator = orch
        idx = pd.bdate_range("2024-01-01", periods=80)
        close = pd.Series(np.linspace(100, 120, 80), index=idx)
        df = pd.DataFrame({"open": close, "high": close + 1, "low": close - 1,
                           "close": close, "volume": 1e6})
        bot._buffer_to_df = lambda sym: df
        pos = SimpleNamespace(qty=10, avg_entry_price=100.0, stop_price=50.0,
                              holding_bars=holding_bars)
        bot.position_tracker = MagicMock(positions={"SPY": pos})
        bot.order_executor = MagicMock()
        bot.order_executor.modify_stop.return_value = True
        return bot, df

    def test_uses_the_strategy_the_orchestrator_trades_the_regime_with(self):
        # regime 1 of a 5-state model: the HMM calls it MID, the strategy map LOW
        bot, df = self._bot({1: "low"})
        rs = SimpleNamespace(state_id=1, vol_regime=VolRegime.MID)
        bot._update_trailing_stops("SPY", 120.0, rs)
        new_stop = bot.order_executor.modify_stop.call_args.args[1]
        atr   = LowVolBullStrategy._compute_atr(df["high"], df["low"], df["close"])
        ema50 = LowVolBullStrategy._compute_ema(df["close"], 50)
        assert new_stop == pytest.approx(round(LowVolBullStrategy({}).stop_from(120.0, ema50, atr), 2))

    def test_ratchet_on_close_ignores_the_unfinished_bar(self, monkeypatch):
        rs = SimpleNamespace(state_id=0, vol_regime=VolRegime.MID)
        stops = {}
        for mode in ("intraday", "close"):
            bot, df = self._bot({0: "mid"}, ratchet_on=mode)
            monkeypatch.setattr(main, "_ny_today", lambda: df.index[-1])   # last bar = today, unfinished
            bot._update_trailing_stops("SPY", 135.0, rs)                  # an intraday spike
            stops[mode] = bot.order_executor.modify_stop.call_args.args[1]
        done  = df.iloc[:-1]
        atr   = MidVolCautiousStrategy._compute_atr(done["high"], done["low"], done["close"])
        ema50 = MidVolCautiousStrategy._compute_ema(done["close"], 50)
        assert stops["close"] == pytest.approx(round(
            MidVolCautiousStrategy({}).stop_from(float(done["close"].iloc[-1]), ema50, atr), 2))
        assert stops["intraday"] > stops["close"]

    def test_grace_bars_hold_the_entry_stop(self):
        bot, _ = self._bot({0: "mid"}, holding_bars=2, grace=5)
        bot._update_trailing_stops("SPY", 120.0, SimpleNamespace(state_id=0, vol_regime=VolRegime.MID))
        bot.order_executor.modify_stop.assert_not_called()


class TestLiveReentry:
    DAYS = pd.bdate_range("2026-08-03", periods=60)

    def _bot(self, stops):
        bot = object.__new__(main.LiveTrader)
        bot._stop_policy = StopPolicy.from_config({"strategy": {"stops": stops}})
        bot._stop_outs = {}
        bot.symbols = ["SPY"]
        bot._bar_buffers = {"SPY": collections.deque(
            {"timestamp": d, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
             "volume": 1e6} for d in self.DAYS)}
        bot.position_tracker = MagicMock(positions={})
        return bot

    def test_a_close_at_the_stop_is_recorded_and_an_open_clears_it(self):
        bot = self._bot({"reentry_cooldown_bars": 2})
        bot._charged_orders, bot._daily_trades = set(), 0
        bot._record_event = bot._append_trade_log = MagicMock()
        bot.telegram = MagicMock()
        ts = pd.Timestamp("2026-10-01 18:00", tz="UTC")
        bot._on_trade_event(SimpleNamespace(kind="CLOSE", symbol="SPY", qty=10, price=94.9,
                                            stop_price=95.0, timestamp=ts, order_id=None,
                                            realised_pl=-50, realised_pl_pct=-0.05))
        assert bot._stop_outs["SPY"] == (pd.Timestamp("2026-10-01"), 94.9)
        bot._on_trade_event(SimpleNamespace(kind="CLOSE", symbol="QQQ", qty=10, price=110.0,
                                            stop_price=95.0, timestamp=ts, order_id="x",
                                            realised_pl=50, realised_pl_pct=0.05))
        assert "QQQ" not in bot._stop_outs                           # a sale above the stop
        bot._on_trade_event(SimpleNamespace(kind="OPEN", symbol="SPY", qty=10, price=99.0,
                                            stop_price=95.0, timestamp=ts, order_id="y"))
        assert "SPY" not in bot._stop_outs

    def test_cooldown_counts_completed_sessions(self):
        bot = self._bot({"reentry_cooldown_bars": 2})
        stop_day = self.DAYS[50]
        bot._stop_outs["SPY"] = (stop_day, 99.0)
        assert bot._reentry_blocked("SPY", stop_day)                  # same session
        assert bot._reentry_blocked("SPY", self.DAYS[51])             # decision on the stop bar
        assert bot._reentry_blocked("SPY", self.DAYS[52])             # 1 bar after
        assert not bot._reentry_blocked("SPY", self.DAYS[53])         # 2 bars after

    def test_default_policy_never_blocks(self):
        bot = self._bot({})
        bot._stop_outs["SPY"] = (self.DAYS[50], 99.0)
        assert not bot._reentry_blocked("SPY", self.DAYS[50])


# ── regime source: volatility rank ───────────────────────────────────────────

class TestVolRankEngine:
    def _feats(self, n=300, seed=0):
        idx = pd.bdate_range("2022-01-03", periods=n)
        rng = np.random.default_rng(seed)
        return pd.DataFrame({"log_ret_1": rng.normal(0, 1, n),
                             "realized_vol_20": rng.normal(0, 1, n)}, index=idx)

    def test_factory(self):
        assert isinstance(build_regime_engine({}), HMMEngine)
        assert isinstance(build_regime_engine({"regime_source": "vol_rank"}), VolRankEngine)
        with pytest.raises(ValueError):
            build_regime_engine({"regime_source": "tea_leaves"})

    def test_three_states_ranked_by_volatility(self):
        eng = VolRankEngine({})
        fit = eng.fit(self._feats())
        assert fit.n_states == 3
        vols = [ri.expected_volatility for ri in fit.regime_infos]
        assert vols == sorted(vols)
        assert [ri.vol_regime for ri in fit.regime_infos] == [VolRegime.LOW, VolRegime.MID, VolRegime.HIGH]

    def test_online_state_follows_the_cut_points_after_confirmation(self):
        eng = VolRankEngine({"stability_bars": 2})
        eng.fit(self._feats())
        lo, hi = eng._cuts
        assert eng.update_regime_online(np.array([0.0, lo - 1])).state_id == 0
        s = eng.update_regime_online(np.array([0.0, hi + 1]))
        assert s.state_id == 0 and s.in_transition                    # not confirmed yet
        s = eng.update_regime_online(np.array([0.0, hi + 1]))
        assert s.state_id == 2 and s.is_confirmed and s.vol_regime == VolRegime.HIGH

    def test_filtered_and_online_agree(self):
        feats = self._feats()
        a = VolRankEngine({}); a.fit(feats.iloc[:200])
        b = VolRankEngine({}); b.fit(feats.iloc[:200])
        batch  = [s.state_id for s in a.predict_regime_filtered(feats.iloc[200:], reset_filter=True)]
        online = [b.update_regime_online(row.values).state_id for _, row in feats.iloc[200:].iterrows()]
        assert batch == online
