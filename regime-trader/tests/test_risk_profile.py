"""
tests/test_risk_profile.py
==========================
The levers of the risk-profile study (docs/reports/risk_and_news.md): the
correlation and sector gates as settings, the buying-power check on what an
order buys, the fills log and the sell fee in the back-test, a leveraged
fund under a stress scenario, and the evaluator's budget rule.

Every lever defaults to the behaviour from before it existed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import main as main_mod
from backtest.backtester import Backtester, SimulationState
from backtest.stress_test import StressTester
from core.regime_strategies import Direction, Signal
from core.risk_manager import (
    CircuitBreakerLevel,
    PortfolioState,
    Position,
    RejectionReason,
    RiskManager,
    plan_slots,
)
from tools import evaluate as ev


# ── helpers ──────────────────────────────────────────────────────────────────

def _config(**risk) -> dict:
    return {
        "risk": {"max_risk_per_trade": 0.01, "max_exposure": 0.98, "max_leverage": 1.0,
                 "max_single_position": 0.33, "max_concurrent": 3, "max_daily_trades": 20,
                 "max_portfolio_risk": 0.025, "min_position_usd": 5, **risk},
        "hmm": {"min_confidence": 0.55, "flicker_threshold": 4},
        "strategy": {"low_vol_leverage": 1.0},
        "backtest": {},
    }


def _signal(symbol="QQQ", price=100.0, stop=96.0, sector=None) -> Signal:
    return Signal(symbol=symbol, direction=Direction.LONG, confidence=0.8, entry_price=price,
                  stop_loss=stop, take_profit=None, position_size_pct=0.95, leverage=1.0,
                  regime_id=0, regime_name="BULL", regime_probability=0.8,
                  timestamp=pd.Timestamp("2024-06-03"), reasoning="", strategy_name="LowVolBull",
                  metadata={"vol_tier": "LOW", "sector": sector})


def _position(symbol, value, price=100.0, sector=None) -> Position:
    return Position(symbol=symbol, shares=value / price, entry_price=price, stop_loss=price * 0.96,
                    current_price=price, entry_time=pd.Timestamp("2024-05-01"), sector=sector)


def _state(positions=None, equity=1_000.0, buying_power=None, history=None) -> PortfolioState:
    positions = positions or {}
    held      = sum(p.current_value for p in positions.values())
    return PortfolioState(
        equity=equity, cash=equity - held,
        buying_power=equity - held if buying_power is None else buying_power,
        positions=positions, daily_pnl=0.0, weekly_pnl=0.0, peak_equity=equity,
        daily_open_equity=equity, weekly_open_equity=equity, drawdown_from_peak=0.0,
        circuit_breaker_status=CircuitBreakerLevel.NONE, flicker_rate=0.0,
        daily_trades_count=0, timestamp=pd.Timestamp("2024-06-03 14:30"), price_history=history,
    )


def _twin_history(n=90) -> dict:
    """SPY and QQQ moving as one (correlation 1.0), XLE on its own."""
    rng  = np.random.default_rng(7)
    idx  = pd.bdate_range("2024-01-02", periods=n)
    base = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, n))), index=idx)
    other = pd.Series(50.0 * np.exp(np.cumsum(rng.normal(0, 0.01, n))), index=idx)
    return {"SPY": base, "QQQ": base * 3.0, "XLE": other}


@pytest.fixture(autouse=True)
def _no_lock_file(tmp_path, monkeypatch):
    import core.risk_manager as rm_mod
    monkeypatch.setattr(rm_mod, "_HALT_LOCK_FILE", tmp_path / "trading_halted.lock")


# ── correlation and sector gates ─────────────────────────────────────────────

class TestGates:
    def test_default_thresholds_are_the_old_constants(self):
        rm = RiskManager(_config())
        assert rm.correlation_reject == 0.85
        assert rm._correlation_reduce == 0.70
        assert rm._max_sector_exposure == 0.30

    def test_a_twin_of_a_held_name_is_refused_by_default(self):
        rm    = RiskManager(_config())
        state = _state({"SPY": _position("SPY", 200.0)}, history=_twin_history())
        d     = rm.validate_signal(_signal("QQQ"), state)
        assert not d.approved and d.rejection_code is RejectionReason.CORRELATION_TOO_HIGH

    def test_lifting_the_thresholds_lets_the_twin_in_at_full_size(self):
        rm    = RiskManager(_config(correlation_reject=1.01, correlation_reduce=1.01))
        state = _state({"SPY": _position("SPY", 200.0)}, history=_twin_history())
        d     = rm.validate_signal(_signal("QQQ"), state)
        assert d.approved
        assert not any("halved" in m for m in d.modifications)

    def test_reduce_threshold_alone_still_halves(self):
        rm    = RiskManager(_config(correlation_reject=1.01, correlation_reduce=0.70))
        state = _state({"SPY": _position("SPY", 200.0)}, history=_twin_history())
        d     = rm.validate_signal(_signal("QQQ"), state)
        assert d.approved and any("halved" in m for m in d.modifications)

    def test_plan_slots_uses_the_threshold_it_is_given(self):
        hist = _twin_history()
        planned, refused = plan_slots(["SPY", "QQQ", "XLE"], [], hist)
        assert planned == ["SPY", "XLE"] and refused[0][0] == "QQQ"
        planned, refused = plan_slots(["SPY", "QQQ", "XLE"], [], hist, 1.01)
        assert planned == ["SPY", "QQQ", "XLE"] and refused == []

    def test_sector_cap_is_a_setting(self):
        held  = {"SPY": _position("SPY", 250.0, sector="Broad Index")}
        sig   = _signal("QQQ", sector="Broad Index")
        d     = RiskManager(_config()).validate_signal(sig, _state(held))
        assert not d.approved and d.rejection_code is RejectionReason.MAX_SECTOR_EXPOSURE
        d     = RiskManager(_config(max_sector_exposure=1.0)).validate_signal(
            _signal("QQQ", sector="Broad Index"), _state(held))
        assert d.approved


# ── buying power ─────────────────────────────────────────────────────────────

class TestBuyingPower:
    def test_an_add_needs_only_the_increment(self):
        """Held 250 of a 1000 book with 60 of cash: topping it up to ~260 buys 10, not 260."""
        rm    = RiskManager(_config())
        held  = {"SPY": _position("SPY", 250.0), "QQQ": _position("QQQ", 690.0)}
        state = _state(held, buying_power=60.0)
        sig   = _signal("SPY", stop=97.5)            # gap cap: 0.02 / (3 * 2.5%) = 26.7% of NAV
        d     = rm.validate_signal(sig, state)
        assert d.approved, d.rejection_reason
        assert d.risk_metrics["position_value"] == pytest.approx(266.67, abs=0.5)

    def test_an_entry_from_flat_still_needs_the_whole_target(self):
        rm    = RiskManager(_config())
        # Room under the exposure cap, but only 60 the broker will let it spend.
        state = _state({"QQQ": _position("QQQ", 300.0)}, buying_power=60.0)
        d     = rm.validate_signal(_signal("SPY", stop=97.5), state)
        assert not d.approved and d.rejection_code is RejectionReason.INSUFFICIENT_BUYING_POWER

    def test_backtest_gives_a_no_margin_profile_its_cash_only(self):
        cfg = {"backtest": {"sizing": "per_symbol"}, "hmm": {}, "broker": {}, "strategy": {},
               "risk": {"max_leverage": 1.0}}
        assert Backtester(cfg, ["SPY"])._bp_mult == 1.0
        cfg["risk"]["max_leverage"] = 1.25
        assert Backtester(cfg, ["SPY"])._bp_mult == 2.0


# ── fills log and sell fee ───────────────────────────────────────────────────

def _bt(fee=0.0, symbols=("SPY", "QQQ")) -> Backtester:
    cfg = {"backtest": {"slippage_pct": 0.0005, "initial_capital": 230, "simulate_stops": True,
                        "sell_fee_usd": fee},
           "hmm": {}, "broker": {"fractional_shares": True}, "strategy": {},
           "risk": {"max_leverage": 1.0}}
    return Backtester(cfg, list(symbols))


def _sim(cash=230.0, symbols=("SPY", "QQQ")) -> SimulationState:
    return SimulationState(equity=cash, cash=cash, positions={s: 0.0 for s in symbols},
                           current_allocation=0.0, pending_rebalance=False,
                           pending_allocation=0.0, peak_equity=cash, daily_open_equity=cash)


class TestFillsAndFees:
    TS = pd.Timestamp("2024-03-01")

    def test_orders_are_logged_with_their_slippage(self):
        bt, st = _bt(), _sim()
        st.pending_orders = {"SPY": (0.30, 95.0)}
        bt._execute_orders(st, {"SPY": 100.0, "QQQ": 50.0}, self.TS)
        (f,) = bt._fills
        assert f["side"] == "buy" and f["kind"] == "order" and f["opens"] is True
        assert f["qty"] == pytest.approx(0.69) and f["fee"] == 0.0
        assert f["slippage"] == pytest.approx(0.69 * 100.0 * 0.0005)
        assert st.cash == pytest.approx(230.0 - 0.69 * 100.05)

    def test_a_stop_pays_the_sell_fee_and_a_buy_does_not(self):
        bt, st = _bt(fee=0.01), _sim(cash=0.0)
        st.positions["SPY"], st.stops["SPY"], st.entry_prices["SPY"] = 1.0, 95.0, 100.0
        bt._check_stops(st, self.TS, {"SPY": 100.0, "QQQ": 50.0}, {"SPY": 94.0, "QQQ": 50.0}, 0)
        assert st.cash == pytest.approx(95.0 * (1 - 0.0005) - 0.01)
        assert bt._fills[-1]["kind"] == "stop" and bt._fills[-1]["fee"] == 0.01
        st.pending_orders = {"QQQ": (0.30, 45.0)}
        before = st.cash
        bt._execute_orders(st, {"SPY": 100.0, "QQQ": 50.0}, self.TS)
        bought = bt._fills[-1]
        assert bought["side"] == "buy" and bought["fee"] == 0.0
        assert st.cash == pytest.approx(before - bought["qty"] * 50.0 * 1.0005)

    def test_a_breaker_liquidation_charges_one_fee_per_name_sold(self):
        bt, st = _bt(fee=0.01), _sim(cash=30.0)
        st.positions.update({"SPY": 1.0, "QQQ": 2.0})
        closes = {"SPY": 100.0, "QQQ": 50.0}
        equity = bt._liquidate(st, closes, 230.0, self.TS, "HALT_DAILY", 0)
        assert equity == pytest.approx(230.0 - 200.0 * 0.0005 - 0.02)
        assert [f["kind"] for f in bt._fills] == ["breaker", "breaker"]
        assert sum(f["notional"] for f in bt._fills) == pytest.approx(200.0 * (1 - 0.0005))

    def test_fee_off_is_the_default(self):
        assert _bt()._bt_config.sell_fee_usd == 0.0
        assert Backtester({"backtest": {}, "hmm": {}, "broker": {}, "strategy": {}, "risk": {}},
                          ["SPY"])._bt_config.sell_fee_usd == 0.0


# ── a leveraged fund under a stress scenario ─────────────────────────────────

class TestLeveragedCrash:
    @pytest.fixture(scope="class")
    def tester(self):
        cfg = {"backtest": {}, "hmm": {}, "broker": {}, "strategy": {}, "risk": {}}
        return StressTester(cfg, ["SPY"])

    @staticmethod
    def _flat(n=900) -> pd.DataFrame:
        idx = pd.bdate_range("2020-01-01", periods=n)
        return pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
                             "volume": 1e6}, index=idx)

    def test_leverage_one_is_the_scenario_as_it_was(self, tester):
        bars = self._flat()
        sc   = tester._resolve_scenario("CRASH_2008")
        pd.testing.assert_frame_equal(tester._inject_crash(bars, sc, 100),
                                      tester._inject_crash(bars, sc, 100, leverage=1.0))

    def test_a_path_that_halves_the_index_quarters_a_2x_fund(self, tester):
        bars = self._flat()
        sc   = tester._resolve_scenario("CRASH_2008")            # −50% over 252 bars
        one  = tester._inject_crash(bars, sc, 100)["close"]
        two  = tester._inject_crash(bars, sc, 100, leverage=2.0)["close"]
        assert one.min() == pytest.approx(50.0)
        assert 23.0 < two.min() < 25.0                           # (1 − x)² less the path's own decay
        assert two.iloc[99] == 100.0                             # untouched before the crash

    def test_a_gap_given_back_the_next_day_still_costs_a_2x_fund(self, tester):
        bars = self._flat()
        sc   = tester._resolve_scenario("OVERNIGHT_GAP")         # one bar at −10%
        one  = tester._inject_crash(bars, sc, 100)["close"]
        two  = tester._inject_crash(bars, sc, 100, leverage=2.0)["close"]
        assert one.iloc[100] == pytest.approx(90.0) and one.iloc[101] == pytest.approx(100.0)
        assert two.iloc[100] == pytest.approx(80.0)
        assert two.iloc[101] == pytest.approx(80.0 * (1 + 2 * (1 / 0.9 - 1)))    # 97.8, not 100
        assert two.iloc[-1] == pytest.approx(two.iloc[101])

    def test_ohlc_of_a_bar_move_together(self, tester):
        out = tester._inject_crash(self._flat(), tester._resolve_scenario("CRASH_2020_COVID"),
                                   100, leverage=2.0)
        assert ((out["high"] >= out["close"]) & (out["low"] <= out["close"])).all()


# ── the evaluator ────────────────────────────────────────────────────────────

class TestEvaluatorMetrics:
    def test_drawdown_clock(self):
        nav = pd.Series([100, 110, 105, 99, 104, 110, 120.0])
        t   = ev.drawdown_times(nav)
        assert t["dd_bars"] == 2 and t["rec_bars"] == 2

    def test_drawdown_still_open_at_the_end(self):
        t = ev.drawdown_times(pd.Series([100, 110, 90, 95, 100.0]))
        assert t["dd_bars"] == 1 and np.isnan(t["rec_bars"]) and t["open_bars"] == 2

    def test_costs_as_a_share_of_the_capital(self):
        idx   = pd.bdate_range("2024-01-01", periods=253)
        nav   = pd.Series(200.0, index=idx)
        fills = pd.DataFrame([
            {"timestamp": idx[1], "symbol": "SPY", "side": "buy",  "notional": 60.0, "slippage": 0.03, "fee": 0.0},
            {"timestamp": idx[1], "symbol": "SPY", "side": "sell", "notional": 59.0, "slippage": 0.03, "fee": 0.01},
            {"timestamp": idx[3], "symbol": "QQQ", "side": "buy",  "notional": 40.0, "slippage": 0.02, "fee": 0.0},
            {"timestamp": idx[4], "symbol": "QQQ", "side": "sell", "notional": 41.0, "slippage": 0.02, "fee": 0.01},
        ])
        c = ev.cost_metrics(fills, nav)
        assert c["slip_yr"] == pytest.approx(0.10 / 200.0)
        assert c["fee_yr"] == pytest.approx(0.02 / 200.0)
        assert c["turnover_yr"] == pytest.approx(1.0)
        assert c["sells_yr"] == pytest.approx(2.0)
        assert c["day_trades"] == 1 and c["day_trades_5d"] == 1     # SPY bought and sold on one bar

    def test_no_fills_no_costs(self):
        c = ev.cost_metrics(pd.DataFrame(), pd.Series([1.0, 1.0]))
        assert c["slip_yr"] == 0.0 and c["day_trades"] == 0

    def test_own_universe_must_start_with_spy(self):
        assert ev._symbols_for({"broker": {"symbols": ["SPY", "SSO"]}}, "stocks", True) == ["SPY", "SSO"]
        assert ev._symbols_for({"broker": {"symbols": ["QQQ"]}}, "etf", False) == ev.UNIVERSES["etf"]
        with pytest.raises(ValueError):
            ev._symbols_for({"broker": {"symbols": ["QQQ", "SPY"]}}, "stocks", True)


class TestBudgetRule:
    @staticmethod
    def _windows(rows) -> pd.DataFrame:
        return pd.DataFrame([{"variant": v, "window": w, "role": "select", "mode": "full",
                              "max_dd": dd, "beta_spy": b, "cagr": 0.05}
                             for v, w, dd, b in rows])

    @staticmethod
    def _stress(rows) -> pd.DataFrame:
        return pd.DataFrame([{"variant": v, "scenario": s, "design": "universe", "max_dd": dd}
                             for v, per in rows.items() for s, dd in per.items()])

    def _case(self):
        windows = self._windows([("calm", "S18", -0.08, 0.30), ("calm", "S19", -0.12, 0.34),
                                 ("bold", "S18", -0.15, 0.60), ("bold", "S19", -0.28, 0.70),
                                 ("wild", "S18", -0.20, 1.10), ("wild", "S19", -0.26, 1.20)])
        ok = {s: -0.10 for s in ev.STRESS_FOR_BUDGET}
        stress = self._stress({"calm": ok, "bold": {**ok, "DOTCOM_BUBBLE": -0.29},
                               "wild": {**ok, "CRASH_2008": -0.31}})
        return windows, stress

    def test_highest_beta_among_those_inside_the_budget(self):
        windows, stress = self._case()
        table = ev.budget_table(windows, stress, 0.30)
        admitted = dict(zip(table["variant"], table["admitted"]))
        assert admitted == {"calm": True, "bold": True, "wild": False}
        assert ev.choose_within_budget(table) == "bold"            # not the best return: the most beta

    def test_one_scenario_over_the_budget_is_enough_to_refuse(self):
        windows, stress = self._case()
        table = ev.budget_table(windows, stress, 0.25)
        assert ev.choose_within_budget(table) == "calm"
        assert ev.choose_within_budget(ev.budget_table(windows, stress, 0.05)) is None

    def test_a_missing_scenario_is_not_a_pass(self):
        windows, stress = self._case()
        stress = stress[~((stress["variant"] == "bold") & (stress["scenario"] == "OVERNIGHT_GAP"))]
        table  = ev.budget_table(windows, stress, 0.30)
        assert not table.set_index("variant").loc["bold", "admitted"]
        assert not ev.budget_table(windows, None, 0.30)["admitted"].any()

    def test_base_run_is_not_part_of_the_rule(self):
        windows, stress = self._case()
        extra  = pd.DataFrame([{"variant": "calm", "scenario": "BASE", "design": "universe", "max_dd": -0.9}])
        table  = ev.budget_table(windows, pd.concat([stress, extra]), 0.30)
        assert table.set_index("variant").loc["calm", "admitted"]


# ── the variant files of the study ───────────────────────────────────────────

VARIANTS = ROOT / "config" / "variants"
RUNGS    = ["ra1_gates", "ra2_caps_mid", "ra3_caps_high", "ra4_caps_high_cb", "ra5_lev1", "ra6_lev2"]


class TestStudyVariants:
    @pytest.fixture(scope="class")
    def cfgs(self):
        return {n: main_mod.load_config(str(VARIANTS / f"{n}.yaml")) for n in ["r0_small"] + RUNGS}

    def test_reference_is_the_small_profile_as_it_trades_today(self, cfgs):
        small, ref = main_mod.load_config(str(ROOT / "config" / "settings_small.yaml")), cfgs["r0_small"]
        for key in ("max_exposure", "regime_exposure_mult", "max_single_position", "max_concurrent",
                    "max_leverage", "daily_dd_reduce", "daily_dd_halt", "max_dd_from_peak",
                    "max_risk_per_trade", "max_portfolio_risk"):
            assert ref["risk"][key] == small["risk"][key], key
        assert ref["broker"]["symbols"] == small["broker"]["symbols"]
        assert RiskManager(ref).correlation_reject == RiskManager(small).correlation_reject == 0.85

    def test_every_rung_stays_unleveraged_and_keeps_the_per_trade_risk_rules(self, cfgs):
        ref = cfgs["r0_small"]["risk"]
        for name in RUNGS:
            c = cfgs[name]
            assert c["broker"]["symbols"][0] == "SPY" and len(c["broker"]["symbols"]) == 3, name
            assert c["risk"]["max_leverage"] == 1.0 and c["strategy"]["low_vol_leverage"] == 1.0
            assert c["risk"]["max_exposure"] <= 0.98
            for key in ("max_risk_per_trade", "max_portfolio_risk", "weekly_dd_reduce", "weekly_dd_halt"):
                assert c["risk"][key] == ref[key], (name, key)
            assert c["backtest"]["sizing"] == "per_symbol" and c["backtest"]["sell_fee_usd"] == 0.01

    def test_only_the_breaker_rung_touches_the_breakers(self, cfgs):
        keys = ("daily_dd_reduce", "daily_dd_halt", "max_dd_from_peak")
        ref  = [cfgs["r0_small"]["risk"][k] for k in keys]
        for name in RUNGS:
            got = [cfgs[name]["risk"][k] for k in keys]
            assert (got != ref) == (name == "ra4_caps_high_cb"), name
        assert cfgs["ra4_caps_high_cb"]["risk"]["max_portfolio_risk"] < cfgs["ra4_caps_high_cb"]["risk"]["daily_dd_halt"]

    def test_leveraged_funds_are_declared_where_they_are_traded(self, cfgs):
        for name in RUNGS:
            c = cfgs[name]["broker"]
            assert set(c.get("leverage_factors") or {}) == set(c["symbols"]) & {"SSO", "QLD"}, name

    def test_settings_yaml_keeps_the_gates_and_the_fee_at_their_old_values(self):
        std = main_mod.load_config(str(ROOT / "config" / "settings.yaml"))
        assert std["risk"]["correlation_reject"] == 0.85 and std["risk"]["correlation_reduce"] == 0.70
        assert std["risk"]["max_sector_exposure"] == 0.30
        assert std["backtest"]["sell_fee_usd"] == 0.0
        assert std["broker"]["leverage_factors"] == {}


# ── the shipped profile ──────────────────────────────────────────────────────

class TestAggressiveProfile:
    @pytest.fixture(scope="class")
    def profile(self):
        return main_mod.load_config(str(ROOT / "config" / "settings_aggressive.yaml"))

    def test_it_is_the_variant_that_was_measured_key_for_key(self, profile):
        """The profile and config/variants/ra6_lev2.yaml must not drift: the report's numbers are the variant's."""
        assert profile == main_mod.load_config(str(VARIANTS / "ra6_lev2.yaml"))

    def test_the_account_itself_stays_unleveraged(self, profile):
        assert profile["risk"]["max_leverage"] == 1.0 and profile["strategy"]["low_vol_leverage"] == 1.0
        assert profile["risk"]["max_exposure"] < 1.0
        assert profile["broker"]["symbols"][0] == "SPY" and profile["broker"]["paper_trading"] is True
        assert profile["broker"]["fractional_shares"] is True

    def test_it_changes_neither_of_the_profiles_it_extends(self):
        std   = main_mod.load_config(str(ROOT / "config" / "settings.yaml"))
        small = main_mod.load_config(str(ROOT / "config" / "settings_small.yaml"))
        for cfg in (std, small):
            assert cfg["risk"]["max_exposure"] == 0.80 and cfg["risk"]["max_single_position"] == 0.15
            assert cfg["risk"]["regime_exposure_mult"] == {"low": 1.0, "mid": 0.6, "high": 0.3}
            assert cfg["risk"]["correlation_reject"] == 0.85 and cfg["risk"]["max_sector_exposure"] == 0.30
            assert (cfg["risk"]["daily_dd_reduce"], cfg["risk"]["daily_dd_halt"],
                    cfg["risk"]["max_dd_from_peak"]) == (0.02, 0.03, 0.10)
            assert "SSO" not in cfg["broker"]["symbols"] and cfg["broker"]["leverage_factors"] == {}

    def test_the_news_filter_is_off_in_it_too(self, profile):
        from core.news_filter import EntryFilter
        assert EntryFilter.from_config(profile) is None
