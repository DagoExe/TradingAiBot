"""Config 'extends', configurable order/position floors and the small-account profile."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import main as main_mod
from unittest.mock import MagicMock

from broker.order_executor import OrderExecutor
from core.regime_strategies import Direction, Signal
from core.risk_manager import RiskManager

ROOT = Path(__file__).resolve().parent.parent


# ── config 'extends' ─────────────────────────────────────────────────────────

def _write(p: Path, text: str) -> Path:
    p.write_text(text, encoding="utf-8")
    return p


def test_extends_merges_nested_keys_and_replaces_lists(tmp_path):
    _write(tmp_path / "base.yaml", """
broker: {symbols: [A, B, C], fractional_shares: false, paper_trading: true}
hmm: {n_init: 10}
strategy: {x: 1}
risk: {max_exposure: 0.8, max_leverage: 1.25}
backtest: {initial_capital: 100000}
""")
    child = _write(tmp_path / "child.yaml", """
extends: base.yaml
broker: {symbols: [Z], fractional_shares: true}
risk: {max_leverage: 1.0}
""")
    cfg = main_mod.load_config(str(child))
    assert cfg["broker"]["symbols"] == ["Z"]                 # list replaced
    assert cfg["broker"]["fractional_shares"] is True        # overridden
    assert cfg["broker"]["paper_trading"] is True            # inherited
    assert cfg["risk"] == {"max_exposure": 0.8, "max_leverage": 1.0}
    assert cfg["backtest"]["initial_capital"] == 100000
    assert "extends" not in cfg


def test_circular_extends_is_rejected(tmp_path):
    _write(tmp_path / "a.yaml", "extends: b.yaml\n")
    _write(tmp_path / "b.yaml", "extends: a.yaml\n")
    with pytest.raises(ValueError, match="Circular"):
        main_mod.load_config(str(tmp_path / "a.yaml"))


def test_missing_base_is_reported(tmp_path):
    child = _write(tmp_path / "child.yaml", "extends: nope.yaml\n")
    with pytest.raises(FileNotFoundError):
        main_mod.load_config(str(child))


# ── the shipped small-account profile ────────────────────────────────────────

@pytest.fixture(scope="module")
def small():
    return main_mod.load_config(str(ROOT / "config" / "settings_small.yaml"))


@pytest.fixture(scope="module")
def standard():
    return main_mod.load_config(str(ROOT / "config" / "settings.yaml"))


def test_small_profile_overrides(small):
    assert small["broker"]["symbols"][0] == "SPY"            # HMM is fitted on the first symbol
    assert len(small["broker"]["symbols"]) == 3
    assert small["broker"]["fractional_shares"] is True
    assert small["risk"]["max_leverage"] == 1.0
    assert small["strategy"]["low_vol_leverage"] == 1.0
    assert small["risk"]["max_concurrent"] == 3
    assert small["backtest"]["initial_capital"] == 230


def test_small_profile_keeps_everything_else_from_the_standard_one(small, standard):
    assert small["broker"]["paper_trading"] is True
    assert small["risk"]["regime_exposure_mult"] == standard["risk"]["regime_exposure_mult"]
    assert small["risk"]["max_single_position"] == standard["risk"]["max_single_position"]
    assert small["hmm"] == standard["hmm"]


def test_standard_profile_is_untouched(standard):
    assert "min_order_usd" not in standard["broker"]
    assert "min_position_usd" not in standard["risk"]
    assert standard["broker"].get("fractional_shares", False) is False


# ── configurable floors ──────────────────────────────────────────────────────

def test_risk_manager_floor_defaults_to_100_and_can_be_lowered(standard, small):
    assert RiskManager(standard).MIN_POSITION_DOLLARS == 100.0
    assert RiskManager(small).MIN_POSITION_DOLLARS == 5.0


def test_executor_floor_defaults_to_the_module_constant_and_can_be_lowered(standard, small):
    assert OrderExecutor(MagicMock(), None, standard, dry_run=True)._min_order_usd() == 100.0
    assert OrderExecutor(MagicMock(), None, small, dry_run=True)._min_order_usd() == 5.0


def test_small_executor_orders_a_slice_the_default_would_skip(small, standard):
    """$12 of SPY is a real order on the small profile and a skipped one on the default."""
    sig = Signal(symbol="SPY", direction=Direction.LONG, confidence=0.9, entry_price=760.0,
                 stop_loss=720.0, take_profit=None, position_size_pct=0.05, leverage=1.0,
                 regime_id=0, regime_name="BULL", regime_probability=0.9,
                 timestamp=pd.Timestamp("2026-10-01"), reasoning="t", strategy_name="MidVolCautious")
    nav = 240.0                                              # 5% = $12

    for cfg, expect_orders in ((small, True), (standard, False)):
        cfg = {**cfg, "broker": {**cfg["broker"], "use_bracket_orders": False}}
        ex = OrderExecutor(MagicMock(), None, cfg, dry_run=True)
        got = ex.execute_signal(sig, {"SPY": 760.0}, {}, nav)
        assert bool(got) is expect_orders


# ── backtester honours the leverage ceiling ──────────────────────────────────

def test_backtester_clamps_signal_leverage_to_the_configured_ceiling(small, standard):
    from backtest.backtester import Backtester

    def alloc(cfg):
        bt = Backtester(cfg, ["SPY"])
        sig = Signal(symbol="SPY", direction=Direction.LONG, confidence=0.9, entry_price=400.0,
                     stop_loss=390.0, take_profit=None, position_size_pct=0.95, leverage=1.25,
                     regime_id=0, regime_name="BULL", regime_probability=0.9,
                     timestamp=pd.Timestamp("2026-10-01"), reasoning="t",
                     strategy_name="LowVolBull", metadata={"vol_tier": "LOW"})
        return bt._risk_capped_allocation([sig])

    assert alloc(standard) == pytest.approx(alloc(small) * 1.25)


# ── backtester shares: whole vs fractional ───────────────────────────────────

def _rebalance(cfg, nav=230.0, alloc=0.30):
    from backtest.backtester import Backtester, SimulationState
    bt = Backtester(cfg, ["SPY", "QQQ", "IWM"])
    st = SimulationState(equity=nav, cash=nav, positions={s: 0.0 for s in bt.symbols},
                         current_allocation=0.0, pending_rebalance=False,
                         pending_allocation=0.0, peak_equity=nav, daily_open_equity=nav)
    prices = {"SPY": 760.0, "QQQ": 700.0, "IWM": 260.0}
    rec = bt._execute_rebalance(st, prices, alloc, pd.Timestamp("2026-10-01"))
    return rec, st


def test_whole_share_backtest_buys_nothing_with_230_dollars(standard):
    rec, st = _rebalance(standard)
    assert rec is None and all(v == 0 for v in st.positions.values())


def test_fractional_backtest_invests_the_target_with_230_dollars(small):
    rec, st = _rebalance(small)
    assert rec is not None and rec["n_symbols_traded"] == 3
    invested = sum(st.positions[s] * p for s, p in
                   {"SPY": 760.0, "QQQ": 700.0, "IWM": 260.0}.items())
    assert invested == pytest.approx(230.0 * 0.30, rel=0.02)     # slippage aside
    assert st.positions["SPY"] == pytest.approx(round(st.positions["SPY"], 3))   # 3 dp
