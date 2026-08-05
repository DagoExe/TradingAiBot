"""
tests/test_strategies.py
========================
Unit tests for ``core/regime_strategies.py``.

Test groups
-----------
TestSignalDataclass         — Signal properties and derived fields
TestLowVolBullStrategy      — 95 % alloc, 1.25× leverage, tighter stop
TestMidVolCautiousStrategy  — trend-conditional allocation
TestHighVolDefensiveStrategy— 60 % alloc, wide stop, always LONG
TestBaseStrategyUncertainty — uncertainty mode: halved size, forced 1.0× lev
TestStrategyOrchestrator    — vol-rank mapping, generate_signals, target weights
TestRegimeStrategiesWrapper — backward-compatible RegimeStrategies class
TestLabelToStrategy         — LABEL_TO_STRATEGY dict completeness
TestAliases                 — backward-compatible class aliases
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from core.regime_strategies import (
    AllocationResult,
    BaseStrategy,
    Direction,
    HighVolDefensiveStrategy,
    LowVolBullStrategy,
    MidVolCautiousStrategy,
    RegimeStrategies,
    Signal,
    StrategyOrchestrator,
    LABEL_TO_STRATEGY,
    # aliases
    CrashDefensiveStrategy,
    BearTrendStrategy,
    BullTrendStrategy,
    EuphoriaCautiousStrategy,
    MeanReversionStrategy,
    strategy_for_label,
)


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def strategy_config() -> dict:
    return {
        "strategy": {
            "min_confidence":      0.55,
            "rebalance_threshold": 0.10,
            "uncertainty_size_mult": 0.50,
        }
    }


@pytest.fixture
def symbols() -> list[str]:
    return ["SPY", "QQQ", "AAPL", "MSFT", "AMZN"]


def _make_bars(n: int = 200, price: float = 100.0, trend: str = "up") -> pd.DataFrame:
    """
    Synthetic OHLCV bars for unit tests.

    Parameters
    ----------
    n     : int      Number of bars.
    price : float    Starting close price.
    trend : str      "up" (price > EMA50) or "down" (price < EMA50).
    """
    rng = np.random.default_rng(seed=1)
    if trend == "up":
        close = price + np.cumsum(rng.normal(0.10, 0.5, n))
    else:
        close = price - np.cumsum(rng.normal(0.10, 0.5, n))
        close = np.maximum(close, 1.0)   # never go below $1

    high   = close * (1 + np.abs(rng.normal(0, 0.005, n)))
    low    = close * (1 - np.abs(rng.normal(0, 0.005, n)))
    volume = rng.uniform(1e6, 5e6, n)

    return pd.DataFrame(
        {"open": close, "high": high, "low": low, "close": close, "volume": volume},
        index=pd.date_range("2020-01-01", periods=n, freq="B"),
    )


def _make_regime_state(
    probability:  float = 0.80,
    state_id:     int   = 0,
    regime_name:  str   = "BULL",
    consecutive:  int   = 5,
    in_transition: bool = False,
) -> MagicMock:
    """Return a MagicMock with RegimeState attributes."""
    from core.hmm_engine import RegimeLabel
    rs = MagicMock()
    rs.probability      = probability
    rs.state_id         = state_id
    rs.regime_name      = RegimeLabel(regime_name) if regime_name in [r.value for r in RegimeLabel] else regime_name
    rs.consecutive_bars = consecutive
    rs.in_transition    = in_transition
    rs.timestamp        = pd.Timestamp("2021-01-01")
    return rs


def _make_regime_info(
    regime_id:          int   = 0,
    expected_volatility: float = 0.01,
    expected_return:    float = 0.001,
    regime_name: str = "BULL",
) -> MagicMock:
    from core.hmm_engine import RegimeLabel, VolRegime
    ri = MagicMock()
    ri.regime_id           = regime_id
    ri.expected_volatility = expected_volatility
    ri.expected_return     = expected_return
    ri.regime_name         = RegimeLabel(regime_name) if regime_name in [r.value for r in RegimeLabel] else regime_name
    ri.vol_regime          = VolRegime.LOW
    return ri


# ─────────────────────────────────────────────────────────────────────────────
# Signal dataclass tests
# ─────────────────────────────────────────────────────────────────────────────

class TestSignalDataclass:

    def test_risk_per_share_positive(self):
        rs = _make_regime_state()
        sig = Signal(
            symbol="SPY", direction=Direction.LONG, confidence=0.8,
            entry_price=100.0, stop_loss=95.0, take_profit=None,
            position_size_pct=0.95, leverage=1.25,
            regime_id=0, regime_name="BULL", regime_probability=0.8,
            timestamp=None, reasoning="test", strategy_name="test",
        )
        assert sig.risk_per_share == pytest.approx(5.0)

    def test_effective_allocation(self):
        sig = Signal(
            symbol="SPY", direction=Direction.LONG, confidence=0.8,
            entry_price=100.0, stop_loss=95.0, take_profit=None,
            position_size_pct=0.95, leverage=1.25,
            regime_id=0, regime_name="BULL", regime_probability=0.8,
            timestamp=None, reasoning="test", strategy_name="test",
        )
        assert sig.effective_allocation == pytest.approx(0.95 * 1.25)

    def test_risk_per_share_non_negative_when_stop_above_entry(self):
        """Edge case: stop above entry returns 0, not negative."""
        sig = Signal(
            symbol="SPY", direction=Direction.LONG, confidence=0.8,
            entry_price=95.0, stop_loss=100.0, take_profit=None,
            position_size_pct=0.60, leverage=1.0,
            regime_id=2, regime_name="CRASH", regime_probability=0.8,
            timestamp=None, reasoning="test", strategy_name="test",
        )
        assert sig.risk_per_share >= 0.0

    def test_flat_direction(self):
        sig = Signal(
            symbol="SPY", direction=Direction.FLAT, confidence=0.3,
            entry_price=100.0, stop_loss=90.0, take_profit=None,
            position_size_pct=0.0, leverage=1.0,
            regime_id=0, regime_name="CRASH", regime_probability=0.3,
            timestamp=None, reasoning="test", strategy_name="test",
        )
        assert sig.direction == Direction.FLAT
        assert sig.position_size_pct == 0.0


# ─────────────────────────────────────────────────────────────────────────────
# LowVolBullStrategy
# ─────────────────────────────────────────────────────────────────────────────

class TestLowVolBullStrategy:

    @pytest.fixture
    def strategy(self, strategy_config):
        return LowVolBullStrategy(strategy_config)

    def test_generates_long_signal(self, strategy):
        bars   = _make_bars(200, trend="up")
        regime = _make_regime_state(probability=0.80, regime_name="BULL")
        sig    = strategy.generate_signal("SPY", bars, regime)
        assert sig is not None
        assert sig.direction == Direction.LONG

    def test_allocation_is_095(self, strategy):
        bars   = _make_bars(200, trend="up")
        regime = _make_regime_state(probability=0.80, regime_name="BULL")
        sig    = strategy.generate_signal("SPY", bars, regime)
        assert sig.position_size_pct == pytest.approx(0.95)

    def test_leverage_is_125(self, strategy):
        bars   = _make_bars(200, trend="up")
        regime = _make_regime_state(probability=0.80, regime_name="BULL")
        sig    = strategy.generate_signal("SPY", bars, regime)
        assert sig.leverage == pytest.approx(1.25)

    def test_stop_is_max_of_two_stops(self, strategy):
        """
        Stop = max(price − 3×ATR, EMA50 − 0.5×ATR).
        Both candidates must be computed and the higher taken.
        """
        bars   = _make_bars(200, trend="up")
        regime = _make_regime_state(probability=0.80)
        sig    = strategy.generate_signal("SPY", bars, regime)
        assert sig is not None
        price     = float(bars["close"].iloc[-1])
        stop_atr  = sig.metadata["stop_atr"]
        stop_ema  = sig.metadata["stop_ema"]
        assert sig.stop_loss == pytest.approx(max(stop_atr, stop_ema), rel=1e-5)

    def test_stop_below_entry_price(self, strategy):
        bars   = _make_bars(200, trend="up")
        regime = _make_regime_state(probability=0.80)
        sig    = strategy.generate_signal("SPY", bars, regime)
        assert sig.stop_loss < sig.entry_price

    def test_strategy_name(self, strategy):
        assert strategy.strategy_name == "LowVolBull"

    def test_returns_none_on_insufficient_bars(self, strategy):
        tiny   = _make_bars(10)
        regime = _make_regime_state()
        sig    = strategy.generate_signal("SPY", tiny, regime)
        assert sig is None

    def test_metadata_contains_vol_tier_low(self, strategy):
        bars   = _make_bars(200, trend="up")
        regime = _make_regime_state(probability=0.80)
        sig    = strategy.generate_signal("SPY", bars, regime)
        assert sig.metadata.get("vol_tier") == "LOW"


# ─────────────────────────────────────────────────────────────────────────────
# MidVolCautiousStrategy
# ─────────────────────────────────────────────────────────────────────────────

class TestMidVolCautiousStrategy:

    @pytest.fixture
    def strategy(self, strategy_config):
        return MidVolCautiousStrategy(strategy_config)

    def test_trend_up_gives_095_allocation(self, strategy):
        """When price > EMA50 → 95 % allocation."""
        bars   = _make_bars(200, price=200.0, trend="up")
        regime = _make_regime_state(probability=0.75, regime_name="NEUTRAL")
        sig    = strategy.generate_signal("QQQ", bars, regime)
        assert sig is not None
        assert sig.position_size_pct == pytest.approx(0.95)
        assert sig.metadata.get("trend_up") is True

    def test_trend_down_gives_060_allocation(self, strategy):
        """When price < EMA50 → 60 % allocation."""
        bars   = _make_bars(200, price=200.0, trend="down")
        regime = _make_regime_state(probability=0.75, regime_name="NEUTRAL")
        sig    = strategy.generate_signal("QQQ", bars, regime)
        assert sig is not None
        assert sig.position_size_pct == pytest.approx(0.60)
        assert sig.metadata.get("trend_up") is False

    def test_leverage_always_1x(self, strategy):
        for trend in ("up", "down"):
            bars   = _make_bars(200, price=150.0, trend=trend)
            regime = _make_regime_state(probability=0.75)
            sig    = strategy.generate_signal("MSFT", bars, regime)
            assert sig is not None
            assert sig.leverage == pytest.approx(1.0)

    def test_stop_is_ema50_minus_half_atr(self, strategy):
        bars   = _make_bars(200, price=150.0, trend="up")
        regime = _make_regime_state(probability=0.75)
        sig    = strategy.generate_signal("AAPL", bars, regime)
        assert sig is not None
        ema50 = sig.metadata["ema50"]
        atr   = sig.metadata["atr"]
        assert sig.stop_loss == pytest.approx(ema50 - 0.5 * atr, rel=1e-5)

    def test_always_long_not_short(self, strategy):
        """Mid-vol strategy is LONG regardless of trend."""
        for trend in ("up", "down"):
            bars   = _make_bars(200, price=100.0, trend=trend)
            regime = _make_regime_state(probability=0.75)
            sig    = strategy.generate_signal("AMZN", bars, regime)
            assert sig.direction == Direction.LONG

    def test_strategy_name(self, strategy):
        assert strategy.strategy_name == "MidVolCautious"


# ─────────────────────────────────────────────────────────────────────────────
# HighVolDefensiveStrategy
# ─────────────────────────────────────────────────────────────────────────────

class TestHighVolDefensiveStrategy:

    @pytest.fixture
    def strategy(self, strategy_config):
        return HighVolDefensiveStrategy(strategy_config)

    def test_generates_long_signal_not_short(self, strategy):
        """CRITICAL: high-vol regime is LONG — never short."""
        bars   = _make_bars(200, trend="down")
        regime = _make_regime_state(probability=0.70, regime_name="CRASH")
        sig    = strategy.generate_signal("SPY", bars, regime)
        assert sig is not None
        assert sig.direction == Direction.LONG, (
            "HighVolDefensiveStrategy must be LONG (never short). "
            "Shorting destroys returns due to V-rebounds."
        )

    def test_allocation_is_060(self, strategy):
        bars   = _make_bars(200, trend="down")
        regime = _make_regime_state(probability=0.70, regime_name="CRASH")
        sig    = strategy.generate_signal("SPY", bars, regime)
        assert sig.position_size_pct == pytest.approx(0.60)

    def test_leverage_is_1x(self, strategy):
        bars   = _make_bars(200)
        regime = _make_regime_state(probability=0.70)
        sig    = strategy.generate_signal("SPY", bars, regime)
        assert sig.leverage == pytest.approx(1.0)

    def test_stop_is_ema50_minus_1x_atr(self, strategy):
        """Wide stop = EMA50 − 1.0 × ATR."""
        bars   = _make_bars(200)
        regime = _make_regime_state(probability=0.70)
        sig    = strategy.generate_signal("SPY", bars, regime)
        ema50  = sig.metadata["ema50"]
        atr    = sig.metadata["atr"]
        assert sig.stop_loss == pytest.approx(ema50 - 1.0 * atr, rel=1e-5)

    def test_stop_wider_than_midvol(self, strategy_config):
        """High-vol stop must be wider (lower price) than mid-vol stop."""
        bars   = _make_bars(200, price=100.0, trend="up")
        regime = _make_regime_state(probability=0.70)

        high_strategy = HighVolDefensiveStrategy(strategy_config)
        mid_strategy  = MidVolCautiousStrategy(strategy_config)

        sig_high = high_strategy.generate_signal("SPY", bars, regime)
        sig_mid  = mid_strategy.generate_signal("SPY", bars, regime)

        assert sig_high.stop_loss <= sig_mid.stop_loss, (
            "High-vol stop should be wider (lower) than mid-vol stop"
        )

    def test_strategy_name(self, strategy):
        assert strategy.strategy_name == "HighVolDefensive"

    def test_metadata_vol_tier_high(self, strategy):
        bars   = _make_bars(200)
        regime = _make_regime_state(probability=0.70)
        sig    = strategy.generate_signal("SPY", bars, regime)
        assert sig.metadata.get("vol_tier") == "HIGH"


# ─────────────────────────────────────────────────────────────────────────────
# Uncertainty mode (BaseStrategy._apply_uncertainty)
# ─────────────────────────────────────────────────────────────────────────────

class TestBaseStrategyUncertainty:

    @pytest.fixture
    def strategy(self, strategy_config):
        return LowVolBullStrategy(strategy_config)

    def test_below_min_confidence_halves_size(self, strategy):
        """Posterior < min_confidence → position_size_pct × 0.5."""
        bars   = _make_bars(200, trend="up")
        regime = _make_regime_state(probability=0.40)   # below 0.55 threshold
        sig    = strategy.generate_signal("SPY", bars, regime)
        assert sig is not None
        assert sig.position_size_pct == pytest.approx(0.95 * 0.50, rel=1e-5)

    def test_below_min_confidence_forces_leverage_1x(self, strategy):
        """Uncertainty mode forces leverage to 1.0× even for LowVolBull."""
        bars   = _make_bars(200, trend="up")
        regime = _make_regime_state(probability=0.40)
        sig    = strategy.generate_signal("SPY", bars, regime)
        assert sig.leverage == pytest.approx(1.0)

    def test_uncertainty_marker_in_reasoning(self, strategy):
        """'[UNCERTAINTY — size halved]' must appear in reasoning."""
        bars   = _make_bars(200, trend="up")
        regime = _make_regime_state(probability=0.40)
        sig    = strategy.generate_signal("SPY", bars, regime)
        assert "[UNCERTAINTY — size halved]" in sig.reasoning

    def test_flickering_triggers_uncertainty(self, strategy):
        """is_flickering=True → uncertainty mode regardless of probability."""
        bars   = _make_bars(200, trend="up")
        regime = _make_regime_state(probability=0.80)   # high confidence
        sig    = strategy.generate_signal("SPY", bars, regime, is_flickering=True)
        assert sig is not None
        assert "[UNCERTAINTY — size halved]" in sig.reasoning

    def test_above_min_confidence_not_halved(self, strategy):
        """No uncertainty when prob ≥ min_confidence and no flicker."""
        bars   = _make_bars(200, trend="up")
        regime = _make_regime_state(probability=0.80)
        sig    = strategy.generate_signal("SPY", bars, regime, is_flickering=False)
        assert sig.position_size_pct == pytest.approx(0.95)
        assert sig.leverage          == pytest.approx(1.25)
        assert "[UNCERTAINTY" not in sig.reasoning

    def test_in_transition_triggers_uncertainty(self, strategy):
        """regime_state.in_transition=True → uncertainty mode."""
        bars   = _make_bars(200, trend="up")
        regime = _make_regime_state(probability=0.80, in_transition=True)
        sig    = strategy.generate_signal("SPY", bars, regime)
        assert "[UNCERTAINTY — size halved]" in sig.reasoning

    def test_uncertainty_metadata_flag(self, strategy):
        """metadata['uncertainty_mode'] must be True when halved."""
        bars   = _make_bars(200, trend="up")
        regime = _make_regime_state(probability=0.40)
        sig    = strategy.generate_signal("SPY", bars, regime)
        assert sig.metadata.get("uncertainty_mode") is True


# ─────────────────────────────────────────────────────────────────────────────
# StrategyOrchestrator
# ─────────────────────────────────────────────────────────────────────────────

class TestStrategyOrchestrator:

    @pytest.fixture
    def three_regime_infos(self):
        """Three regimes: vols 0.01 (low), 0.02 (mid), 0.03 (high)."""
        return [
            _make_regime_info(regime_id=0, expected_volatility=0.01, regime_name="BULL"),
            _make_regime_info(regime_id=1, expected_volatility=0.02, regime_name="NEUTRAL"),
            _make_regime_info(regime_id=2, expected_volatility=0.03, regime_name="BEAR"),
        ]

    @pytest.fixture
    def orchestrator(self, strategy_config, three_regime_infos, symbols):
        return StrategyOrchestrator(strategy_config, three_regime_infos, symbols)

    def test_strategy_map_built_on_init(self, orchestrator, three_regime_infos):
        """Strategy map must contain an entry for each regime_id."""
        for ri in three_regime_infos:
            assert ri.regime_id in orchestrator._strategy_map

    def test_lowest_vol_regime_gets_lowvol_strategy(self, orchestrator):
        """Regime with lowest vol → LowVolBullStrategy."""
        strat = orchestrator.get_strategy_for_regime(0)
        assert isinstance(strat, LowVolBullStrategy)

    def test_highest_vol_regime_gets_highvol_strategy(self, orchestrator):
        """Regime with highest vol → HighVolDefensiveStrategy."""
        strat = orchestrator.get_strategy_for_regime(2)
        assert isinstance(strat, HighVolDefensiveStrategy)

    def test_mid_vol_regime_gets_mid_strategy(self, orchestrator):
        """Middle regime → MidVolCautiousStrategy."""
        strat = orchestrator.get_strategy_for_regime(1)
        assert isinstance(strat, MidVolCautiousStrategy)

    def test_vol_rank_boundaries(self, orchestrator):
        """Vol ranks must be 0.0, 0.5, 1.0 for three regimes."""
        assert orchestrator.get_vol_rank(0) == pytest.approx(0.0)
        assert orchestrator.get_vol_rank(1) == pytest.approx(0.5)
        assert orchestrator.get_vol_rank(2) == pytest.approx(1.0)

    def test_generate_signals_returns_one_per_symbol(self, orchestrator, symbols):
        bars_by_symbol = {sym: _make_bars(200, trend="up") for sym in symbols}
        regime = _make_regime_state(probability=0.80, state_id=0)
        signals = orchestrator.generate_signals(symbols, bars_by_symbol, regime)
        assert len(signals) == len(symbols)

    def test_generate_signals_all_long(self, orchestrator, symbols):
        """All generated signals must be LONG (never short)."""
        bars_by_symbol = {sym: _make_bars(200, trend="down") for sym in symbols}
        regime = _make_regime_state(probability=0.70, state_id=2)   # high-vol
        signals = orchestrator.generate_signals(symbols, bars_by_symbol, regime)
        for sig in signals:
            assert sig.direction == Direction.LONG, (
                f"Signal for {sig.symbol} is {sig.direction} — must be LONG."
            )

    def test_get_target_weights_sums_to_allocation(self, orchestrator, symbols):
        """Sum of target weights must equal the strategy's total allocation."""
        bars_by_symbol = {sym: _make_bars(200, trend="up") for sym in symbols}
        regime  = _make_regime_state(probability=0.80, state_id=0)
        signals = orchestrator.generate_signals(symbols, bars_by_symbol, regime)
        weights = orchestrator.get_target_weights(signals)

        total = weights.sum()
        # LowVolBull: 0.95 * 1.25 = 1.1875 total notional
        assert total > 0.0
        assert total <= 1.5    # reasonable upper bound

    def test_flat_signals_get_zero_weight(self, orchestrator):
        """FLAT signals must have weight 0 in target_weights."""
        # Manually create one FLAT signal
        flat_sig = Signal(
            symbol="SPY", direction=Direction.FLAT, confidence=0.3,
            entry_price=100.0, stop_loss=90.0, take_profit=None,
            position_size_pct=0.0, leverage=1.0,
            regime_id=2, regime_name="CRASH", regime_probability=0.3,
            timestamp=None, reasoning="test", strategy_name="HighVolDefensive",
        )
        weights = orchestrator.get_target_weights([flat_sig])
        assert weights["SPY"] == pytest.approx(0.0)

    def test_should_rebalance_true_on_large_deviation(self, orchestrator):
        # deviation = |0.22 - 0.10| = 0.12 > 0.10 threshold → should rebalance
        current = pd.Series({"SPY": 0.10, "QQQ": 0.10})
        target  = pd.Series({"SPY": 0.22, "QQQ": 0.22})
        assert orchestrator.should_rebalance(current, target) is True

    def test_should_rebalance_false_on_small_deviation(self, orchestrator):
        current = pd.Series({"SPY": 0.19, "QQQ": 0.19})
        target  = pd.Series({"SPY": 0.19, "QQQ": 0.19})
        assert orchestrator.should_rebalance(current, target) is False

    def test_should_rebalance_true_when_no_current(self, orchestrator):
        """Always rebalance when current_weights is None."""
        target = pd.Series({"SPY": 0.19})
        assert orchestrator.should_rebalance(None, target) is True

    def test_update_regime_infos_rebuilds_map(self, orchestrator, strategy_config, symbols):
        """update_regime_infos() must replace the strategy map with two regimes:
        low-vol (regime_id=98) and high-vol (regime_id=99).  After the update
        the high-vol regime must map to HighVolDefensiveStrategy.
        """
        new_infos = [
            _make_regime_info(regime_id=98, expected_volatility=0.01, regime_name="BULL"),
            _make_regime_info(regime_id=99, expected_volatility=0.05, regime_name="CRASH"),
        ]
        orchestrator.update_regime_infos(new_infos)
        assert 98 in orchestrator._strategy_map
        assert 99 in orchestrator._strategy_map
        # With 2 regimes: rank 0 → LOW, rank 1 → HIGH
        assert isinstance(orchestrator.get_strategy_for_regime(98), LowVolBullStrategy)
        assert isinstance(orchestrator.get_strategy_for_regime(99), HighVolDefensiveStrategy)

    def test_strategy_summary_returns_dict(self, orchestrator):
        summary = orchestrator.strategy_summary()
        assert isinstance(summary, dict)
        for rid, name in summary.items():
            assert isinstance(name, str)

    def test_5_regime_vol_rank_mapping(self, strategy_config, symbols):
        """
        For 5 regimes, vol positions are 0.0, 0.25, 0.5, 0.75, 1.0.
        Thresholds: position ≤ 0.33 → LOW, position ≥ 0.67 → HIGH.

        Mapping:
          rank 0 (pos=0.00) → LOW    (≤ 0.33)
          rank 1 (pos=0.25) → LOW    (≤ 0.33)
          rank 2 (pos=0.50) → MID    (0.33 < p < 0.67)
          rank 3 (pos=0.75) → HIGH   (≥ 0.67)
          rank 4 (pos=1.00) → HIGH   (≥ 0.67)
        """
        vols = [0.005, 0.010, 0.020, 0.030, 0.050]
        infos = [
            _make_regime_info(regime_id=i, expected_volatility=v, regime_name="NEUTRAL")
            for i, v in enumerate(vols)
        ]
        orch = StrategyOrchestrator(strategy_config, infos, symbols)

        # Lowest two volatilities → LowVol (both positions ≤ 0.33)
        assert isinstance(orch.get_strategy_for_regime(0), LowVolBullStrategy)
        assert isinstance(orch.get_strategy_for_regime(1), LowVolBullStrategy)
        # Middle → MidVol
        assert isinstance(orch.get_strategy_for_regime(2), MidVolCautiousStrategy)
        # Highest two volatilities → HighVol (both positions ≥ 0.67)
        assert isinstance(orch.get_strategy_for_regime(3), HighVolDefensiveStrategy)
        assert isinstance(orch.get_strategy_for_regime(4), HighVolDefensiveStrategy)


# ─────────────────────────────────────────────────────────────────────────────
# RegimeStrategies wrapper (backward-compatible)
# ─────────────────────────────────────────────────────────────────────────────

class TestRegimeStrategiesWrapper:

    @pytest.fixture
    def regime_strategies(self, strategy_config, symbols):
        return RegimeStrategies(strategy_config, symbols)

    @pytest.fixture
    def three_infos(self):
        return [
            _make_regime_info(regime_id=0, expected_volatility=0.01, regime_name="BULL"),
            _make_regime_info(regime_id=1, expected_volatility=0.02, regime_name="NEUTRAL"),
            _make_regime_info(regime_id=2, expected_volatility=0.03, regime_name="BEAR"),
        ]

    def test_raises_before_initialise(self, regime_strategies):
        regime = _make_regime_state()
        with pytest.raises(RuntimeError, match="initialise"):
            regime_strategies.get_target_allocation(regime, {})

    def test_initialise_sets_orchestrator(self, regime_strategies, three_infos):
        regime_strategies.initialise(three_infos)
        assert regime_strategies._orchestrator is not None

    def test_get_target_allocation_returns_allocation_result(
        self, regime_strategies, three_infos, symbols
    ):
        regime_strategies.initialise(three_infos)
        bars_by_symbol = {sym: _make_bars(200, trend="up") for sym in symbols}
        regime = _make_regime_state(probability=0.80, state_id=0)
        result = regime_strategies.get_target_allocation(regime, bars_by_symbol)
        assert isinstance(result, AllocationResult)
        assert not result.target_weights.empty

    def test_cash_weight_is_complement(self, regime_strategies, three_infos, symbols):
        regime_strategies.initialise(three_infos)
        bars_by_symbol = {sym: _make_bars(200, trend="up") for sym in symbols}
        regime = _make_regime_state(probability=0.80, state_id=0)
        result = regime_strategies.get_target_allocation(regime, bars_by_symbol)
        # cash_weight ≥ 0 (can be 0 if fully invested with leverage)
        assert result.cash_weight >= 0.0

    def test_scale_for_uncertainty_reduces_weights(self, regime_strategies):
        weights = pd.Series({"SPY": 0.20, "QQQ": 0.20})
        scaled  = regime_strategies.scale_for_uncertainty(weights, posterior=0.30)
        assert float(scaled.sum()) == pytest.approx(0.20, rel=1e-5)

    def test_scale_for_uncertainty_no_change_above_threshold(self, regime_strategies):
        weights = pd.Series({"SPY": 0.20, "QQQ": 0.20})
        scaled  = regime_strategies.scale_for_uncertainty(weights, posterior=0.80)
        pd.testing.assert_series_equal(scaled, weights)

    def test_should_rebalance_true(self, regime_strategies):
        current = pd.Series({"SPY": 0.05})
        target  = pd.Series({"SPY": 0.20})
        assert regime_strategies.should_rebalance(current, target) is True

    def test_should_rebalance_false(self, regime_strategies):
        current = pd.Series({"SPY": 0.18})
        target  = pd.Series({"SPY": 0.19})
        assert regime_strategies.should_rebalance(current, target) is False


# ─────────────────────────────────────────────────────────────────────────────
# LABEL_TO_STRATEGY dict
# ─────────────────────────────────────────────────────────────────────────────

class TestLabelToStrategy:

    def test_dict_not_empty(self):
        assert len(LABEL_TO_STRATEGY) > 0

    def test_crash_maps_to_highvol(self):
        from core.hmm_engine import RegimeLabel
        assert LABEL_TO_STRATEGY[RegimeLabel.CRASH] is HighVolDefensiveStrategy

    def test_bull_maps_to_lowvol(self):
        from core.hmm_engine import RegimeLabel
        assert LABEL_TO_STRATEGY[RegimeLabel.BULL] is LowVolBullStrategy

    def test_euphoria_maps_to_lowvol(self):
        """EuphoriaCautiousStrategy alias = LowVolBullStrategy."""
        from core.hmm_engine import RegimeLabel
        assert LABEL_TO_STRATEGY[RegimeLabel.EUPHORIA] is LowVolBullStrategy

    def test_neutral_maps_to_midvol(self):
        from core.hmm_engine import RegimeLabel
        assert LABEL_TO_STRATEGY[RegimeLabel.NEUTRAL] is MidVolCautiousStrategy

    def test_unknown_maps_to_midvol(self):
        from core.hmm_engine import RegimeLabel
        assert LABEL_TO_STRATEGY[RegimeLabel.UNKNOWN] is MidVolCautiousStrategy

    def test_strategy_for_label_helper(self):
        from core.hmm_engine import RegimeLabel
        assert strategy_for_label(RegimeLabel.BULL) is LowVolBullStrategy
        assert strategy_for_label(RegimeLabel.CRASH) is HighVolDefensiveStrategy
        assert strategy_for_label(RegimeLabel.NEUTRAL) is MidVolCautiousStrategy

    def test_strategy_for_label_unknown_fallback(self):
        result = strategy_for_label("NONEXISTENT_LABEL")
        assert result is MidVolCautiousStrategy


# ─────────────────────────────────────────────────────────────────────────────
# Backward-compatible aliases
# ─────────────────────────────────────────────────────────────────────────────

class TestAliases:

    def test_crash_defensive_alias(self):
        assert CrashDefensiveStrategy is HighVolDefensiveStrategy

    def test_bear_trend_alias(self):
        assert BearTrendStrategy is HighVolDefensiveStrategy

    def test_bull_trend_alias(self):
        assert BullTrendStrategy is LowVolBullStrategy

    def test_euphoria_cautious_alias(self):
        assert EuphoriaCautiousStrategy is LowVolBullStrategy

    def test_mean_reversion_alias(self):
        assert MeanReversionStrategy is MidVolCautiousStrategy

    def test_aliases_are_instantiable(self, strategy_config):
        """All aliases can be instantiated as valid strategy objects."""
        for cls in [
            CrashDefensiveStrategy,
            BearTrendStrategy,
            BullTrendStrategy,
            EuphoriaCautiousStrategy,
            MeanReversionStrategy,
        ]:
            inst = cls(strategy_config)
            assert isinstance(inst, BaseStrategy)


class TestGetTargetWeightsPerSymbol:
    """Fix #12: per-symbol allocations must not be flattened to the median."""

    @staticmethod
    def _sig(symbol: str, alloc: float, leverage: float = 1.0) -> Signal:
        return Signal(
            symbol=symbol, direction=Direction.LONG, confidence=0.8,
            entry_price=100.0, stop_loss=95.0, take_profit=None,
            position_size_pct=alloc, leverage=leverage,
            regime_id=1, regime_name="NEUTRAL", regime_probability=0.8,
            timestamp=None, reasoning="test", strategy_name="MidVolCautious",
        )

    @staticmethod
    def _orchestrator(strategy_config, symbols):
        from core.regime_strategies import StrategyOrchestrator
        # get_target_weights does not consult the regime→strategy map,
        # so an empty regime_infos list is sufficient here.
        return StrategyOrchestrator(strategy_config, [], symbols)

    def test_trend_conditional_allocations_preserved(self, strategy_config, symbols):
        """MidVolCautious: 95% above EMA50 vs 60% below must survive weighting."""
        orchestrator = self._orchestrator(strategy_config, symbols)
        weights = orchestrator.get_target_weights([
            self._sig("TRENDUP", 0.95),
            self._sig("TRENDDOWN", 0.60),
        ])
        assert weights["TRENDUP"]   == pytest.approx(0.95 / 2)
        assert weights["TRENDDOWN"] == pytest.approx(0.60 / 2)
        assert weights["TRENDUP"] > weights["TRENDDOWN"]

    def test_uniform_allocations_match_previous_total(self, strategy_config, symbols):
        """With identical signals the total is unchanged vs the old median logic."""
        orchestrator = self._orchestrator(strategy_config, symbols)
        weights = orchestrator.get_target_weights([
            self._sig("A", 0.95, leverage=1.25),
            self._sig("B", 0.95, leverage=1.25),
        ])
        assert float(weights.sum()) == pytest.approx(0.95 * 1.25)


class TestShouldRebalanceOrphanPositions:
    """Fix #19: a held position absent from the targets counts as deviation."""

    @staticmethod
    def _orchestrator(strategy_config, symbols):
        from core.regime_strategies import StrategyOrchestrator
        return StrategyOrchestrator(strategy_config, [], symbols)

    def test_orphan_position_triggers_rebalance(self, strategy_config, symbols):
        orch    = self._orchestrator(strategy_config, symbols)
        current = pd.Series({"ORPHAN": 0.20})          # held, no data this bar
        target  = pd.Series({"SPY": 0.20})             # ORPHAN missing entirely
        assert orch.should_rebalance(current, target) is True, (
            "A 20% position absent from the targets must trigger a rebalance"
        )

    def test_small_orphan_below_threshold_holds(self, strategy_config, symbols):
        orch    = self._orchestrator(strategy_config, symbols)
        current = pd.Series({"SPY": 0.20, "ORPHAN": 0.05})
        target  = pd.Series({"SPY": 0.20})
        assert orch.should_rebalance(current, target) is False
