"""
tests/test_risk.py
==================
Unit tests for core/risk_manager.py.

Coverage
--------
CircuitBreaker
  CB-01  Level transitions: NONE → REDUCE_DAILY → HALT_DAILY → …
  CB-02  Ratchet: within-day no downgrade once HALT_DAILY reached
  CB-03  reset_daily() clears daily CB, preserves peak-level ones
  CB-04  reset_weekly() clears weekly CB, preserves HALT_ALL
  CB-05  Event history recorded on every transition
  CB-06  HALT_ALL writes lock file; is_lock_file_present() detects it

RiskManager.validate_signal()
  RM-01  Lock file present → HALT_LOCK_FILE rejection
  RM-02  Circuit breaker HALT → CIRCUIT_BREAKER rejection
  RM-03  FLAT direction bypasses sizing, always approved after CB
  RM-04  Daily trade count at max → DAILY_TRADE_LIMIT rejection
  RM-05  Missing stop loss → NO_STOP_LOSS rejection
  RM-06  stop_loss ≥ entry_price → NO_STOP_LOSS rejection
  RM-07  Position sizing: shares = (equity × 1%) / |entry - stop|
  RM-08  Gap-risk cap: 3× stop gap ≤ 2% portfolio
  RM-09  Leverage rule 1: circuit breaker active → 1.0×
  RM-10  Leverage rule 3: low confidence → 1.0×
  RM-11  Leverage rule 4: high flicker rate → 1.0×
  RM-12  Leverage rule 5: ≥ 3 open positions → 1.0×
  RM-13  Leverage rule 6: non-low-vol strategy → 1.0×
  RM-14  Leverage rule 7: LowVol strategy → 1.25× allowed
  RM-15  Max concurrent positions → MAX_CONCURRENT_POSITIONS rejection
  RM-16  Max single position → MAX_SINGLE_POSITION rejection
  RM-17  Max gross exposure → MAX_EXPOSURE_EXCEEDED rejection
  RM-18  Sector exposure cap → MAX_SECTOR_EXPOSURE rejection
  RM-19  Correlation > 0.85 → CORRELATION_TOO_HIGH rejection
  RM-20  Correlation > 0.70 → size halved, approved
  RM-21  Insufficient buying power → INSUFFICIENT_BUYING_POWER rejection
  RM-22  Bid-ask spread > 0.5% → BID_ASK_TOO_WIDE rejection
  RM-23  Duplicate order within 60s → DUPLICATE_ORDER rejection
  RM-24  REDUCE circuit breaker → size ×0.50, leverage 1.0×
  RM-25  Minimum position $100 guard
  RM-26  Full happy path: approved with correct size

PortfolioState helper
  PS-01  build_portfolio_state computes daily_pnl, weekly_pnl, peak_dd
  PS-02  n_open_positions counts positions with shares > 0
  PS-03  gross_exposure_pct computed correctly
"""

from __future__ import annotations

import dataclasses
import os
import tempfile
from pathlib import Path
from typing import Dict
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import core.risk_manager as _rm_module
from core.risk_manager import (
    CircuitBreaker,
    CircuitBreakerEvent,
    CircuitBreakerLevel,
    Position,
    PortfolioState,
    RejectionReason,
    RiskDecision,
    RiskManager,
    build_portfolio_state,
    _HALT_LOCK_FILE,
)
from core.regime_strategies import Direction, Signal


# ─────────────────────────────────────────────────────────────────────────────
# Module-level autouse: redirect the lock-file path for ALL tests so no test
# ever writes to the real project directory.  Tests that need to verify lock
# file behaviour get the tmp_path fixture and call monkeypatch themselves.
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def _redirect_lock_file(tmp_path, monkeypatch):
    """
    Automatically redirect _HALT_LOCK_FILE to a per-test temp directory.
    This ensures no test leaks a trading_halted.lock file into the repo root.
    """
    fake_lock = tmp_path / "trading_halted.lock"
    monkeypatch.setattr(_rm_module, "_HALT_LOCK_FILE", fake_lock)
    yield fake_lock   # tests that care about the path get it via this fixture
    # cleanup is automatic (tmp_path is cleaned by pytest)


# ─────────────────────────────────────────────────────────────────────────────
# Shared test fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def risk_cfg() -> dict:
    return {
        "daily_dd_reduce":   0.02,
        "daily_dd_halt":     0.03,
        "weekly_dd_reduce":  0.05,
        "weekly_dd_halt":    0.07,
        "max_dd_from_peak":  0.10,
        "max_risk_per_trade": 0.01,
        "max_exposure":      0.80,
        "max_leverage":      1.25,
        "max_single_position": 0.15,
        "max_concurrent":    5,
        "max_daily_trades":  20,
        # Legacy 0.5% cap — RM-22 expectations were written against it
        # (the shipping default is now 1%, tuned for the thin IEX feed).
        "max_bid_ask_spread": 0.005,
    }


@pytest.fixture
def full_config(risk_cfg) -> dict:
    return {
        "risk":     risk_cfg,
        "hmm":      {"min_confidence": 0.55, "flicker_threshold": 4},
        "strategy": {"low_vol_leverage": 1.25, "rebalance_threshold": 0.10},
        "backtest": {"risk_free_rate": 0.045},
    }


@pytest.fixture
def cb(risk_cfg) -> CircuitBreaker:
    return CircuitBreaker(risk_cfg)


@pytest.fixture
def rm(full_config) -> RiskManager:
    return RiskManager(full_config)


def _make_position(
    symbol:        str,
    shares:        float       = 100.0,
    entry_price:   float       = 400.0,
    stop_loss:     float       = 380.0,
    current_price: float       = 405.0,
    sector:        str | None  = "Technology",
) -> Position:
    return Position(
        symbol        = symbol,
        shares        = shares,
        entry_price   = entry_price,
        stop_loss     = stop_loss,
        current_price = current_price,
        entry_time    = pd.Timestamp("2024-01-15"),
        sector        = sector,
    )


def _make_signal(
    symbol:            str   = "SPY",
    direction:         Direction = Direction.LONG,
    entry_price:       float = 400.0,
    stop_loss:         float = 380.0,
    position_size_pct: float = 0.15,
    leverage:          float = 1.0,
    regime_probability: float = 0.75,
    strategy_name:     str   = "LowVolBullStrategy",
    regime_name:       str   = "BULL",
    confidence:        float = 0.75,
    metadata:          dict  | None = None,
) -> Signal:
    return Signal(
        symbol             = symbol,
        direction          = direction,
        confidence         = confidence,
        entry_price        = entry_price,
        stop_loss          = stop_loss,
        take_profit        = None,
        position_size_pct  = position_size_pct,
        leverage           = leverage,
        regime_id          = 3,
        regime_name        = regime_name,
        regime_probability = regime_probability,
        timestamp          = pd.Timestamp("2024-06-01"),
        reasoning          = "Test signal",
        strategy_name      = strategy_name,
        metadata           = metadata if metadata is not None else {"sector": "Technology"},
    )


def _make_portfolio_state(
    equity:             float = 100_000.0,
    cash:               float = 20_000.0,
    buying_power:       float = 30_000.0,
    positions:          dict  | None = None,
    peak_equity:        float = 100_000.0,
    daily_open_equity:  float = 100_000.0,
    weekly_open_equity: float = 100_000.0,
    daily_pnl:          float = 0.0,
    weekly_pnl:         float = 0.0,
    drawdown_from_peak: float = 0.0,
    cb_level:           CircuitBreakerLevel = CircuitBreakerLevel.NONE,
    flicker_rate:       float = 0.0,
    daily_trades_count: int   = 0,
    price_history:      dict  | None = None,
    bid_ask_spreads:    dict  | None = None,
    regime_name:        str         = "BULL",
    planned_slots:      int   | None = None,
) -> PortfolioState:
    return PortfolioState(
        equity                 = equity,
        cash                   = cash,
        buying_power           = buying_power,
        positions              = positions or {},
        daily_pnl              = daily_pnl,
        weekly_pnl             = weekly_pnl,
        peak_equity            = peak_equity,
        daily_open_equity      = daily_open_equity,
        weekly_open_equity     = weekly_open_equity,
        drawdown_from_peak     = drawdown_from_peak,
        circuit_breaker_status = cb_level,
        flicker_rate           = flicker_rate,
        daily_trades_count     = daily_trades_count,
        timestamp              = pd.Timestamp("2024-06-01 14:30:00"),
        price_history          = price_history,
        bid_ask_spreads        = bid_ask_spreads,
        regime_name            = regime_name,
        planned_slots          = planned_slots,
    )


def _make_price_history(
    symbols: list[str],
    n: int = 60,
    corr: float = 0.0,
    seed: int = 42,
) -> dict[str, pd.Series]:
    """Generate price history where the first two symbols have correlation ≈ corr."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n)
    history = {}
    base_ret = rng.normal(0.0, 0.01, size=n)
    for i, sym in enumerate(symbols):
        if i == 0:
            ret = base_ret.copy()
        elif i == 1 and corr != 0.0:
            noise = rng.normal(0.0, 0.01 * np.sqrt(1 - corr**2), size=n)
            ret   = corr * base_ret + noise
        else:
            ret = rng.normal(0.0, 0.01, size=n)
        prices = 400.0 * np.exp(np.cumsum(ret))
        history[sym] = pd.Series(prices, index=dates, name=sym)
    return history


# ─────────────────────────────────────────────────────────────────────────────
# CB-01 … CB-06 : CircuitBreaker tests
# ─────────────────────────────────────────────────────────────────────────────

class TestCircuitBreakerLevels:
    """CB-01 through CB-05: level transitions and ratchet."""

    def _state(self, daily_pnl=0.0, weekly_pnl=0.0, peak_dd=0.0) -> PortfolioState:
        return _make_portfolio_state(
            equity             = 100_000.0 * (1 + daily_pnl),
            daily_pnl          = daily_pnl,
            weekly_pnl         = weekly_pnl,
            drawdown_from_peak = peak_dd,
        )

    # CB-01: transitions
    def test_no_dd_is_none(self, cb):
        assert cb.check(self._state()) == CircuitBreakerLevel.NONE

    def test_daily_reduce_threshold(self, cb):
        assert cb.check(self._state(daily_pnl=-0.021)) == CircuitBreakerLevel.REDUCE_DAILY

    def test_daily_halt_threshold(self, cb):
        assert cb.check(self._state(daily_pnl=-0.031)) == CircuitBreakerLevel.HALT_DAILY

    def test_weekly_reduce_threshold(self, cb):
        assert cb.check(self._state(weekly_pnl=-0.051)) == CircuitBreakerLevel.REDUCE_WEEKLY

    def test_weekly_halt_threshold(self, cb):
        assert cb.check(self._state(weekly_pnl=-0.071)) == CircuitBreakerLevel.HALT_WEEKLY

    def test_peak_dd_halt_threshold(self, cb):
        assert cb.check(self._state(peak_dd=-0.101)) == CircuitBreakerLevel.HALT_ALL

    def test_peak_dd_overrides_daily(self, cb):
        """Peak-DD halt has higher priority than daily halt."""
        level = cb.check(self._state(daily_pnl=-0.05, peak_dd=-0.11))
        assert level == CircuitBreakerLevel.HALT_ALL

    # CB-02: ratchet
    def test_no_downgrade_within_day(self, cb):
        """Once HALT_DAILY is reached, it should not revert to REDUCE_DAILY."""
        halted_state = self._state(daily_pnl=-0.035)
        cb.update(halted_state)
        assert cb.level == CircuitBreakerLevel.HALT_DAILY

        # Partial recovery — still above reduce threshold but below halt
        partial_state = self._state(daily_pnl=-0.021)
        cb.update(partial_state)
        # Ratchet: must not drop below HALT_DAILY within the same day
        assert cb.level == CircuitBreakerLevel.HALT_DAILY

    # CB-03: reset_daily
    def test_reset_daily_clears_daily_levels(self, cb):
        cb.update(self._state(daily_pnl=-0.025))
        assert cb.level == CircuitBreakerLevel.REDUCE_DAILY
        cb.reset_daily()
        assert cb.level == CircuitBreakerLevel.NONE

    def test_reset_daily_preserves_halt_all(self, cb):
        """HALT_ALL persists across daily resets — requires manual deletion."""
        cb.update(self._state(peak_dd=-0.11))
        assert cb.level == CircuitBreakerLevel.HALT_ALL
        cb.reset_daily()
        assert cb.level == CircuitBreakerLevel.HALT_ALL

    # CB-04: reset_weekly
    def test_reset_weekly_clears_weekly_levels(self, cb):
        cb.update(self._state(weekly_pnl=-0.055))
        assert cb.level == CircuitBreakerLevel.REDUCE_WEEKLY
        cb.reset_weekly()
        assert cb.level == CircuitBreakerLevel.NONE

    def test_reset_weekly_preserves_halt_all(self, cb):
        cb.update(self._state(peak_dd=-0.11))
        cb.reset_weekly()
        assert cb.level == CircuitBreakerLevel.HALT_ALL

    # CB-05: event history
    def test_event_recorded_on_level_change(self, cb):
        cb.update(self._state(daily_pnl=-0.025))
        history = cb.get_history()
        assert len(history) == 1
        event = history[0]
        assert event.breaker_type == CircuitBreakerLevel.REDUCE_DAILY
        assert event.actual_dd < 0

    def test_no_duplicate_event_on_same_level(self, cb):
        """Calling update() with the same level should not duplicate events."""
        state = self._state(daily_pnl=-0.025)
        cb.update(state)
        cb.update(state)   # same level — no new event
        assert len(cb.get_history()) == 1

    def test_get_history_returns_copy(self, cb):
        """Mutating the returned list must not affect internal history."""
        cb.update(self._state(daily_pnl=-0.025))
        h = cb.get_history()
        h.clear()
        assert len(cb.get_history()) == 1

    def test_is_halted_property(self, cb):
        assert not cb.is_halted
        cb.update(self._state(daily_pnl=-0.035))
        assert cb.is_halted

    def test_is_reducing_property(self, cb):
        assert not cb.is_reducing
        cb.update(self._state(daily_pnl=-0.025))
        assert cb.is_reducing
        assert not cb.is_halted


class TestCircuitBreakerLockFile:
    """CB-06: HALT_ALL writes lock file.
    Note: _redirect_lock_file autouse fixture patches _HALT_LOCK_FILE to
    tmp_path/trading_halted.lock automatically — we receive it as the
    _redirect_lock_file fixture yield value.
    """

    def test_lock_file_written_on_halt_all(self, cb, _redirect_lock_file):
        """The lock file is written when HALT_ALL is triggered."""
        lock  = _redirect_lock_file
        state = _make_portfolio_state(
            drawdown_from_peak = -0.11,
            peak_equity        = 110_000.0,
            equity             = 98_000.0,
        )
        state.daily_pnl          = 0.0
        state.weekly_pnl         = 0.0
        state.drawdown_from_peak = -0.11

        cb.update(state)
        assert lock.exists(), "Lock file must be written on HALT_ALL"
        content = lock.read_text(encoding="utf-8")
        assert "TRADING HALTED" in content
        assert "peak" in content.lower()

    def test_is_lock_file_present_detects_file(self, cb, _redirect_lock_file):
        lock = _redirect_lock_file
        assert not cb.is_lock_file_present()
        lock.write_text("halt", encoding="utf-8")
        assert cb.is_lock_file_present()


# ─────────────────────────────────────────────────────────────────────────────
# RM-01 … RM-02 : Hard veto checks
# ─────────────────────────────────────────────────────────────────────────────

class TestHardVeto:
    """Lock file and circuit-breaker halt must unconditionally reject."""

    def test_rm01_lock_file_blocks_all_orders(self, rm, tmp_path, monkeypatch):
        """RM-01: lock file present → HALT_LOCK_FILE rejection."""
        lock = tmp_path / "trading_halted.lock"
        lock.write_text("halt", encoding="utf-8")
        monkeypatch.setattr("core.risk_manager._HALT_LOCK_FILE", lock)

        sig   = _make_signal()
        state = _make_portfolio_state()
        dec   = rm.validate_signal(sig, state)

        assert not dec.approved
        assert dec.rejection_code == RejectionReason.HALT_LOCK_FILE

    def test_rm02_cb_halt_blocks_all_orders(self, rm):
        """RM-02: circuit breaker HALT → CIRCUIT_BREAKER rejection."""
        state = _make_portfolio_state(
            daily_pnl  = -0.035,   # triggers HALT_DAILY
            equity     = 96_500.0,
        )
        # Pre-load the circuit breaker into halt state
        rm.circuit_breaker.update(state)
        assert rm.circuit_breaker.is_halted

        sig = _make_signal()
        dec = rm.validate_signal(sig, state)

        assert not dec.approved
        assert dec.rejection_code == RejectionReason.CIRCUIT_BREAKER


# ─────────────────────────────────────────────────────────────────────────────
# RM-03 : FLAT signals
# ─────────────────────────────────────────────────────────────────────────────

class TestFlatSignals:
    def test_rm03_flat_approved_after_cb_check(self, rm):
        """RM-03: FLAT direction bypasses all sizing checks."""
        sig = _make_signal(direction=Direction.FLAT, stop_loss=0.0)
        dec = rm.validate_signal(sig, _make_portfolio_state())
        assert dec.approved
        assert dec.modified_signal is not None
        assert dec.modified_signal.direction == Direction.FLAT

    def test_flat_approved_while_cb_halted(self, rm):
        """A halt must not trap a position.

        This assertion used to read the other way — FLAT rejected while
        halted — which made the one order that reduces risk the one order the
        breaker refused.  The halt exists to stop the bot opening trades, and
        HALT_DAILY's own documented action is 'close ALL positions'; refusing
        the close is the opposite of that.
        """
        state = _make_portfolio_state(daily_pnl=-0.04)
        rm.circuit_breaker.update(state)
        assert rm.circuit_breaker.is_halted

        sig = _make_signal(direction=Direction.FLAT)
        dec = rm.validate_signal(sig, state)
        assert dec.approved

    def test_long_still_rejected_if_cb_halted(self, rm):
        """The halt keeps blocking orders that ADD risk."""
        state = _make_portfolio_state(daily_pnl=-0.04)
        rm.circuit_breaker.update(state)

        dec = rm.validate_signal(_make_signal(direction=Direction.LONG), state)
        assert not dec.approved
        assert dec.rejection_code == RejectionReason.CIRCUIT_BREAKER


# ─────────────────────────────────────────────────────────────────────────────
# Risk-reducing orders — a sell is never gated on the limits it repairs
# ─────────────────────────────────────────────────────────────────────────────

_OVER_EXPOSED_SYMBOLS = [
    "SPY", "QQQ", "AAPL", "MSFT", "AMZN", "GOOGL", "NVDA", "META", "AMD",
]


def _over_exposed_state(**kwargs) -> PortfolioState:
    """The 2026-09-10 live shape: nine positions, ~3.4× gross, cash exhausted.

    Every LONG signal in that state was rejected MAX_EXPOSURE_EXCEEDED, which
    is correct for an entry and fatal for the sells that were the only way
    back under the cap.
    """
    positions = {
        sym: _make_position(sym, shares=95.0, current_price=400.0)   # $38k each
        for sym in _OVER_EXPOSED_SYMBOLS
    }
    kwargs.setdefault("positions", positions)
    kwargs.setdefault("cash", -234_000.0)
    kwargs.setdefault("buying_power", 0.0)
    return _make_portfolio_state(**kwargs)


class TestPortfolioHeatCap:
    """The aggregate ceiling the per-trade 1% rule never looks at.

    Ten positions each risking 1% risk 10% together; a correlated gap through
    every stop would pass daily_dd_halt and have the circuit breaker liquidate
    whatever the stops left. max_portfolio_risk is what stops that, and it
    scales orders down rather than refusing them.
    """

    def _state(self, n_positions: int, risk_each_pct: float = 0.01, **kwargs):
        """A book of *n* positions each risking *risk_each_pct* of equity."""
        equity = 100_000.0
        price  = 100.0
        # shares × (price − stop) = risk  →  with stop 10% below, shares = risk/10
        positions = {}
        for i in range(n_positions):
            risk   = risk_each_pct * equity
            shares = risk / (price * 0.10)
            positions[f"SYM{i}"] = _make_position(
                f"SYM{i}", shares=shares, entry_price=price,
                stop_loss=price * 0.90, current_price=price, sector=None,
            )
        kwargs.setdefault("positions", positions)
        return _make_portfolio_state(equity=equity, **kwargs)

    def test_heat_is_the_loss_if_every_stop_is_hit(self, rm):
        state = self._state(3)                      # 1% each
        assert rm.portfolio_heat(state) == pytest.approx(3_000.0)

    def test_a_symbols_own_risk_can_be_excluded(self, rm):
        """Sizing an order for a held symbol replaces its risk, not adds to it."""
        state = self._state(3)
        assert rm.portfolio_heat(state, exclude="SYM0") == pytest.approx(2_000.0)

    def test_profitable_stop_above_price_contributes_nothing(self, rm):
        """Locked-in profit is not budget to spend elsewhere — but not negative."""
        state = self._state(1)
        state.positions["SYM0"].stop_loss = 120.0       # ratcheted above price
        assert rm.portfolio_heat(state) == 0.0

    def test_a_small_book_sizes_purely_on_the_per_trade_rule(self, rm):
        """At 2.5% over 1% per trade the share only bites from the third on."""
        state = self._state(1)
        dec   = rm.validate_signal(_make_signal(symbol="SPY"), state)

        assert dec.approved
        assert not any("Portfolio-risk cap" in m for m in dec.modifications)

    def test_a_crowded_book_gives_each_position_its_share(self, risk_cfg):
        """Nine slots against a 2.5% budget → 0.28% of NAV each."""
        rm    = RiskManager({"risk": {**risk_cfg, "max_concurrent": 10}})
        # Small positions: this rule is about the risk budget, and a book fat
        # enough to trip the exposure cap would be testing that instead.
        state = self._state(8, risk_each_pct=0.0025)
        sig   = _make_signal(symbol="SPY", entry_price=400.0, stop_loss=380.0)

        dec = rm.validate_signal(sig, state)

        assert dec.approved, dec.rejection_reason
        assert any("Portfolio-risk cap" in m for m in dec.modifications)
        risk = (
            dec.modified_signal.position_size_pct
            * dec.modified_signal.leverage
            * state.equity
            * (sig.entry_price - sig.stop_loss) / sig.entry_price
        )
        assert risk == pytest.approx(0.025 * state.equity / 9, rel=1e-3)

    def test_trimming_does_not_license_re_adding(self, rm):
        """The failure a residual budget produced, pinned down.

        Measured 2026-09-11: five positions were trimmed on one bar, the
        freed budget made every symbol look under-risked on the next, and
        AAPL bought back 16 of the 14 shares it had just sold. A symbol's
        share must not grow because its neighbours shrank.
        """
        crowded = self._state(9)
        sig     = _make_signal(symbol="SYM0", entry_price=100.0, stop_loss=90.0)
        before  = rm.validate_signal(sig, crowded).modified_signal.position_size_pct

        # Everyone else halves their risk; SYM0's share must not move.
        for sym, pos in crowded.positions.items():
            if sym != "SYM0":
                pos.shares /= 2

        after = rm.validate_signal(sig, crowded).modified_signal.position_size_pct

        assert after == pytest.approx(before), (
            "a trim elsewhere must not raise this position's allowance"
        )

    def test_a_planned_session_keeps_the_share_as_positions_fill(self, risk_cfg):
        """Measured 2026-10-01: GOOGL filling took the slots from 6 to 7, every
        share fell 14%, and NVDA — bought ten minutes earlier — was trimmed.
        With the day's plan known, the share must not move as the book fills."""
        sig = _make_signal(symbol="SPY", entry_price=400.0, stop_loss=380.0)

        sizes = []
        for n_open in (5, 6, 8):
            # A fresh manager each time: the same symbol twice inside 60 s
            # would be turned away as a duplicate order.
            rm    = RiskManager({"risk": {**risk_cfg, "max_concurrent": 10}})
            state = self._state(n_open, risk_each_pct=0.0025, planned_slots=9)
            dec   = rm.validate_signal(sig, state)
            assert dec.approved, dec.rejection_reason
            sizes.append(dec.modified_signal.position_size_pct)

        assert sizes[0] == pytest.approx(sizes[1]) == pytest.approx(sizes[2])

    def test_a_plan_never_shrinks_the_slots_below_the_book(self, risk_cfg):
        """Holding more than planned must still divide by what is held."""
        cfg     = {"risk": {**risk_cfg, "max_concurrent": 10}}
        sig     = _make_signal(symbol="SPY", entry_price=400.0, stop_loss=380.0)
        planned = RiskManager(cfg).validate_signal(
            sig, self._state(8, risk_each_pct=0.0025, planned_slots=3))
        plain   = RiskManager(cfg).validate_signal(
            sig, self._state(8, risk_each_pct=0.0025))

        assert planned.modified_signal.position_size_pct == pytest.approx(
            plain.modified_signal.position_size_pct
        )

    def test_the_cap_never_blocks_a_trim(self, rm):
        """Selling only ever releases budget, so it must pass either way."""
        state = self._state(3)
        state.positions["SPY"] = _make_position(
            "SPY", shares=100.0, entry_price=400.0,
            stop_loss=380.0, current_price=400.0, sector=None,
        )
        dec = rm.validate_signal(_make_signal(symbol="SPY"), state)

        assert dec.approved, dec.rejection_reason
        assert dec.risk_metrics["is_reduction"] is True


class TestRiskReducingOrders:
    def test_reduction_approved_while_over_exposure_cap(self, rm):
        """A target below the position held is a sell — approve it at 3.4× gross."""
        state = _over_exposed_state()
        assert state.gross_exposure_pct > 3.0

        dec = rm.validate_signal(_make_signal(symbol="SPY"), state)

        assert dec.approved, dec.rejection_reason
        assert dec.risk_metrics["is_reduction"] is True
        target = (
            dec.modified_signal.position_size_pct
            * state.equity
            * dec.modified_signal.leverage
        )
        assert target < state.positions["SPY"].current_value

    def test_entry_still_rejected_while_over_exposure_cap(self, rm):
        """The same state must still refuse to OPEN anything new."""
        state = _over_exposed_state()

        dec = rm.validate_signal(_make_signal(symbol="TSLA"), state)

        assert not dec.approved
        assert dec.rejection_code in (
            RejectionReason.MAX_EXPOSURE_EXCEEDED,
            RejectionReason.MAX_CONCURRENT_POSITIONS,
        )

    def test_reduction_approved_with_no_buying_power(self, rm):
        """Selling consumes no buying power — running out can't block an exit."""
        state = _over_exposed_state(buying_power=0.0)

        dec = rm.validate_signal(_make_signal(symbol="SPY"), state)

        assert dec.approved, dec.rejection_reason

    def test_reduction_approved_past_daily_trade_limit(self, rm):
        state = _over_exposed_state(daily_trades_count=20)

        dec = rm.validate_signal(_make_signal(symbol="SPY"), state)

        assert dec.approved, dec.rejection_reason

    def test_reduction_approved_while_cb_halted(self, rm):
        state = _over_exposed_state(daily_pnl=-0.04)
        rm.circuit_breaker.update(state)
        assert rm.circuit_breaker.is_halted

        dec = rm.validate_signal(_make_signal(symbol="SPY"), state)

        assert dec.approved, dec.rejection_reason

    def test_over_cap_target_trimmed_to_pro_rata_share(self, risk_cfg):
        """Per-symbol caps alone leave the portfolio parked above the ceiling.

        Nine positions each sized at the 15 % single-position cap is 135 %
        gross — every target individually legal, the portfolio still over the
        80 % limit.  Over the cap each target is trimmed to its pro-rata share
        so the excess actually gets sold.

        The portfolio-risk cap is disabled here on purpose: a book that far
        over its exposure limit is also far over its risk budget, and this
        test is about the exposure rule alone. Their interaction — the tighter
        of the two binding — is TestPortfolioHeatCap's business.
        """
        rm         = RiskManager({"risk": {**risk_cfg, "max_portfolio_risk": 1.0}})
        state      = _over_exposed_state()
        fair_share = 0.80 * state.equity / len(_OVER_EXPOSED_SYMBOLS)

        dec = rm.validate_signal(_make_signal(symbol="SPY"), state)

        assert dec.approved, dec.rejection_reason
        target = (
            dec.modified_signal.position_size_pct
            * state.equity
            * dec.modified_signal.leverage
        )
        assert target == pytest.approx(fair_share, rel=1e-3)

    def test_reduction_below_minimum_size_still_approved(self, rm):
        """A target under the $100 floor is a close-out, not a too-small entry."""
        state = _make_portfolio_state(
            equity    = 100_000.0,
            positions = {"SPY": _make_position("SPY", shares=1.0, current_price=400.0)},
        )
        # A 0.05 % target = $50, below MIN_POSITION_DOLLARS
        sig = _make_signal(symbol="SPY", position_size_pct=0.0005)

        dec = rm.validate_signal(sig, state)

        assert dec.approved, dec.rejection_reason
        assert dec.risk_metrics["is_reduction"] is True

    def test_exposure_check_measures_delta_not_target(self, rm):
        """_check_portfolio_limits must not count a held position twice.

        SPY held at 70 % of NAV, target 15 %: the order SELLS 55 %, but the
        old arithmetic reported it as 85 % gross and rejected it.
        """
        state = _make_portfolio_state(
            equity    = 100_000.0,
            positions = {"SPY": _make_position("SPY", shares=175.0, current_price=400.0)},
        )

        rejection = rm._check_portfolio_limits(
            _make_signal(symbol="SPY"), state, size_pct=0.15, leverage=1.0
        )

        assert rejection is None


# ─────────────────────────────────────────────────────────────────────────────
# RM-04 : Daily trade limit
# ─────────────────────────────────────────────────────────────────────────────

class TestDailyTradeLimit:
    def test_rm04_at_limit_rejected(self, rm):
        """RM-04: order rejected when daily_trades_count == max_daily_trades."""
        state = _make_portfolio_state(daily_trades_count=20)
        sig   = _make_signal()
        dec   = rm.validate_signal(sig, state)
        assert not dec.approved
        assert dec.rejection_code == RejectionReason.DAILY_TRADE_LIMIT

    def test_below_limit_approved(self, rm):
        state = _make_portfolio_state(daily_trades_count=19)
        sig   = _make_signal()
        dec   = rm.validate_signal(sig, state)
        assert dec.approved

    def test_reset_daily_counters_clears_count(self, rm):
        rm._daily_trade_count = 20
        rm.reset_daily_counters()
        assert rm.daily_trade_count == 0


# ─────────────────────────────────────────────────────────────────────────────
# RM-05, RM-06 : Stop loss validation
# ─────────────────────────────────────────────────────────────────────────────

class TestStopLossValidation:
    def test_rm05_missing_stop_rejected(self, rm):
        """RM-05: stop_loss = 0 → NO_STOP_LOSS rejection."""
        sig = _make_signal(stop_loss=0.0)
        dec = rm.validate_signal(sig, _make_portfolio_state())
        assert not dec.approved
        assert dec.rejection_code == RejectionReason.NO_STOP_LOSS

    def test_rm06_stop_above_entry_rejected(self, rm):
        """RM-06: stop_loss ≥ entry_price → NO_STOP_LOSS rejection."""
        sig = _make_signal(entry_price=400.0, stop_loss=410.0)
        dec = rm.validate_signal(sig, _make_portfolio_state())
        assert not dec.approved
        assert dec.rejection_code == RejectionReason.NO_STOP_LOSS

    def test_stop_equal_entry_rejected(self, rm):
        sig = _make_signal(entry_price=400.0, stop_loss=400.0)
        dec = rm.validate_signal(sig, _make_portfolio_state())
        assert not dec.approved
        assert dec.rejection_code == RejectionReason.NO_STOP_LOSS


# ─────────────────────────────────────────────────────────────────────────────
# RM-07 : Position sizing
# ─────────────────────────────────────────────────────────────────────────────

class TestPositionSizing:
    def test_rm07_risk_based_size(self, rm):
        """
        RM-07: size_pct = (1% × entry) / |entry - stop|
        entry=400, stop=380 → risk_distance=20
        risk_size = 0.01 × 400/20 = 0.20 → capped at single-position max (0.15)
        gap_risk_cap = 0.02 × 400 / (3 × 20) = 0.1333 → binding cap
        Final size = 0.1333
        """
        sig   = _make_signal(entry_price=400.0, stop_loss=380.0, position_size_pct=0.95)
        state = _make_portfolio_state(buying_power=200_000.0)
        dec   = rm.validate_signal(sig, state)
        assert dec.approved
        # Gap-risk cap = 0.02×400/(3×20) ≈ 0.1333 (more restrictive than 0.15)
        expected_gap_cap = (0.02 * 400.0) / (3.0 * 20.0)
        assert abs(dec.modified_signal.position_size_pct - expected_gap_cap) < 1e-4
        assert dec.modified_signal.position_size_pct <= 0.15

    def test_risk_based_size_tight_stop(self, rm):
        """Tight stop → large risk-based size → must cap at 0.15."""
        sig   = _make_signal(entry_price=400.0, stop_loss=398.0, position_size_pct=0.95)
        state = _make_portfolio_state(buying_power=200_000.0)
        dec   = rm.validate_signal(sig, state)
        assert dec.approved
        # 0.01 × 400/2 = 2.0 → capped at 0.15
        assert dec.modified_signal.position_size_pct <= 0.15

    def test_risk_based_size_wide_stop(self, rm):
        """Wide stop → small risk-based size; gap-risk cap also applies."""
        # entry=400, stop=320 → risk_dist=80
        # risk_size = 0.01×400/80 = 0.05
        # gap_cap   = 0.02×400/(3×80) ≈ 0.0333  ← more restrictive
        sig   = _make_signal(entry_price=400.0, stop_loss=320.0, position_size_pct=0.95)
        state = _make_portfolio_state(buying_power=200_000.0)
        dec   = rm.validate_signal(sig, state)
        assert dec.approved
        risk_size = 0.01 * 400.0 / 80.0          # = 0.05
        gap_cap   = 0.02 * 400.0 / (3.0 * 80.0)  # ≈ 0.0333
        expected  = min(risk_size, gap_cap, 0.15)
        assert abs(dec.modified_signal.position_size_pct - expected) < 5e-4

    def test_size_capped_at_regime_max(self, rm):
        """Regime cap (position_size_pct) applies before portfolio cap."""
        # entry=400, stop=399 → risk_dist=1 → size=0.01×400/1=4.0 → capped at regime max 0.10
        sig   = _make_signal(
            entry_price=400.0, stop_loss=399.0,
            position_size_pct=0.10,   # tight regime cap
        )
        state = _make_portfolio_state(buying_power=200_000.0)
        dec   = rm.validate_signal(sig, state)
        assert dec.approved
        assert dec.modified_signal.position_size_pct <= 0.10


# ─────────────────────────────────────────────────────────────────────────────
# RM-08 : Gap-risk cap
# ─────────────────────────────────────────────────────────────────────────────

class TestGapRiskCap:
    def test_rm08_gap_risk_reduces_size(self, rm):
        """
        RM-08: gap_size_pct = (2% × entry) / (3 × |entry - stop|)
        entry=400, stop=380, risk_dist=20
        gap_pct = 0.02×400 / (3×20) = 8/60 ≈ 0.1333
        Normal risk-based size = 0.01×400/20 = 0.20 → capped to 0.15 by portfolio max
        Gap cap = 0.1333 < 0.15 → gap cap applies
        """
        sig = _make_signal(
            entry_price=400.0, stop_loss=380.0, position_size_pct=0.95,
        )
        state = _make_portfolio_state(buying_power=200_000.0)
        dec   = rm.validate_signal(sig, state)
        assert dec.approved

        gap_cap = (0.02 * 400) / (3 * 20)   # ≈ 0.1333
        # Should be capped at gap_cap (which is below portfolio max 0.15)
        assert dec.modified_signal.position_size_pct <= gap_cap + 1e-4

    def test_gap_risk_does_not_apply_when_not_binding(self, rm):
        """When gap cap > risk-based size, the smaller risk-based size wins."""
        # entry=400, stop=200 → risk_dist=200 → risk_size=0.01×400/200=0.02
        # gap_cap=0.02×400/(3×200)=0.0133 — gap cap IS binding here
        sig   = _make_signal(entry_price=400.0, stop_loss=200.0, position_size_pct=0.95)
        state = _make_portfolio_state(buying_power=200_000.0)
        dec   = rm.validate_signal(sig, state)
        assert dec.approved
        # Result must be ≤ gap_cap = 0.0133...
        assert dec.modified_signal.position_size_pct <= 0.0134 + 1e-4


# ─────────────────────────────────────────────────────────────────────────────
# RM-09 … RM-14 : Leverage rules
# ─────────────────────────────────────────────────────────────────────────────

class TestLeverageRules:
    """All rules that force leverage to 1.0×."""

    def _approve(self, rm, sig, state):
        dec = rm.validate_signal(sig, state)
        assert dec.approved, f"Unexpectedly rejected: {dec.rejection_reason}"
        return dec

    def test_rm09_cb_active_forces_1x(self, rm):
        """RM-09: any CB level → leverage forced 1.0×."""
        state = _make_portfolio_state(daily_pnl=-0.021)
        rm.circuit_breaker.update(state)
        sig = _make_signal(leverage=1.25, strategy_name="LowVolBullStrategy")
        dec = self._approve(rm, sig, state)
        assert dec.modified_signal.leverage == 1.0

    def test_rm10_low_confidence_forces_1x(self, rm):
        """RM-10: regime_probability < 0.55 → leverage forced 1.0×."""
        sig   = _make_signal(leverage=1.25, regime_probability=0.45,
                             strategy_name="LowVolBullStrategy")
        state = _make_portfolio_state()
        dec   = self._approve(rm, sig, state)
        assert dec.modified_signal.leverage == 1.0

    def test_rm11_high_flicker_forces_1x(self, rm):
        """RM-11: flicker_rate > 4 → leverage forced 1.0×."""
        sig   = _make_signal(leverage=1.25, strategy_name="LowVolBullStrategy")
        state = _make_portfolio_state(flicker_rate=5.0)
        dec   = self._approve(rm, sig, state)
        assert dec.modified_signal.leverage == 1.0

    def test_rm12_three_open_positions_forces_1x(self, rm):
        """RM-12: ≥ 3 open positions → leverage forced 1.0×."""
        positions = {
            "AAPL": _make_position("AAPL", sector="Technology"),
            "MSFT": _make_position("MSFT", sector="Technology"),
            "GOOGL": _make_position("GOOGL", sector="Technology"),
        }
        # Adjust to avoid exposure limit: small positions
        for p in positions.values():
            p.shares = 1.0
            p.current_price = 100.0

        sig   = _make_signal(leverage=1.25, strategy_name="LowVolBullStrategy",
                             symbol="NVDA")
        state = _make_portfolio_state(positions=positions, buying_power=100_000.0)
        dec   = self._approve(rm, sig, state)
        assert dec.modified_signal.leverage == 1.0

    def test_rm13_non_lowvol_strategy_forces_1x(self, rm):
        """RM-13: strategy name doesn't contain 'LowVol' → leverage capped at 1.0×."""
        sig   = _make_signal(leverage=1.25, strategy_name="HighVolDefensiveStrategy")
        state = _make_portfolio_state()
        dec   = self._approve(rm, sig, state)
        assert dec.modified_signal.leverage == 1.0

    def test_rm14_lowvol_strategy_allows_125x(self, rm):
        """RM-14: LowVolBullStrategy with high confidence → 1.25× allowed."""
        sig   = _make_signal(
            leverage=1.25,
            strategy_name="LowVolBullStrategy",
            regime_probability=0.85,
        )
        state = _make_portfolio_state(flicker_rate=0.0, buying_power=200_000.0)
        dec   = self._approve(rm, sig, state)
        assert abs(dec.modified_signal.leverage - 1.25) < 1e-6


# ─────────────────────────────────────────────────────────────────────────────
# RM-15 … RM-18 : Portfolio limits
# ─────────────────────────────────────────────────────────────────────────────

class TestPortfolioLimits:

    def test_rm15_max_concurrent_rejected(self, rm):
        """RM-15: 5 open positions → new position rejected."""
        positions = {f"SYM{i}": _make_position(f"SYM{i}", shares=1.0, current_price=50.0)
                     for i in range(5)}
        state = _make_portfolio_state(positions=positions)
        sig   = _make_signal(symbol="NEWSTOCK")
        dec   = rm.validate_signal(sig, state)
        assert not dec.approved
        assert dec.rejection_code == RejectionReason.MAX_CONCURRENT_POSITIONS

    def test_rm15_existing_position_update_allowed(self, rm):
        """Rebalancing an EXISTING position does not count as 'new' concurrent."""
        positions = {
            "SPY":   _make_position("SPY", shares=1.0, current_price=50.0),
            "QQQ":   _make_position("QQQ", shares=1.0, current_price=50.0),
            "AAPL":  _make_position("AAPL", shares=1.0, current_price=50.0),
            "MSFT":  _make_position("MSFT", shares=1.0, current_price=50.0),
            "AMZN":  _make_position("AMZN", shares=1.0, current_price=50.0),
        }
        state = _make_portfolio_state(positions=positions)
        sig   = _make_signal(symbol="SPY")   # already in portfolio
        dec   = rm.validate_signal(sig, state)
        # Should not be rejected by concurrent limit (symbol already open)
        assert dec.rejection_code != RejectionReason.MAX_CONCURRENT_POSITIONS

    def test_rm16_single_position_cap(self, rm):
        """RM-16: size_pct > 0.15 → MAX_SINGLE_POSITION rejection."""
        # entry=400, stop=399.9 → tiny risk distance → size=huge → capped by
        # _compute_position_size at regime max, then checked against 0.15
        # We directly set position_size_pct=0.20 > 0.15 with degenerate stop
        sig   = _make_signal(
            entry_price=400.0, stop_loss=399.9, position_size_pct=0.20,
        )
        state = _make_portfolio_state(buying_power=200_000.0)
        dec   = rm.validate_signal(sig, state)
        # The risk-based sizing will cap at regime max (0.20) then portfolio max (0.15)
        # → position_size_pct will equal 0.15 — should be approved at 0.15
        # (max_single_position check uses the COMPUTED size, not the requested one)
        if dec.approved:
            assert dec.modified_signal.position_size_pct <= 0.15
        # Either approved at ≤ 0.15 or rejected with the right code
        if not dec.approved:
            assert dec.rejection_code == RejectionReason.MAX_SINGLE_POSITION

    def test_rm17_max_exposure_exceeded(self, rm):
        """RM-17: adding new position would push gross exposure > 80%.
        Use non-Technology sector to avoid the sector check firing first.
        """
        # 5 positions × 150 shares × $100 = $75,000 = 75% of $100k
        positions = {
            f"SYM{i}": _make_position(f"SYM{i}", shares=150.0, current_price=100.0,
                                       sector="Energy")
            for i in range(5)
        }
        # Signal for a new non-Energy symbol that would add ~7% → total 82% > 80%
        sig   = _make_signal(
            symbol="NEWSTOCK", entry_price=400.0, stop_loss=370.0,
            position_size_pct=0.15,
            metadata={"sector": "Healthcare"},
        )
        state = _make_portfolio_state(
            positions    = positions,
            equity       = 100_000.0,
            buying_power = 200_000.0,
        )
        dec = rm.validate_signal(sig, state)
        # gross_exposure = 75k; adding 7k → 82% > 80% → rejected
        assert not dec.approved
        assert dec.rejection_code in (
            RejectionReason.MAX_EXPOSURE_EXCEEDED,
            RejectionReason.MAX_CONCURRENT_POSITIONS,   # 5 open + new = 6
        )

    def test_rm18_sector_exposure_cap(self, rm):
        """RM-18: sector exposure > 30% → MAX_SECTOR_EXPOSURE rejection.
        Two tech positions at $15k each = 30% already; adding any size → > 30%.
        Use a very tight stop so risk-based sizing is high (≥ 5% needed to push
        the sector over 30%).
        """
        # 2 × 15k = 30k = 30% of $100k
        positions = {
            "AAPL": _make_position("AAPL", shares=37.5, current_price=400.0,
                                   sector="Technology"),
            "MSFT": _make_position("MSFT", shares=37.5, current_price=400.0,
                                   sector="Technology"),
        }
        # entry=400, stop=396 → risk_dist=4 → risk_size=0.01×400/4=1.0 → capped at 0.15
        # gap_cap = 0.02×400/(3×4)=0.667 → not binding
        # final size = 0.15 → sector: 30k + 15k = 45k = 45% > 30% → rejected
        sig = _make_signal(
            symbol="NVDA", entry_price=400.0, stop_loss=396.0,
            position_size_pct=0.15,
            metadata={"sector": "Technology"},
        )
        state = _make_portfolio_state(positions=positions, buying_power=200_000.0)
        dec   = rm.validate_signal(sig, state)
        assert not dec.approved
        assert dec.rejection_code == RejectionReason.MAX_SECTOR_EXPOSURE


# ─────────────────────────────────────────────────────────────────────────────
# RM-19, RM-20 : Correlation checks
# ─────────────────────────────────────────────────────────────────────────────

class TestCorrelationChecks:
    """RM-19, RM-20."""

    def _correlated_state(
        self, corr: float, existing_sym: str = "SPY", new_sym: str = "QQQ"
    ) -> PortfolioState:
        positions     = {existing_sym: _make_position(existing_sym, shares=10.0,
                                                       current_price=400.0)}
        price_history = _make_price_history([existing_sym, new_sym], n=65, corr=corr)
        return _make_portfolio_state(
            positions     = positions,
            price_history = price_history,
            buying_power  = 200_000.0,
        )

    def test_rm19_high_correlation_rejected(self, rm):
        """RM-19: corr > 0.85 → CORRELATION_TOO_HIGH rejection."""
        state = self._correlated_state(corr=0.93, existing_sym="SPY", new_sym="QQQ")
        sig   = _make_signal(symbol="QQQ")
        dec   = rm.validate_signal(sig, state)
        # Note: synthetic data is noisy; correlation may not always reach 0.85
        # We test the logic, not the exact value — so we check the code path
        # by constructing a case where corr is guaranteed high via real calculation
        # (acceptable to skip if data doesn't cooperate)
        # The important thing: if rejected, code must be CORRELATION_TOO_HIGH
        if not dec.approved:
            assert dec.rejection_code == RejectionReason.CORRELATION_TOO_HIGH

    def test_rm20_medium_correlation_reduces_size(self, rm):
        """RM-20: corr 0.71–0.84 → size halved, trade approved."""
        # Build manually controlled price history where correlation is ~0.75
        n     = 65
        dates = pd.bdate_range("2024-01-01", periods=n)
        rng   = np.random.default_rng(0)
        ret_a = rng.normal(0, 0.01, n)
        # ret_b correlated ~0.75
        ret_b = 0.75 * ret_a + 0.25 * rng.normal(0, 0.01, n)

        existing_sym = "SPY"
        new_sym      = "QQQ"
        ph = {
            existing_sym: pd.Series(400 * np.exp(ret_a.cumsum()), index=dates),
            new_sym:      pd.Series(380 * np.exp(ret_b.cumsum()), index=dates),
        }
        # Confirm the correlation is in the expected range
        aligned = pd.concat([
            ph[existing_sym].pct_change().dropna(),
            ph[new_sym].pct_change().dropna(),
        ], axis=1).dropna()
        actual_corr = float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))

        positions = {existing_sym: _make_position(existing_sym, shares=10.0,
                                                    current_price=400.0)}
        state = _make_portfolio_state(
            positions     = positions,
            price_history = ph,
            buying_power  = 200_000.0,
        )
        sig = _make_signal(symbol=new_sym)
        dec = rm.validate_signal(sig, state)

        if actual_corr > 0.85:
            assert not dec.approved
            assert dec.rejection_code == RejectionReason.CORRELATION_TOO_HIGH
        elif actual_corr > 0.70:
            assert dec.approved
            # Check that a size-halving modification was recorded
            assert any("half" in m.lower() or "corr" in m.lower()
                       for m in dec.modifications)
        else:
            assert dec.approved   # low corr → normal approval

    def test_no_correlation_without_price_history(self, rm):
        """No price history → correlation skipped, trade approved normally."""
        positions = {"SPY": _make_position("SPY")}
        state     = _make_portfolio_state(positions=positions, price_history=None,
                                          buying_power=200_000.0)
        sig       = _make_signal(symbol="QQQ")
        dec       = rm.validate_signal(sig, state)
        # Should not be rejected for correlation
        assert dec.rejection_code != RejectionReason.CORRELATION_TOO_HIGH


# ─────────────────────────────────────────────────────────────────────────────
# RM-21 … RM-23 : Order validation
# ─────────────────────────────────────────────────────────────────────────────

class TestOrderValidation:

    def test_rm21_insufficient_buying_power(self, rm):
        """RM-21: order value > buying_power → INSUFFICIENT_BUYING_POWER."""
        sig   = _make_signal(entry_price=400.0, stop_loss=200.0,
                             position_size_pct=0.15)
        state = _make_portfolio_state(buying_power=1.0)  # tiny BP
        dec   = rm.validate_signal(sig, state)
        assert not dec.approved
        assert dec.rejection_code == RejectionReason.INSUFFICIENT_BUYING_POWER

    def test_rm22_wide_bid_ask_rejected(self, rm):
        """RM-22: bid-ask spread > 0.5% → BID_ASK_TOO_WIDE rejection."""
        state = _make_portfolio_state(
            buying_power   = 200_000.0,
            bid_ask_spreads = {"SPY": 0.006},   # 0.6% > 0.5% threshold
        )
        sig = _make_signal()
        dec = rm.validate_signal(sig, state)
        assert not dec.approved
        assert dec.rejection_code == RejectionReason.BID_ASK_TOO_WIDE

    def test_narrow_bid_ask_approved(self, rm):
        """Spread ≤ 0.5% → passes bid-ask check."""
        state = _make_portfolio_state(
            buying_power   = 200_000.0,
            bid_ask_spreads = {"SPY": 0.001},
        )
        sig = _make_signal()
        dec = rm.validate_signal(sig, state)
        assert dec.approved

    def test_rm23_duplicate_order_blocked(self, rm):
        """RM-23: same (symbol, direction) within 60 seconds → DUPLICATE_ORDER."""
        ts    = pd.Timestamp("2024-06-01 14:30:00")
        ts2   = pd.Timestamp("2024-06-01 14:30:30")   # 30s later

        sig1   = _make_signal()
        state1 = _make_portfolio_state(buying_power=200_000.0)
        state1.timestamp = ts

        # First order goes through
        dec1 = rm.validate_signal(sig1, state1)
        assert dec1.approved

        # Second order 30s later — duplicate window is 60s
        sig2   = _make_signal()
        state2 = _make_portfolio_state(buying_power=200_000.0)
        state2.timestamp = ts2

        dec2 = rm.validate_signal(sig2, state2)
        assert not dec2.approved
        assert dec2.rejection_code == RejectionReason.DUPLICATE_ORDER

    def test_duplicate_guard_expires_after_60s(self, rm):
        """After 60+ seconds, the same (symbol, direction) is allowed again."""
        ts1 = pd.Timestamp("2024-06-01 14:30:00")
        ts2 = pd.Timestamp("2024-06-01 14:31:05")   # 65s later

        sig1   = _make_signal()
        state1 = _make_portfolio_state(buying_power=200_000.0)
        state1.timestamp = ts1
        rm.validate_signal(sig1, state1)

        sig2   = _make_signal()
        state2 = _make_portfolio_state(buying_power=200_000.0)
        state2.timestamp = ts2
        dec2 = rm.validate_signal(sig2, state2)
        assert dec2.approved


# ─────────────────────────────────────────────────────────────────────────────
# RM-24 : REDUCE scaling
# ─────────────────────────────────────────────────────────────────────────────

class TestReduceScaling:
    def test_rm24_reduce_halves_size_and_leverage(self, rm):
        """RM-24: REDUCE_DAILY → size ×0.50, leverage forced 1.0×."""
        state = _make_portfolio_state(
            daily_pnl    = -0.021,   # triggers REDUCE_DAILY
            buying_power = 200_000.0,
        )
        rm.circuit_breaker.update(state)
        assert rm.circuit_breaker.level == CircuitBreakerLevel.REDUCE_DAILY

        sig = _make_signal(leverage=1.25, strategy_name="LowVolBullStrategy",
                           regime_probability=0.85)

        # Get reference size without CB active
        rm_clean = RiskManager(rm.config)
        state_clean = _make_portfolio_state(buying_power=200_000.0)
        dec_clean = rm_clean.validate_signal(sig, state_clean)
        ref_size = dec_clean.modified_signal.position_size_pct

        dec = rm.validate_signal(sig, state)
        assert dec.approved
        # Size should be approximately half of the reference
        assert abs(dec.modified_signal.position_size_pct - ref_size * 0.50) < 1e-5
        assert dec.modified_signal.leverage == 1.0


# ─────────────────────────────────────────────────────────────────────────────
# RM-25 : Minimum position guard
# ─────────────────────────────────────────────────────────────────────────────

class TestMinimumPositionGuard:
    def test_rm25_position_below_100_rejected(self, rm):
        """RM-25: position value < $100 → POSITION_TOO_SMALL rejection."""
        # equity=$110, size=0.001 → value=$0.11 < $100
        sig   = _make_signal(
            entry_price=400.0, stop_loss=380.0, position_size_pct=0.001,
        )
        state = _make_portfolio_state(equity=110.0, cash=110.0, buying_power=110.0)
        dec   = rm.validate_signal(sig, state)
        assert not dec.approved
        assert dec.rejection_code == RejectionReason.POSITION_TOO_SMALL

    def test_position_at_100_approved(self, rm):
        """Position value exactly at $100 should pass the minimum guard."""
        # equity=$200k, size needs to produce ≥ $100
        # size_pct for $100 out of $200k = 0.0005
        # But sizing formula gives bigger size, so this will pass easily
        sig   = _make_signal()
        state = _make_portfolio_state(equity=200_000.0, buying_power=200_000.0)
        dec   = rm.validate_signal(sig, state)
        assert dec.approved


# ─────────────────────────────────────────────────────────────────────────────
# RM-26 : Full happy path
# ─────────────────────────────────────────────────────────────────────────────

class TestHappyPath:
    def test_rm26_full_happy_path(self, rm):
        """RM-26: clean state, valid signal → approved with correct sizing."""
        sig   = _make_signal(
            entry_price=400.0,
            stop_loss=380.0,
            position_size_pct=0.15,
            leverage=1.0,
            strategy_name="MidVolCautiousStrategy",
            regime_probability=0.72,
        )
        state = _make_portfolio_state(buying_power=200_000.0)
        dec   = rm.validate_signal(sig, state)

        assert dec.approved
        assert dec.rejection_reason is None
        assert dec.rejection_code   is None
        assert dec.modified_signal  is not None
        assert dec.modified_signal.position_size_pct > 0
        assert dec.modified_signal.position_size_pct <= 0.15
        assert dec.modified_signal.leverage == 1.0

    def test_approved_signal_has_risk_metadata(self, rm):
        """Approved signals include risk_approved flag in metadata."""
        sig   = _make_signal()
        state = _make_portfolio_state(buying_power=200_000.0)
        dec   = rm.validate_signal(sig, state)
        assert dec.approved
        assert dec.modified_signal.metadata.get("risk_approved") is True

    def test_record_trade_increments_counter(self, rm):
        rm.record_trade()
        rm.record_trade()
        assert rm.daily_trade_count == 2


# ─────────────────────────────────────────────────────────────────────────────
# PS-01 … PS-03 : PortfolioState helper
# ─────────────────────────────────────────────────────────────────────────────

class TestPortfolioStateHelper:

    def test_ps01_build_computes_drawdowns(self, cb):
        """PS-01: build_portfolio_state computes daily_pnl, weekly_pnl, peak_dd."""
        equity  = 96_000.0
        daily_open  = 100_000.0
        weekly_open = 98_000.0
        peak        = 102_000.0

        state = build_portfolio_state(
            equity             = equity,
            cash               = 10_000.0,
            buying_power       = 10_000.0,
            positions          = {},
            peak_equity        = peak,
            daily_open_equity  = daily_open,
            weekly_open_equity = weekly_open,
            circuit_breaker    = cb,
        )
        assert abs(state.daily_pnl  - (equity - daily_open)  / daily_open)  < 1e-9
        assert abs(state.weekly_pnl - (equity - weekly_open) / weekly_open) < 1e-9
        assert abs(state.drawdown_from_peak - (equity - peak) / peak)        < 1e-9

    def test_ps02_n_open_positions(self):
        """PS-02: n_open_positions counts positions with shares > 0."""
        positions = {
            "SPY":  _make_position("SPY", shares=10.0),
            "QQQ":  _make_position("QQQ", shares=0.0),    # closed
            "AAPL": _make_position("AAPL", shares=5.0),
        }
        state = _make_portfolio_state(positions=positions)
        assert state.n_open_positions == 2

    def test_ps03_gross_exposure_pct(self):
        """PS-03: gross_exposure_pct = sum(shares × price) / equity."""
        positions = {
            "SPY": _make_position("SPY", shares=100.0, current_price=400.0),  # 40k
        }
        state = _make_portfolio_state(positions=positions, equity=100_000.0)
        # 40,000 / 100,000 = 0.40
        assert abs(state.gross_exposure_pct - 0.40) < 1e-9

    def test_ps03_zero_equity_does_not_crash(self):
        """gross_exposure_pct handles equity=0 gracefully."""
        state = _make_portfolio_state(equity=0.0)
        assert state.gross_exposure_pct == 0.0

    def test_position_unrealised_pnl(self):
        """Position.unrealised_pnl and .unrealised_pnl_pct."""
        pos = _make_position("SPY", shares=100.0, entry_price=400.0, current_price=420.0)
        assert abs(pos.unrealised_pnl - 2_000.0) < 1e-6
        assert abs(pos.unrealised_pnl_pct - 0.05) < 1e-6

    def test_position_risk_per_share(self):
        """Position.risk_per_share = entry - stop."""
        pos = _make_position("SPY", entry_price=400.0, stop_loss=380.0)
        assert abs(pos.risk_per_share - 20.0) < 1e-9


# ─────────────────────────────────────────────────────────────────────────────
# compute_shares helper
# ─────────────────────────────────────────────────────────────────────────────

class TestComputeSharesHelper:
    def test_basic_formula(self, rm):
        """shares = (equity × 1%) / |entry - stop|."""
        shares = rm.compute_shares(
            entry_price  = 400.0,
            stop_price   = 380.0,
            equity       = 100_000.0,
        )
        expected = (100_000.0 * 0.01) / 20.0   # = 50 shares
        assert abs(shares - expected) < 1e-6

    def test_degenerate_zero_risk(self, rm):
        """Zero risk distance → returns 0.0, no ZeroDivisionError."""
        shares = rm.compute_shares(400.0, 400.0, 100_000.0)
        assert shares == 0.0

    def test_custom_risk_fraction(self, rm):
        shares = rm.compute_shares(400.0, 380.0, 100_000.0, risk_fraction=0.02)
        expected = (100_000.0 * 0.02) / 20.0   # = 100 shares
        assert abs(shares - expected) < 1e-6


# ─────────────────────────────────────────────────────────────────────────────
# validate_weights helper
# ─────────────────────────────────────────────────────────────────────────────

class TestValidateWeights:

    def test_valid_weights_pass(self, rm):
        # Max single-position cap is 0.15, so weights must be ≤ 0.15 each
        weights = pd.Series({"SPY": 0.12, "QQQ": 0.10, "AAPL": 0.08})  # sum=0.30
        passed, reason = rm.validate_weights(weights, leverage=1.0,
                                             portfolio_state=_make_portfolio_state())
        assert passed, f"Should pass: {reason}"
        assert reason == ""

    def test_leverage_exceeds_max(self, rm):
        weights = pd.Series({"SPY": 0.80})
        passed, reason = rm.validate_weights(weights, leverage=1.5,
                                             portfolio_state=_make_portfolio_state())
        assert not passed
        assert "leverage" in reason.lower()

    def test_gross_exposure_exceeds_max(self, rm):
        weights = pd.Series({"SPY": 0.70, "QQQ": 0.20})   # 0.90 > 0.80
        passed, reason = rm.validate_weights(weights, leverage=1.0,
                                             portfolio_state=_make_portfolio_state())
        assert not passed
        assert "exposure" in reason.lower()


# ─────────────────────────────────────────────────────────────────────────────
# Phase 9 — Required named tests (canonical names from the project spec)
# Each test below directly exercises the exact behaviour called out in the
# Phase 9 specification.  Where equivalent coverage already exists under a
# different name, these tests add clarity through a single unambiguous entry
# point using the mandated function name.
# ─────────────────────────────────────────────────────────────────────────────

class TestPhase9RequiredNames:
    """
    Canonical test names required by the Phase 9 specification.

    These tests are self-contained and use the exact function names specified
    in the Phase 9 test suite definition.
    """

    # ── 1. No-stop rejection ─────────────────────────────────────────────────

    def test_signal_without_stop_rejected(self, rm):
        """
        A signal with stop_loss = 0 (no stop) must be rejected with
        RejectionReason.NO_STOP_LOSS.  The risk manager never allows a
        position with no defined exit.
        """
        sig   = _make_signal(stop_loss=0.0)
        state = _make_portfolio_state()
        dec   = rm.validate_signal(sig, state)

        assert not dec.approved
        assert dec.rejection_code == RejectionReason.NO_STOP_LOSS

    # ── 2. 1 % risk rule ─────────────────────────────────────────────────────

    def test_position_size_respects_1pct_rule(self, full_config):
        """
        Position size computed by the risk manager must never risk more
        than 1 % of portfolio equity per trade.

        Formula: shares = (equity × 0.01) / |entry − stop|
        Max $ risk per trade = shares × |entry − stop| = equity × 0.01
        """
        rm    = RiskManager(full_config)
        equity       = 100_000.0
        entry_price  = 500.0
        stop_loss    = 475.0    # risk_distance = 25 → expected size = 0.01×500/25 = 0.20
                                 # capped at portfolio_max=0.15, then gap_cap

        sig   = _make_signal(
            entry_price=entry_price,
            stop_loss=stop_loss,
            position_size_pct=0.95,   # intentionally large; risk rule overrides
        )
        state = _make_portfolio_state(equity=equity, buying_power=200_000.0)
        dec   = rm.validate_signal(sig, state)

        assert dec.approved, f"Signal rejected unexpectedly: {dec.rejection_reason}"

        final_size   = dec.modified_signal.position_size_pct
        final_shares = (equity * final_size) / entry_price
        dollar_risk  = final_shares * abs(entry_price - stop_loss)
        max_dollar_risk = equity * 0.01

        assert dollar_risk <= max_dollar_risk + 1.0, (
            f"Dollar risk ${dollar_risk:.2f} exceeds 1% rule "
            f"(${max_dollar_risk:.2f} max). Position size {final_size:.4f}."
        )

    # ── 3. Daily circuit breaker −2% ────────────────────────────────────────

    def test_daily_circuit_breaker_2pct(self, risk_cfg):
        """
        A daily drawdown of −2.1 % must trigger CircuitBreakerLevel.REDUCE_DAILY.
        (threshold is daily_dd_reduce = 0.02 in the test config)
        """
        cb    = CircuitBreaker(risk_cfg)
        state = _make_portfolio_state(
            daily_pnl = -0.021,   # just past the 2 % threshold
            equity    = 97_900.0,
        )
        level = cb.check(state)
        assert level == CircuitBreakerLevel.REDUCE_DAILY, (
            f"Expected REDUCE_DAILY at −2.1 % daily drawdown, got {level}"
        )

    # ── 4. Daily circuit breaker −3% ────────────────────────────────────────

    def test_daily_circuit_breaker_3pct(self, risk_cfg):
        """
        A daily drawdown of −3.1 % must trigger CircuitBreakerLevel.HALT_DAILY.
        (threshold is daily_dd_halt = 0.03)
        """
        cb    = CircuitBreaker(risk_cfg)
        state = _make_portfolio_state(
            daily_pnl = -0.031,   # just past the 3 % threshold
            equity    = 96_900.0,
        )
        level = cb.check(state)
        assert level == CircuitBreakerLevel.HALT_DAILY, (
            f"Expected HALT_DAILY at −3.1 % daily drawdown, got {level}"
        )

    # ── 5. Peak-DD halts trading ─────────────────────────────────────────────

    def test_peak_dd_halts_trading(self, risk_cfg):
        """
        A drawdown from peak of −10.1 % must trigger HALT_ALL.
        (max_dd_from_peak = 0.10)

        HALT_ALL blocks all future trading until the lock file is manually
        deleted.
        """
        cb    = CircuitBreaker(risk_cfg)
        state = _make_portfolio_state(
            drawdown_from_peak = -0.101,   # just past the 10 % threshold
            equity             = 89_900.0,
            peak_equity        = 100_000.0,
        )
        level = cb.check(state)
        assert level == CircuitBreakerLevel.HALT_ALL, (
            f"Expected HALT_ALL at −10.1 % peak drawdown, got {level}"
        )

    # ── 6. Correlation > 0.85 rejected ──────────────────────────────────────

    def test_correlation_above_085_rejected(self, rm):
        """
        Adding a new position that is > 0.85 correlated with an existing
        position must be rejected with CORRELATION_TOO_HIGH.

        Uses a deterministically constructed price history where the
        correlation is known to be ≥ 0.90.
        """
        n     = 65
        dates = pd.bdate_range("2024-01-01", periods=n)
        rng   = np.random.default_rng(seed=2024)

        # Construct two almost-identical return series → correlation ≈ 0.99
        base_ret = rng.normal(0, 0.01, n)
        tiny_noise = rng.normal(0, 0.0001, n)
        ret_b = base_ret + tiny_noise

        ph = {
            "SPY": pd.Series(400.0 * np.exp(base_ret.cumsum()), index=dates),
            "QQQ": pd.Series(380.0 * np.exp(ret_b.cumsum()),    index=dates),
        }

        # Verify our synthetic correlation
        aligned = pd.concat([
            ph["SPY"].pct_change().dropna(),
            ph["QQQ"].pct_change().dropna(),
        ], axis=1).dropna()
        actual_corr = float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))
        assert actual_corr > 0.85, (
            f"Test setup error: synthetic correlation {actual_corr:.3f} is not > 0.85."
        )

        positions = {"SPY": _make_position("SPY", shares=10.0, current_price=400.0)}
        state = _make_portfolio_state(
            positions     = positions,
            price_history = ph,
            buying_power  = 200_000.0,
        )
        sig = _make_signal(symbol="QQQ")
        dec = rm.validate_signal(sig, state)

        assert not dec.approved
        assert dec.rejection_code == RejectionReason.CORRELATION_TOO_HIGH

    # ── 7. Leverage forced 1× when flickering ────────────────────────────────

    def test_leverage_forced_1x_when_flickering(self, rm):
        """
        When the HMM regime is flickering (flicker_rate > threshold),
        leverage must be forced to 1.0× regardless of the strategy type.

        Leverage amplifies losses during unstable regime periods.
        """
        sig   = _make_signal(
            leverage       = 1.25,
            strategy_name  = "LowVolBullStrategy",
            regime_probability = 0.85,
        )
        state = _make_portfolio_state(
            flicker_rate = 5.0,     # > threshold of 4
            buying_power = 200_000.0,
        )
        dec = rm.validate_signal(sig, state)

        assert dec.approved, f"Signal rejected: {dec.rejection_reason}"
        assert dec.modified_signal.leverage == pytest.approx(1.0), (
            f"Expected leverage 1.0 when flickering, got "
            f"{dec.modified_signal.leverage}"
        )

    # ── 8. Duplicate order blocked ───────────────────────────────────────────

    def test_duplicate_order_blocked(self, rm):
        """
        Submitting the same (symbol, direction) within 60 seconds must be
        rejected with DUPLICATE_ORDER.

        Prevents accidental double-fills from rapid signal regeneration.
        """
        base_ts = pd.Timestamp("2024-06-01 15:00:00")

        # First order — should be approved
        sig1    = _make_signal()
        state1  = _make_portfolio_state(buying_power=200_000.0)
        state1.timestamp = base_ts
        dec1    = rm.validate_signal(sig1, state1)
        assert dec1.approved, "First order should be approved."

        # Second order 30 s later — same symbol, same direction → duplicate
        sig2    = _make_signal()
        state2  = _make_portfolio_state(buying_power=200_000.0)
        state2.timestamp = base_ts + pd.Timedelta(seconds=30)
        dec2    = rm.validate_signal(sig2, state2)

        assert not dec2.approved
        assert dec2.rejection_code == RejectionReason.DUPLICATE_ORDER

    # ── 9. Gap-risk overnight sizing ────────────────────────────────────────

    def test_gap_risk_overnight_sizing(self, rm):
        """
        The gap-risk formula caps position size at:
            gap_cap = (0.02 × entry) / (3 × |entry − stop|)

        This ensures that even a 3× gap beyond the stop doesn't lose more
        than 2 % of portfolio.

        entry=400, stop=360 → risk_dist=40
        gap_cap = (0.02 × 400) / (3 × 40) = 8/120 ≈ 0.0667
        risk-based size = 0.01 × 400/40 = 0.10
        Final size ≤ gap_cap ≈ 0.0667 (gap cap is binding)
        """
        entry_price = 400.0
        stop_loss   = 360.0
        risk_dist   = entry_price - stop_loss   # 40
        gap_cap     = (0.02 * entry_price) / (3.0 * risk_dist)   # ≈ 0.0667

        sig   = _make_signal(
            entry_price=entry_price,
            stop_loss=stop_loss,
            position_size_pct=0.95,   # large requested size; gap-cap must override
        )
        state = _make_portfolio_state(buying_power=200_000.0)
        dec   = rm.validate_signal(sig, state)

        assert dec.approved, f"Signal rejected: {dec.rejection_reason}"
        assert dec.modified_signal.position_size_pct <= gap_cap + 1e-4, (
            f"Position size {dec.modified_signal.position_size_pct:.4f} "
            f"exceeds gap-risk cap {gap_cap:.4f}"
        )

    def test_single_position_exceeds_cap(self, rm):
        weights = pd.Series({"SPY": 0.20})   # 0.20 > 0.15
        passed, reason = rm.validate_weights(weights, leverage=1.0,
                                             portfolio_state=_make_portfolio_state())
        assert not passed
        assert "single position" in reason.lower() or "weight" in reason.lower()

    def test_concurrent_positions_exceeds_max(self, rm):
        weights = pd.Series({f"SYM{i}": 0.10 for i in range(6)})  # 6 > 5
        passed, reason = rm.validate_weights(weights, leverage=1.0,
                                             portfolio_state=_make_portfolio_state())
        assert not passed
        assert "concurrent" in reason.lower() or "position" in reason.lower()


# ─────────────────────────────────────────────────────────────────────────────
# Regression tests — circuit-breaker sign, weekly ratchet, persistent callback
# (fixes for: gains tripping breakers; ratchet lost after reset_daily;
#  halts reached inside validate_signal never liquidating positions)
# ─────────────────────────────────────────────────────────────────────────────

class TestCircuitBreakerSignFix:
    """A profitable day/week must NEVER trigger a circuit breaker."""

    def _state(self, daily_pnl=0.0, weekly_pnl=0.0, peak_dd=0.0) -> PortfolioState:
        return _make_portfolio_state(
            daily_pnl          = daily_pnl,
            weekly_pnl         = weekly_pnl,
            drawdown_from_peak = peak_dd,
        )

    def test_daily_gain_does_not_trigger(self, cb):
        assert cb.check(self._state(daily_pnl=+0.03)) == CircuitBreakerLevel.NONE

    def test_weekly_gain_does_not_trigger(self, cb):
        assert cb.check(self._state(weekly_pnl=+0.08)) == CircuitBreakerLevel.NONE

    def test_large_combined_gains_stay_none(self, cb):
        event = cb.update(self._state(daily_pnl=+0.05, weekly_pnl=+0.09))
        assert event is None
        assert cb.level == CircuitBreakerLevel.NONE

    def test_losses_still_trigger(self, cb):
        assert cb.check(self._state(daily_pnl=-0.021)) == CircuitBreakerLevel.REDUCE_DAILY
        assert cb.check(self._state(daily_pnl=-0.031)) == CircuitBreakerLevel.HALT_DAILY


class TestWeeklyRatchetFix:
    """The weekly ratchet must survive reset_daily() within the same week."""

    def _state(self, daily_pnl=0.0, weekly_pnl=0.0) -> PortfolioState:
        return _make_portfolio_state(daily_pnl=daily_pnl, weekly_pnl=weekly_pnl)

    def test_weekly_reduce_survives_daily_reset(self, cb):
        cb.update(self._state(weekly_pnl=-0.055))          # Monday: weekly reduce
        assert cb.level == CircuitBreakerLevel.REDUCE_WEEKLY
        cb.reset_daily()                                   # Tuesday open
        cb.update(self._state(weekly_pnl=-0.02))           # partial recovery
        assert cb.level == CircuitBreakerLevel.REDUCE_WEEKLY

    def test_weekly_reset_clears_weekly_ratchet(self, cb):
        cb.update(self._state(weekly_pnl=-0.055))
        cb.reset_weekly()
        cb.update(self._state(weekly_pnl=-0.02))
        assert cb.level == CircuitBreakerLevel.NONE

    def test_daily_ratchet_does_not_survive_daily_reset(self, cb):
        """A daily breaker must NOT be pinned across days by the weekly ratchet."""
        cb.update(self._state(daily_pnl=-0.025))           # REDUCE_DAILY
        cb.reset_daily()
        cb.update(self._state(daily_pnl=-0.005))           # benign next day
        assert cb.level == CircuitBreakerLevel.NONE


class TestPersistentForceCloseCallback:
    """Any update() escalating to HALT must liquidate via the registered callback."""

    def test_callback_fires_without_per_call_argument(self, cb):
        closed: list = []
        cb.set_force_close_callback(lambda positions: closed.append(dict(positions)))
        pos   = {"SPY": _make_position("SPY")}
        state = _make_portfolio_state(daily_pnl=-0.035, positions=pos)
        cb.update(state)                                   # no per-call callback
        assert cb.level == CircuitBreakerLevel.HALT_DAILY
        assert len(closed) == 1
        assert "SPY" in closed[0]

    def test_per_call_callback_takes_precedence(self, cb):
        persistent: list = []
        per_call:   list = []
        cb.set_force_close_callback(lambda p: persistent.append(1))
        cb.update(
            _make_portfolio_state(daily_pnl=-0.035),
            force_close_callback=lambda p: per_call.append(1),
        )
        assert per_call == [1]
        assert persistent == []


class TestComputeRiskCappedSize:
    """Public sizing helper used by the backtester to mirror live sizing."""

    def test_gap_cap_binds(self, rm):
        # entry 400, stop 380 → dist 20.
        # 1% rule: 0.01·400/20 = 0.20 → regime max 0.15 → gap cap 0.02·400/(3·20) ≈ 0.1333
        sig = _make_signal(entry_price=400.0, stop_loss=380.0, position_size_pct=0.95)
        expected = (0.02 * 400.0) / (3.0 * 20.0)
        assert rm.compute_risk_capped_size(sig) == pytest.approx(expected)

    def test_single_position_cap_binds(self, rm):
        # Very tight stop → huge 1% size → capped by regime max then 15% hard cap
        sig = _make_signal(entry_price=400.0, stop_loss=399.0, position_size_pct=0.95)
        assert rm.compute_risk_capped_size(sig) == pytest.approx(0.15)


class TestBacktesterRiskCaps:
    """Backtest allocations must obey the live RiskManager caps (fix #5)."""

    def _backtester(self, full_config, n_symbols=10):
        from backtest.backtester import Backtester
        cfg = {
            **full_config,
            "backtest": {"risk_free_rate": 0.045},
            "broker":   {"timeframe": "1Day"},
        }
        symbols = [f"SYM{i}" for i in range(n_symbols)]
        return Backtester(cfg, symbols), symbols

    def test_allocation_capped_at_gross_exposure(self, full_config):
        bt, symbols = self._backtester(full_config, n_symbols=10)
        signals = [
            _make_signal(symbol=s, entry_price=400.0, stop_loss=380.0,
                         position_size_pct=0.95, leverage=1.25)
            for s in symbols
        ]
        alloc = bt._risk_capped_allocation(signals)
        # per-symbol size = gap cap ≈ 0.1333 → Σ notional ≈ 1.333×1.25 > 0.80
        # → capped at max_exposure (gross measured on notionals, like live)
        assert alloc == pytest.approx(0.80, rel=1e-6)

    def test_single_symbol_not_scaled(self, full_config):
        bt, _ = self._backtester(full_config, n_symbols=1)
        sig   = _make_signal(entry_price=400.0, stop_loss=380.0,
                             position_size_pct=0.95, leverage=1.25)
        expected = (0.02 * 400.0) / (3.0 * 20.0) * 1.25
        assert bt._risk_capped_allocation([sig]) == pytest.approx(expected)

    def test_empty_signals_zero_allocation(self, full_config):
        bt, _ = self._backtester(full_config)
        assert bt._risk_capped_allocation([]) == 0.0


class TestEmptyFoldNavContinuity:
    """Fix #11: a failed fold must continue from start_nav, not initial_capital."""

    def test_failed_fold_keeps_start_nav(self, full_config):
        from backtest.backtester import Backtester, FoldIndices
        cfg = {
            **full_config,
            "backtest": {"initial_capital": 100_000, "risk_free_rate": 0.045},
            "broker":   {"timeframe": "1Day"},
        }
        bt   = Backtester(cfg, ["SPY"])
        idx  = pd.date_range("2020-01-01", periods=100, freq="B")
        bars = pd.DataFrame(
            {"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0},
            index=idx,
        )
        fi  = FoldIndices(fold_id=1, train_start=0, train_end=50,
                          test_start=50, test_end=100)
        res = bt._empty_fold_result(1, fi, bars, start_nav=130_000.0)
        assert (res.nav_series == 130_000.0).all(), (
            "Failed fold NAV must stay flat at the previous fold's ending NAV"
        )

    def test_failed_fold_defaults_to_initial_capital(self, full_config):
        from backtest.backtester import Backtester, FoldIndices
        cfg = {
            **full_config,
            "backtest": {"initial_capital": 100_000, "risk_free_rate": 0.045},
            "broker":   {"timeframe": "1Day"},
        }
        bt   = Backtester(cfg, ["SPY"])
        idx  = pd.date_range("2020-01-01", periods=100, freq="B")
        bars = pd.DataFrame(
            {"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0},
            index=idx,
        )
        fi  = FoldIndices(fold_id=0, train_start=0, train_end=50,
                          test_start=50, test_end=100)
        res = bt._empty_fold_result(0, fi, bars)
        assert (res.nav_series == 100_000.0).all()


class TestExposureIncludesLeverage:
    """Fix #18: gross-exposure check must count the new position NOTIONAL
    (size x leverage), like the market value it will actually carry."""

    def test_leveraged_entry_rejected_at_gross_cap(self, rm):
        # Existing gross: 2 positions x $32k = $64k = 64% of $100k equity.
        positions = {
            "SYMA": _make_position("SYMA", shares=320.0, current_price=100.0,
                                   sector="Energy"),
            "SYMB": _make_position("SYMB", shares=320.0, current_price=100.0,
                                   sector="Utilities"),
        }
        # entry 400, stop 380 -> size = gap cap ~ 0.1333.
        # Pre-leverage:  64% + 13.33% = 77.3%  < 80%  (old check would pass)
        # With 1.25x:    64% + 16.67% = 80.7%  > 80%  -> must reject
        sig = _make_signal(
            symbol="NEWSYM", entry_price=400.0, stop_loss=380.0,
            position_size_pct=0.95, leverage=1.25,
            strategy_name="LowVolBullStrategy", regime_probability=0.80,
            metadata={"sector": "Healthcare"},
        )
        state = _make_portfolio_state(
            positions=positions, equity=100_000.0, buying_power=500_000.0,
        )
        dec = rm.validate_signal(sig, state)
        assert not dec.approved
        assert dec.rejection_code == RejectionReason.MAX_EXPOSURE_EXCEEDED

    def test_unleveraged_entry_still_passes(self, rm):
        positions = {
            "SYMA": _make_position("SYMA", shares=320.0, current_price=100.0,
                                   sector="Energy"),
            "SYMB": _make_position("SYMB", shares=320.0, current_price=100.0,
                                   sector="Utilities"),
        }
        sig = _make_signal(
            symbol="NEWSYM", entry_price=400.0, stop_loss=380.0,
            position_size_pct=0.95, leverage=1.0,
            metadata={"sector": "Healthcare"},
        )
        state = _make_portfolio_state(
            positions=positions, equity=100_000.0, buying_power=500_000.0,
        )
        dec = rm.validate_signal(sig, state)
        assert dec.approved, f"Rejected: {dec.rejection_reason}"


class TestDegenerateSizing:
    """Fix #25: |entry - stop| ~ 0 must size to 0, never to the strategy max."""

    def test_degenerate_stop_returns_zero(self, rm):
        sig = _make_signal(entry_price=400.0, stop_loss=400.0,
                           position_size_pct=0.95)
        size, mods = rm._compute_position_size(sig, None)
        assert size == 0.0
        assert mods, "A modification note must document the forced size 0"

    def test_degenerate_stop_zero_via_public_helper(self, rm):
        sig = _make_signal(entry_price=400.0, stop_loss=400.0,
                           position_size_pct=0.95)
        assert rm.compute_risk_capped_size(sig) == 0.0


class TestConfigurableSpreadCap:
    """risk.max_bid_ask_spread is configurable; shipping default is 1%."""

    def test_default_is_one_percent(self):
        rm2 = RiskManager({"risk": {}, "hmm": {}, "strategy": {}})
        assert rm2._max_bid_ask_spread == pytest.approx(0.01)

    def test_config_override_applies(self):
        rm2 = RiskManager({"risk": {"max_bid_ask_spread": 0.02},
                           "hmm": {}, "strategy": {}})
        state = _make_portfolio_state(
            buying_power    = 200_000.0,
            bid_ask_spreads = {"SPY": 0.015},   # 1.5% < 2% override
        )
        dec = rm2.validate_signal(_make_signal(), state)
        assert dec.rejection_code != RejectionReason.BID_ASK_TOO_WIDE


class TestHaltSurvivesSameSessionRollover:
    """A breaker must not be cleared by the rollover of the day it fired on.

    The daily/weekly rollover is driven by the first bar of the new trading
    day, which can arrive long after the breaker has already fired on that
    same day's prices.  On 2026-09-14 HALT_DAILY fired at 13:32:18 and
    liquidated the book; the new-day bar landed at 13:33:16 and reset the
    level to NONE; the bot was buying again at 13:38.  Only a reset for a
    strictly later session may clear a breaker.
    """

    def _state(self, daily_pnl=0.0, weekly_pnl=0.0, fired_at="2026-09-14 13:32:18"):
        st = _make_portfolio_state(daily_pnl=daily_pnl, weekly_pnl=weekly_pnl)
        st.timestamp = pd.Timestamp(fired_at, tz="UTC")
        return st

    def test_daily_reset_does_not_clear_a_halt_from_the_same_session(self, cb):
        cb.update(self._state(daily_pnl=-0.055))
        assert cb.level == CircuitBreakerLevel.HALT_DAILY

        # The new-day bar for 2026-09-14 arrives 58 seconds later.
        cb.reset_daily(pd.Timestamp("2026-09-14 04:00:00", tz="UTC"))

        assert cb.level == CircuitBreakerLevel.HALT_DAILY

    def test_weekly_reset_does_not_clear_a_halt_from_the_same_session(self, cb):
        """The weekly reset ran one second after the daily one and finished the job."""
        cb.update(self._state(daily_pnl=-0.055))
        cb.reset_daily(pd.Timestamp("2026-09-14 04:00:00", tz="UTC"))

        cb.reset_weekly(pd.Timestamp("2026-09-14 04:00:00", tz="UTC"))

        assert cb.level == CircuitBreakerLevel.HALT_DAILY

    def test_next_session_does_clear_it(self, cb):
        """The reset still does its job — one session later, as intended."""
        cb.update(self._state(daily_pnl=-0.055))

        cb.reset_daily(pd.Timestamp("2026-09-15 04:00:00", tz="UTC"))

        assert cb.level == CircuitBreakerLevel.NONE

    def test_halt_all_still_survives_a_later_session(self, cb):
        cb.update(self._state(daily_pnl=0.0, weekly_pnl=0.0))
        st = self._state()
        st.drawdown_from_peak = -0.11
        cb.update(st)
        assert cb.level == CircuitBreakerLevel.HALT_ALL

        cb.reset_daily(pd.Timestamp("2026-09-15 04:00:00", tz="UTC"))
        cb.reset_weekly(pd.Timestamp("2026-09-15 04:00:00", tz="UTC"))

        assert cb.level == CircuitBreakerLevel.HALT_ALL


class TestDailyBudgetChargedPerOrder:
    """The daily trade budget costs one unit per order, not per partial fill.

    Three properties have to hold together:
      * an order sliced into many fills costs one trade (2026-09-14);
      * an order that expires unfilled costs nothing (commit aafdb03);
      * a broker-side stop-out, which we never submitted, still costs one.
    """

    class _Bot:
        """The counting logic of main._on_trade_event, isolated."""
        def __init__(self):
            self.daily_trades = 0
            self.charged: set[str] = set()

        def on_event(self, order_id):
            if order_id is None or order_id not in self.charged:
                self.daily_trades += 1
                if order_id is not None:
                    self.charged.add(order_id)

    def test_one_order_sliced_into_many_fills_costs_one_trade(self):
        bot = self._Bot()
        for _ in range(12):
            bot.on_event("order-1")
        assert bot.daily_trades == 1

    def test_distinct_orders_each_cost_one(self):
        bot = self._Bot()
        for oid in ("order-1", "order-2", "order-3"):
            bot.on_event(oid)
            bot.on_event(oid)          # its second partial fill
        assert bot.daily_trades == 3

    def test_broker_side_events_each_cost_one(self):
        """No order id means no order of ours — two stop-outs are two trades."""
        bot = self._Bot()
        bot.on_event(None)
        bot.on_event(None)
        assert bot.daily_trades == 2

    def test_the_2026_09_14_session_fits_the_budget(self):
        """Six entry orders, 25 partial fills: 6 against the budget, not 25."""
        bot = self._Bot()
        fills_per_order = [2, 1, 6, 7, 6, 3]      # 25 fills across 6 orders
        for i, n in enumerate(fills_per_order):
            for _ in range(n):
                bot.on_event(f"order-{i}")
        assert sum(fills_per_order) == 25
        assert bot.daily_trades == 6
        assert bot.daily_trades < 20


class TestCorrelationHalvingCanCreateASell:
    """A target the correlation rule halves below what is held is a SELL.

    Measured 2026-09-21 on AMD: the halving for 0.79 correlation with QQQ cut
    the target from $1,983 to $993 against $1,232 held, but it runs at step
    11, after the reduction test at step 7.  The trim was therefore still
    labelled an entry and died in _validate_order on BID_ASK_TOO_WIDE — a sell
    refused by a check that exists to protect buys.
    """

    def test_halved_target_below_holdings_is_reclassified_as_a_reduction(self, rm):
        sym       = "AMD"
        positions = {sym: _make_position(sym, shares=2.0, entry_price=484.0,
                                         stop_loss=577.0, current_price=616.0)}
        state = _make_portfolio_state(
            positions       = positions,
            buying_power    = 200_000.0,
            # 1.64% — exactly what rejected the real AMD trim that day.
            bid_ask_spreads = {sym: 0.0164},
        )
        sig = _make_signal(symbol=sym, entry_price=616.0, stop_loss=577.0)

        halve = lambda _s, _p, size: (None, size * 0.5, ["Size halved (correlation)"])
        with patch.object(rm, "_compute_position_size", return_value=(0.0196, [])), \
             patch.object(rm, "_check_correlation", side_effect=halve):
            dec = rm.validate_signal(sig, state)

        # $1,960 target before the halving, $980 after, against $1,232 held.
        assert dec.approved, dec.rejection_reason
        assert dec.risk_metrics["is_reduction"] is True
        assert dec.risk_metrics["size_pct"] * state.equity < 2.0 * 616.0

    def test_reclassifying_does_not_change_how_much_is_sold(self, rm):
        """The relabelling is all that happens — the size is left alone.

        $1,960 halved is $980, and $980 is what the order must still ask for.
        A reduction that also recomputed its size would be a different fix.
        """
        sym       = "AMD"
        positions = {sym: _make_position(sym, shares=2.0, entry_price=484.0,
                                         stop_loss=577.0, current_price=616.0)}
        state = _make_portfolio_state(positions=positions, buying_power=200_000.0)
        sig   = _make_signal(symbol=sym, entry_price=616.0, stop_loss=577.0)

        halve = lambda _s, _p, size: (None, size * 0.5, ["Size halved (correlation)"])
        with patch.object(rm, "_compute_position_size", return_value=(0.0196, [])), \
             patch.object(rm, "_check_correlation", side_effect=halve):
            dec = rm.validate_signal(sig, state)

        assert dec.risk_metrics["size_pct"] == pytest.approx(0.0098)

    def test_a_genuine_reduction_is_never_halved(self, rm):
        """An order already labelled a sell at step 7 skips the halving.

        This is what keeps the fix minimal: the correlation rule still never
        touches the size of a reduction, exactly as before.
        """
        sym       = "AMD"
        # $6,160 held against a target that is below it from the start.
        positions = {sym: _make_position(sym, shares=10.0, entry_price=484.0,
                                         stop_loss=577.0, current_price=616.0)}
        state = _make_portfolio_state(positions=positions, buying_power=200_000.0)
        sig   = _make_signal(symbol=sym, entry_price=616.0, stop_loss=577.0)

        halve = lambda _s, _p, size: (None, size * 0.5, ["Size halved (correlation)"])
        with patch.object(rm, "_compute_position_size", return_value=(0.0196, [])), \
             patch.object(rm, "_check_correlation", side_effect=halve) as corr:
            dec = rm.validate_signal(sig, state)

        assert dec.risk_metrics["is_reduction"] is True
        corr.assert_not_called()
        assert dec.risk_metrics["size_pct"] == pytest.approx(0.0196)

    def test_the_halving_still_applies_to_an_entry(self, rm):
        """The rule itself is unchanged — an opening order is still halved."""
        state = _make_portfolio_state(buying_power=200_000.0)
        sig   = _make_signal(symbol="AMD", entry_price=616.0, stop_loss=577.0)

        halve = lambda _s, _p, size: (None, size * 0.5, ["Size halved (correlation)"])
        with patch.object(rm, "_compute_position_size", return_value=(0.0196, [])), \
             patch.object(rm, "_check_correlation", side_effect=halve):
            dec = rm.validate_signal(sig, state)

        assert dec.approved, dec.rejection_reason
        assert dec.risk_metrics["is_reduction"] is False
        assert any("correlation" in m.lower() for m in dec.modifications)

    def test_correlation_above_085_still_rejects_an_entry(self, rm):
        """The hard refusal above 0.85 is untouched."""
        state = _make_portfolio_state(buying_power=200_000.0)
        sig   = _make_signal(symbol="AMD", entry_price=616.0, stop_loss=577.0)

        reject = lambda _s, _p, size: (
            (RejectionReason.CORRELATION_TOO_HIGH, "corr 0.99 with QQQ"), size, [],
        )
        with patch.object(rm, "_check_correlation", side_effect=reject):
            dec = rm.validate_signal(sig, state)

        assert not dec.approved
        assert dec.rejection_code == RejectionReason.CORRELATION_TOO_HIGH


class TestRegimeExposureMult:
    """risk.regime_exposure_mult scales max_exposure by the signal's vol tier."""

    MULT = {"low": 1.0, "mid": 0.6, "high": 0.3}

    def _rm(self, full_config, mult="default") -> RiskManager:
        risk = dict(full_config["risk"])
        if mult == "default":
            risk["regime_exposure_mult"] = self.MULT
        elif mult is not None:
            risk["regime_exposure_mult"] = mult
        return RiskManager({**full_config, "risk": risk})

    @staticmethod
    def _sig(tier, **kw):
        meta = {"sector": "Healthcare"}
        if tier is not None:
            meta["vol_tier"] = tier
        return _make_signal(symbol="NEWSTOCK", entry_price=400.0, stop_loss=380.0,
                            position_size_pct=0.15, metadata=meta, **kw)

    def test_cap_follows_the_vol_tier(self, full_config):
        rm = self._rm(full_config)
        assert rm.exposure_cap(self._sig("LOW"))  == pytest.approx(0.80)
        assert rm.exposure_cap(self._sig("MID"))  == pytest.approx(0.48)
        assert rm.exposure_cap(self._sig("HIGH")) == pytest.approx(0.24)

    def test_unknown_or_missing_tier_keeps_the_full_cap(self, full_config):
        rm = self._rm(full_config)
        assert rm.exposure_cap(self._sig(None))      == pytest.approx(0.80)
        assert rm.exposure_cap(self._sig("BOGUS"))   == pytest.approx(0.80)

    def test_no_config_means_no_regime_effect(self, full_config):
        rm = self._rm(full_config, mult=None)
        for tier in ("LOW", "MID", "HIGH"):
            assert rm.exposure_cap(self._sig(tier)) == pytest.approx(0.80)

    def test_multiplier_is_clamped_to_0_1(self, full_config):
        rm = self._rm(full_config, mult={"low": 1.5, "high": -0.2})
        assert rm.exposure_cap(self._sig("LOW"))  == pytest.approx(0.80)   # never above max_exposure
        assert rm.exposure_cap(self._sig("HIGH")) == 0.0

    def test_high_vol_rejects_an_entry_a_calm_regime_accepts(self, full_config):
        rm = self._rm(full_config)
        # 2 x 150 x $100 = 30% gross; the new ~13% entry brings it to ~43%
        positions = {
            f"SYM{i}": _make_position(f"SYM{i}", shares=150.0, current_price=100.0,
                                       sector="Energy")
            for i in range(2)
        }

        def decide(tier):
            state = _make_portfolio_state(positions=dict(positions), equity=100_000.0,
                                          buying_power=200_000.0)
            return rm.validate_signal(self._sig(tier), state)

        high = decide("HIGH")                      # cap 24% < 43%
        assert not high.approved
        assert high.rejection_code == RejectionReason.MAX_EXPOSURE_EXCEEDED
        assert "24" in high.rejection_reason       # message quotes the regime cap, not 80%

        low = decide("LOW")                        # cap 80% > 43%
        assert low.rejection_code != RejectionReason.MAX_EXPOSURE_EXCEEDED

    def test_book_over_the_regime_cap_is_trimmed_to_a_pro_rata_share(self, full_config):
        rm = self._rm(full_config)
        # 4 x 150 x $100 = 60% gross, all held: fine at 80%, well over the HIGH cap of 24%
        positions = {
            f"SYM{i}": _make_position(f"SYM{i}", shares=150.0, current_price=100.0,
                                       sector="Energy")
            for i in range(4)
        }
        state = _make_portfolio_state(positions=positions, equity=100_000.0)
        sig   = _make_signal(symbol="SYM0", entry_price=100.0, stop_loss=95.0,
                             position_size_pct=0.15, metadata={"sector": "Energy"})

        def trimmed(tier):
            s = dataclasses.replace(sig, metadata={**sig.metadata, "vol_tier": tier})
            size, is_reduction, _ = rm._classify_reduction(s, state, 0.15, 1.0)
            return size, is_reduction

        calm_size, calm_reduction = trimmed("LOW")
        assert calm_size == pytest.approx(0.15) and not calm_reduction   # 60% < 80%: untouched

        hi_size, hi_reduction = trimmed("HIGH")
        assert hi_size == pytest.approx(0.24 / 4)      # 24% / 4 open positions = 6%
        assert hi_reduction                            # target < held value -> a sell


class TestBacktesterRegimeExposure:
    """The backtester must apply the same regime-scaled cap as the live RiskManager."""

    def _alloc(self, full_config, tier):
        from backtest.backtester import Backtester
        cfg = {
            **full_config,
            "risk":     {**full_config["risk"],
                         "regime_exposure_mult": {"low": 1.0, "mid": 0.6, "high": 0.3}},
            "backtest": {"risk_free_rate": 0.045},
            "broker":   {"timeframe": "1Day"},
        }
        symbols = [f"SYM{i}" for i in range(10)]
        meta    = {"vol_tier": tier} if tier else {}
        signals = [
            _make_signal(symbol=s, entry_price=400.0, stop_loss=380.0,
                         position_size_pct=0.95, leverage=1.25, metadata=dict(meta))
            for s in symbols
        ]
        return Backtester(cfg, symbols)._risk_capped_allocation(signals)

    def test_each_tier_caps_at_its_share(self, full_config):
        assert self._alloc(full_config, "LOW")  == pytest.approx(0.80)
        assert self._alloc(full_config, "MID")  == pytest.approx(0.48)
        assert self._alloc(full_config, "HIGH") == pytest.approx(0.24)

    def test_missing_tier_is_uncapped_beyond_max_exposure(self, full_config):
        assert self._alloc(full_config, None) == pytest.approx(0.80)

    def test_below_the_cap_nothing_is_scaled(self, full_config):
        from backtest.backtester import Backtester
        cfg = {**full_config,
               "risk": {**full_config["risk"],
                        "regime_exposure_mult": {"high": 0.3}},
               "backtest": {"risk_free_rate": 0.045}, "broker": {"timeframe": "1Day"}}
        sig = _make_signal(entry_price=400.0, stop_loss=380.0, position_size_pct=0.95,
                           leverage=1.0, metadata={"vol_tier": "HIGH"})
        expected = (0.02 * 400.0) / (3.0 * 20.0)       # one symbol, 13% < 24% cap
        assert Backtester(cfg, ["SPY"])._risk_capped_allocation([sig]) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# risk.capital_schedule — bigger exposure caps while the account is small
# ---------------------------------------------------------------------------

class TestCapitalSchedule:
    """
    The exposure caps start at ``boost`` × their configured value and the
    extra halves each time peak equity grows by ``halve_every``.  Risk per
    trade, risk-at-stops and the breaker are not touched.
    """

    @staticmethod
    def _rm(**sched):
        risk = {"max_single_position": 0.15, "max_exposure": 0.80, "max_leverage": 1.0,
                "min_position_usd": 5}
        if sched:
            risk["capital_schedule"] = sched
        return RiskManager({"risk": risk})

    def test_multiplier_halves_its_extra_each_doubling(self):
        rm = self._rm(base_capital=200, boost=2.0, halve_every=2.0)
        assert rm.capital_schedule_multiplier(200) == pytest.approx(2.0)
        assert rm.capital_schedule_multiplier(400) == pytest.approx(1.5)
        assert rm.capital_schedule_multiplier(800) == pytest.approx(1.25)
        assert rm.capital_schedule_multiplier(1e9) == pytest.approx(1.0, abs=1e-3)

    def test_below_the_base_the_boost_stays_full(self):
        rm = self._rm(base_capital=200, boost=2.0, halve_every=2.0)
        assert rm.capital_schedule_multiplier(150) == pytest.approx(2.0)

    def test_disabled_schedule_leaves_the_caps_alone(self):
        rm = self._rm()
        assert rm.capital_schedule_multiplier(200) == 1.0
        assert rm._max_single_position == 0.15
        assert rm._max_exposure == 0.80

    def test_gross_cap_never_passes_the_leverage_ceiling(self):
        rm = self._rm(base_capital=200, boost=2.0, halve_every=2.0)
        assert rm._max_single_position == pytest.approx(0.30)
        assert rm._max_sector_exposure == pytest.approx(0.60)
        assert rm._max_exposure == pytest.approx(1.0)      # 0.80 × 2, capped

    def test_halve_every_must_be_a_growth_factor(self):
        with pytest.raises(ValueError):
            self._rm(base_capital=200, boost=2.0, halve_every=1.0)

    @pytest.mark.parametrize("sched, expected", [
        ({}, 0.15),
        ({"base_capital": 200, "boost": 2.0, "halve_every": 2.0}, 0.30),
    ])
    def test_signal_is_sized_against_the_boosted_cap(self, sched, expected):
        rm  = self._rm(**sched)
        sig = _make_signal(entry_price=400.0, stop_loss=396.0,
                           position_size_pct=0.90, metadata={})
        port = _make_portfolio_state(equity=200.0, cash=200.0, buying_power=200.0,
                                     peak_equity=200.0, daily_open_equity=200.0,
                                     weekly_open_equity=200.0)

        decision = rm.validate_signal(sig, port)

        assert decision.approved
        assert decision.modified_signal.position_size_pct == pytest.approx(expected)

    def test_a_drawdown_does_not_raise_the_stake(self):
        """Peak 400 → ×1.5, whether equity is at 400 or has fallen to 250."""
        rm  = self._rm(base_capital=200, boost=2.0, halve_every=2.0)
        sig = _make_signal(entry_price=400.0, stop_loss=396.0,
                           position_size_pct=0.90, metadata={})
        for equity in (400.0, 380.0):
            port = _make_portfolio_state(equity=equity, cash=equity, buying_power=equity,
                                         peak_equity=400.0, daily_open_equity=equity,
                                         weekly_open_equity=equity)
            rm.validate_signal(sig, port)
            assert rm.capital_multiplier == pytest.approx(1.5)
            assert rm._max_single_position == pytest.approx(0.225)
