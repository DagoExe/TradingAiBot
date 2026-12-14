"""
core/trend_core.py
==================

``strategy.mode: trend_core`` — one trend rule in place of the regime pipeline.

The rule
--------
Hold ``holdings`` (symbol → share of NAV) while the ``signal_symbol``'s close
is above its ``sma_days``-day simple moving average, hold cash below it.  A
``band`` around the average adds hysteresis: the book goes in only on a close
above ``SMA × (1 + band)`` and out only on a close below ``SMA × (1 − band)``;
inside the band yesterday's state stands.  Without the band a market sitting
on its average flips in and out every few days (6.4 switches a year on SPY
1994-2026 at band 0, 1.5 at band 2 %).

Why it exists (study of 2026-12-14)
-----------------------------------
The regime bot's per-trade risk rules keep it about 20 % invested (beta 0.20
to SPY, alpha +1.2 %/yr on 2020-09 → 2026-09): it cannot get near buy & hold
however it is tuned, because the gap is exposure, not timing.  This rule stays
invested about 75 % of the time and steps aside in long declines.  On SPY with
a 2 % band, 1994-2026: 9.6 %/yr with a −23 % worst drawdown (buy & hold 10.5 %,
−55 %).  Held through SSO (2× daily SPY), 2006-2026 with the real fund:
13.6 %/yr, worst drawdown −41.9 %.  The leveraged version was the user's choice,
knowingly above the 30 % drawdown budget set in November.

What it does NOT do
-------------------
No HMM, no RiskManager sizing, no protective stops, no trailing: the average
IS the exit.  The decision is taken once per session on completed bars (the
close of N decides what is held from the session of N+1), like the rest of the
daily pipeline.  The pure functions here hold the rule; main.LiveTrader holds
the plumbing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd

UP   = "TREND_UP"     # invested
DOWN = "TREND_DOWN"   # in cash


@dataclass(frozen=True)
class TrendDecision:
    """The rule's verdict on one bar: state plus the numbers behind it."""

    invested: bool
    close:    float
    sma:      float
    upper:    float          # close above this → in
    lower:    float          # close below this → out
    asof:     pd.Timestamp   # the bar the decision was taken on

    @property
    def label(self) -> str:
        return UP if self.invested else DOWN


@dataclass(frozen=True)
class TrendCoreConfig:
    signal_symbol: str = "SPY"
    sma_days:      int = 200
    band:          float = 0.02
    holdings:      Dict[str, float] = field(default_factory=lambda: {"SSO": 1.0})
    # NAV share kept back as cash: a limit buy is priced 0.1 % over the mid and
    # the fractional quantity is rounded, so 100 % would be refused for want of
    # buying power the first time the price ticks up.
    cash_buffer:   float = 0.02

    @classmethod
    def from_config(cls, config: dict) -> "TrendCoreConfig":
        raw = ((config.get("strategy") or {}).get("trend_core") or {})
        holdings = raw.get("holdings", {"SSO": 1.0}) or {}
        cfg = cls(
            signal_symbol = str(raw.get("signal_symbol", "SPY")).upper(),
            sma_days      = int(raw.get("sma_days", 200)),
            band          = float(raw.get("band", 0.02)),
            holdings      = {str(s).upper(): float(w) for s, w in holdings.items()},
            cash_buffer   = float(raw.get("cash_buffer", 0.02)),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.sma_days < 2:
            raise ValueError(f"strategy.trend_core.sma_days must be ≥ 2, got {self.sma_days}")
        if not 0.0 <= self.band < 0.5:
            raise ValueError(f"strategy.trend_core.band must be in [0, 0.5), got {self.band}")
        if not 0.0 <= self.cash_buffer < 1.0:
            raise ValueError(
                f"strategy.trend_core.cash_buffer must be in [0, 1), got {self.cash_buffer}"
            )
        if not self.holdings:
            raise ValueError("strategy.trend_core.holdings is empty — nothing to hold")
        if any(w < 0 for w in self.holdings.values()):
            raise ValueError("strategy.trend_core.holdings weights must be ≥ 0")
        total = sum(self.holdings.values())
        if total > 1.0 + 1e-9:
            raise ValueError(
                f"strategy.trend_core.holdings weights sum to {total:.3f} — more than "
                "the whole NAV (this mode never borrows: leverage comes from the fund)"
            )

    @property
    def min_bars(self) -> int:
        """Completed bars needed before the rule may decide anything."""
        return self.sma_days + 1


def band_state(closes: pd.Series, sma_days: int, band: float) -> pd.Series:
    """
    1.0 (invested) / 0.0 (cash) on every bar of ``closes``, decided on that
    bar's close.  The single definition of the rule: the live loop reads its
    last value, tools/trend_core_backtest.py the whole series.

    Before the average exists the state is cash; inside the band the previous
    state stands, so where the walk starts matters only until the first close
    outside the band.
    """
    closes = pd.Series(closes, dtype=float)
    sma    = closes.rolling(sma_days).mean()
    state  = pd.Series(np.nan, index=closes.index)
    state[closes > sma * (1.0 + band)] = 1.0
    state[closes < sma * (1.0 - band)] = 0.0
    state[sma.isna()] = 0.0
    return state.ffill().fillna(0.0)


def decide(closes: pd.Series, cfg: TrendCoreConfig) -> Optional[TrendDecision]:
    """
    Run the band rule over ``closes`` (completed bars, oldest first) and
    return the state on the last bar, or None with too little history.
    """
    closes = pd.Series(closes, dtype=float).dropna()
    if len(closes) < cfg.min_bars:
        return None
    sma   = closes.rolling(cfg.sma_days).mean()
    upper = sma * (1.0 + cfg.band)
    lower = sma * (1.0 - cfg.band)
    invested = bool(band_state(closes, cfg.sma_days, cfg.band).iloc[-1] == 1.0)

    return TrendDecision(
        invested = invested,
        close    = float(closes.iloc[-1]),
        sma      = float(sma.iloc[-1]),
        upper    = float(upper.iloc[-1]),
        lower    = float(lower.iloc[-1]),
        asof     = pd.Timestamp(closes.index[-1]),
    )


def target_weights(
    decision: TrendDecision,
    cfg:      TrendCoreConfig,
    held:     Iterable[str] = (),
) -> Dict[str, float]:
    """
    Symbol → share of NAV to hold this session.

    Every symbol currently held but not in ``holdings`` gets 0, so switching
    the bot into this mode sells whatever the old strategy left behind, and
    the signal symbol itself is only held if ``holdings`` lists it.  The
    weights are scaled by ``1 − cash_buffer``.
    """
    scale = 1.0 - cfg.cash_buffer
    out: Dict[str, float] = {
        sym: (w * scale if decision.invested else 0.0)
        for sym, w in cfg.holdings.items()
    }
    for sym in held:
        out.setdefault(str(sym).upper(), 0.0)
    return out
