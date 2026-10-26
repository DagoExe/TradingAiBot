"""
backtest/regime_nulls.py
========================
Null regime sources: is the regime's TIMING worth anything, or only the
exposure it averages out to?

Two back-test-only values of ``hmm.regime_source``:

* ``constant`` — one regime on every bar (``hmm.constant_tier``: low / mid /
  high, default mid), posterior 1.0, never in transition.  The same symbols
  and the same sizing as the model, no regime at all.
* ``shuffled`` — the HMM is fitted exactly as for ``hmm`` and its own
  out-of-sample path for the fold is computed bar by bar as the simulation
  would; the RUNS of that path (maximal stretches in one strategy tier) are
  then put in a random order, seeded by ``hmm.shuffle_seed`` and the fold.
  Each bar keeps its whole record (state, posterior, transition, flicker),
  so the share of time in each tier, the run lengths (hence the mean regime
  duration) and the uncertainty mode are preserved; only WHEN each regime
  happens is lost.  A model with a timing edge beats most of these paths.

Neither source can trade: the shuffled path puts a run decided by later
prices on earlier bars.  That is the point of a null — the label a bar gets
is unrelated to that bar — and the reason the live loop refuses both.

The simulation replays either one through :class:`ReplayEngine`, which
returns the prepared record for the bar instead of reading features.

Also here: :func:`reference_exposure`, the two simple timing rules the model
is compared against (SPY above its SMA200, volatility targeting), as
exposure series computed only from bars up to the decision bar.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from core.hmm_engine import RegimeInfo, RegimeLabel, RegimeState, VolRegime

NULL_SOURCES = ("constant", "shuffled")
TIERS        = ("low", "mid", "high")


@dataclass(frozen=True)
class RegimeStep:
    """What the simulation reads off the regime engine on one bar."""

    state:        RegimeState
    flickering:   bool
    flicker_rate: float


class _NoFilter:
    """Stands in for the stability filter the simulation resets per fold."""

    def reset(self) -> None:
        return None


class ReplayEngine:
    """
    A regime engine that hands back prepared steps, one per OOS bar, in
    order of the bar's position in the fold.  ``None`` = no regime that bar
    (the model had no features or failed), which the simulation skips.
    """

    replays = True

    def __init__(self, steps: Sequence[Optional[RegimeStep]]) -> None:
        self._steps   = list(steps)
        self._current: Optional[RegimeStep] = None
        self._stability_filter = _NoFilter()
        self._last_log_alpha = None

    def __len__(self) -> int:
        return len(self._steps)

    def state_at(self, i: int, timestamp: Optional[pd.Timestamp] = None) -> Optional[RegimeState]:
        step = self._steps[i] if 0 <= i < len(self._steps) else None
        self._current = step
        if step is None:
            return None
        return dataclasses.replace(step.state, timestamp=timestamp)

    def is_flickering(self) -> bool:
        return bool(self._current.flickering) if self._current else False

    def get_regime_flicker_rate(self) -> float:
        return float(self._current.flicker_rate) if self._current else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# constant
# ─────────────────────────────────────────────────────────────────────────────

def constant_regime(tier: str = "mid") -> tuple[list[RegimeInfo], RegimeStep]:
    """
    Three regimes ranked by volatility (so the orchestrator maps them to the
    LOW / MID / HIGH strategies) and the one step that sits in ``tier``.
    """
    tier = str(tier or "mid").lower()
    if tier not in TIERS:
        raise ValueError(f"hmm.constant_tier must be one of {TIERS}, got {tier!r}")
    vols   = [VolRegime.LOW, VolRegime.MID, VolRegime.HIGH]
    labels = [RegimeLabel.BULL, RegimeLabel.NEUTRAL, RegimeLabel.BEAR]
    infos  = [
        RegimeInfo(
            regime_id=s, regime_name=labels[s], expected_return=0.0,
            expected_volatility=float(s + 1), vol_regime=vols[s],
            recommended_strategy_type=("FULL_EXPOSURE", "MODERATE", "DEFENSIVE")[s],
            max_leverage_allowed=(1.25, 1.0, 0.60)[s],
            max_position_size_pct=(0.15, 0.15, 0.10)[s],
            min_confidence_to_act=0.0,
        )
        for s in range(3)
    ]
    s     = TIERS.index(tier)
    probs = np.zeros(3)
    probs[s] = 1.0
    state = RegimeState(
        label=labels[s], state_id=s, probability=1.0, state_probabilities=probs,
        vol_regime=vols[s], timestamp=None, is_confirmed=True, consecutive_bars=999,
        in_transition=False, regime_info=infos[s],
    )
    return infos, RegimeStep(state=state, flickering=False, flicker_rate=0.0)


# ─────────────────────────────────────────────────────────────────────────────
# shuffled
# ─────────────────────────────────────────────────────────────────────────────

def regime_runs(keys: Sequence) -> list[tuple[int, int]]:
    """Maximal ``[start, end)`` stretches of equal consecutive ``keys``."""
    runs, start = [], 0
    for i in range(1, len(keys) + 1):
        if i == len(keys) or keys[i] != keys[start]:
            runs.append((start, i))
            start = i
    return runs


def permute_runs(keys: Sequence, rng: np.random.Generator) -> np.ndarray:
    """
    Positions of a block permutation of ``keys``: the runs, whole and in a
    random order.  ``keys[out]`` has the same values, the same run lengths
    (two equal runs that land side by side merge into one longer run) and the
    same share of each value as ``keys``.
    """
    runs  = regime_runs(keys)
    order = rng.permutation(len(runs))
    return np.concatenate([np.arange(*runs[k]) for k in order]) if runs else np.array([], int)


def shuffled_steps(
    steps:  Sequence[Optional[RegimeStep]],
    tiers:  Sequence[Optional[str]],
    seed:   int,
    fold:   int,
) -> list[Optional[RegimeStep]]:
    """
    ``steps`` with the runs of ``tiers`` permuted (bars without a regime
    stay where they are).  The generator is seeded with ``(seed, fold)``,
    so a seed gives the same paths every time and different folds differ.
    """
    rng   = np.random.default_rng([int(seed), int(fold)])
    keep  = [i for i, s in enumerate(steps) if s is not None]
    perm  = permute_runs([tiers[i] for i in keep], rng)
    out   = list(steps)
    for dst, src in zip(keep, (keep[j] for j in perm)):
        out[dst] = steps[src]
    return out


# ─────────────────────────────────────────────────────────────────────────────
# External reference rules
# ─────────────────────────────────────────────────────────────────────────────

def reference_exposure(
    close:      pd.DataFrame,
    rule:       str,
    primary:    str  = "SPY",
    cap:        float = 0.80,
    target_vol: float = 0.10,
    vol_window: int   = 20,
) -> pd.Series:
    """
    Exposure (fraction of NAV in the equal-weight universe) DECIDED on each
    bar's close, from closes up to and including that bar only.

    * ``sma200``     — ``cap`` while ``primary`` closes above its 200-day
      SMA, 0 otherwise (and 0 until the SMA exists).
    * ``vol_target`` — ``target_vol`` / realised ``vol_window``-day vol of
      the equal-weight universe (annualised), clipped to ``[0, cap]``.

    Shift by one bar before applying it to returns: the decision on bar t's
    close earns from bar t+1.
    """
    close = close.sort_index()
    if rule == "sma200":
        px  = close[primary]
        sma = px.rolling(200, min_periods=200).mean()
        return ((px > sma) & sma.notna()).astype(float) * cap
    if rule == "vol_target":
        ew  = close.pct_change().mean(axis=1)
        vol = ew.rolling(vol_window, min_periods=vol_window).std() * np.sqrt(252)
        return (target_vol / vol).clip(lower=0.0, upper=cap).fillna(0.0)
    raise ValueError(f"unknown reference rule {rule!r}")


def exposure_book_returns(
    close:    pd.DataFrame,
    exposure: pd.Series,
    slippage: float = 0.0005,
) -> pd.Series:
    """
    Daily returns of the equal-weight universe held at ``exposure`` (decided
    on the previous close, cash at 0), less ``slippage`` on the exposure
    traded each day.
    """
    close = close.sort_index()
    ew    = close.pct_change().mean(axis=1).fillna(0.0)
    held  = exposure.reindex(close.index).ffill().fillna(0.0).shift(1).fillna(0.0)
    cost  = held.diff().abs().fillna(held.abs()) * slippage
    return held * ew - cost
