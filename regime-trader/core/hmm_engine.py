"""
core/hmm_engine.py
==================
HMM volatility-regime detection engine.

DESIGN PRINCIPLE
----------------
The HMM is a VOLATILITY CLASSIFIER.  It detects whether the market is in a
calm, moderate, or turbulent environment.  It does NOT predict price direction.
The regime label is used by the strategy layer to set portfolio allocation.

CRITICAL IMPLEMENTATION NOTE — NO LOOK-AHEAD BIAS
--------------------------------------------------
``hmmlearn.GaussianHMM.predict()`` and ``decode()`` run the Viterbi algorithm
which processes the FULL sequence and revises past states using future data.
THIS MUST NEVER BE USED IN LIVE TRADING OR BACKTESTING.

Instead, this engine implements the FORWARD ALGORITHM (filtered inference):
  P(s_t | obs_{0:t})  — the filtered distribution uses ONLY data up to t.

See :meth:`HMMEngine.predict_regime_filtered` and
:meth:`HMMEngine._forward_pass` for the implementation.

LABEL ORDERING
--------------
Regimes are labelled by MEAN RETURN (ascending) for human readability:
  3 states → BEAR, NEUTRAL, BULL
  4 states → CRASH, BEAR, BULL, EUPHORIA
  5 states → CRASH, BEAR, NEUTRAL, BULL, EUPHORIA
  6 states → CRASH, STRONG_BEAR, WEAK_BEAR, WEAK_BULL, STRONG_BULL, EUPHORIA
  7 states → CRASH, STRONG_BEAR, WEAK_BEAR, NEUTRAL, WEAK_BULL, STRONG_BULL, EUPHORIA

The STRATEGY layer independently sorts by VOLATILITY for allocation decisions.
"""

from __future__ import annotations

from timeutils import utcnow

import copy
import datetime
import logging
import os
import pickle
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Enums & label mapping
# ─────────────────────────────────────────────────────────────────────────────

class RegimeLabel(str, Enum):
    """Human-readable regime labels, ordered by expected return (ascending)."""

    CRASH        = "CRASH"
    STRONG_BEAR  = "STRONG_BEAR"
    WEAK_BEAR    = "WEAK_BEAR"
    BEAR         = "BEAR"
    NEUTRAL      = "NEUTRAL"
    WEAK_BULL    = "WEAK_BULL"
    BULL         = "BULL"
    STRONG_BULL  = "STRONG_BULL"
    EUPHORIA     = "EUPHORIA"
    UNKNOWN      = "UNKNOWN"


# Mapping from n_states → ordered label list (low-return first)
_LABEL_TEMPLATES: dict[int, list[RegimeLabel]] = {
    3: [RegimeLabel.BEAR,  RegimeLabel.NEUTRAL,    RegimeLabel.BULL],
    4: [RegimeLabel.CRASH, RegimeLabel.BEAR,        RegimeLabel.BULL,       RegimeLabel.EUPHORIA],
    5: [RegimeLabel.CRASH, RegimeLabel.BEAR,        RegimeLabel.NEUTRAL,    RegimeLabel.BULL,
        RegimeLabel.EUPHORIA],
    6: [RegimeLabel.CRASH, RegimeLabel.STRONG_BEAR, RegimeLabel.WEAK_BEAR,  RegimeLabel.WEAK_BULL,
        RegimeLabel.STRONG_BULL, RegimeLabel.EUPHORIA],
    7: [RegimeLabel.CRASH, RegimeLabel.STRONG_BEAR, RegimeLabel.WEAK_BEAR,  RegimeLabel.NEUTRAL,
        RegimeLabel.WEAK_BULL,   RegimeLabel.STRONG_BULL, RegimeLabel.EUPHORIA],
}


# ─────────────────────────────────────────────────────────────────────────────
# VolRegime — used by the STRATEGY layer (sorted by volatility, not return)
# ─────────────────────────────────────────────────────────────────────────────

class VolRegime(str, Enum):
    """Volatility-tier assigned by the strategy layer from RegimeInfo."""

    LOW     = "LOW"
    MID     = "MID"
    HIGH    = "HIGH"
    UNKNOWN = "UNKNOWN"


# ─────────────────────────────────────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RegimeInfo:
    """
    Metadata about a single fitted HMM state.

    Attributes
    ----------
    regime_id              : Raw HMM state index (0 … n_states-1).
    regime_name            : Human-readable label (return-sorted).
    expected_return        : Mean log-return of the emission distribution.
    expected_volatility    : Std-dev of the return dimension (proxy for vol).
    vol_regime             : LOW / MID / HIGH assigned by volatility rank.
    recommended_strategy_type : e.g. "FULL_EXPOSURE", "MODERATE", "DEFENSIVE".
    max_leverage_allowed   : Maximum leverage the strategy should apply.
    max_position_size_pct  : Maximum single-position weight (0–1).
    min_confidence_to_act  : Minimum posterior probability to act at full size.
    emission_mean          : Full emission mean vector (n_features,).
    emission_cov           : Full emission covariance matrix (n_features, n_features).
    """

    regime_id:              int
    regime_name:            RegimeLabel
    expected_return:        float
    expected_volatility:    float
    vol_regime:             VolRegime
    recommended_strategy_type: str
    max_leverage_allowed:   float
    max_position_size_pct:  float
    min_confidence_to_act:  float
    emission_mean:          np.ndarray = field(repr=False, default_factory=lambda: np.array([]))
    emission_cov:           np.ndarray = field(repr=False, default_factory=lambda: np.array([]))


@dataclass
class RegimeState:
    """
    Snapshot of the current regime at a single bar.

    Attributes
    ----------
    label              : Human-readable regime label.
    state_id           : Raw HMM state index.
    probability        : P(state_id | obs_{0:t}) — filtered posterior.
    state_probabilities: Full posterior vector over all states.
    vol_regime         : Volatility tier (LOW / MID / HIGH).
    timestamp          : Bar timestamp (UTC).
    is_confirmed       : True if the regime has persisted ≥ stability_bars.
    consecutive_bars   : Number of consecutive bars in the confirmed regime.
    in_transition      : True if a new regime is accumulating but not yet confirmed.
    regime_info        : Full metadata for this state.
    """

    label:              RegimeLabel
    state_id:           int
    probability:        float
    state_probabilities: np.ndarray
    vol_regime:         VolRegime
    timestamp:          Optional[pd.Timestamp]
    is_confirmed:       bool
    consecutive_bars:   int
    in_transition:      bool = False
    regime_info:        Optional[RegimeInfo] = None


@dataclass
class HMMFitResult:
    """Artefacts from a single :meth:`HMMEngine.fit` call."""

    n_states:         int
    bic:              float
    log_likelihood:   float
    all_bic_scores:   dict[int, float]       # candidate → BIC
    state_sequence:   np.ndarray             # Viterbi sequence (training only, NOT for live)
    regime_labels:    list[RegimeLabel]      # index → label
    regime_infos:     list[RegimeInfo]
    training_start:   Optional[pd.Timestamp]
    training_end:     Optional[pd.Timestamp]
    n_features:       int
    feature_names:    list[str]
    training_date:    datetime.datetime = field(
        default_factory=utcnow
    )


@dataclass
class HMMModelMetadata:
    """Metadata saved alongside the pickled model for auditability."""

    n_regimes:     int
    bic:           float
    log_likelihood: float
    training_date: datetime.datetime
    feature_names: list[str]
    regime_labels: list[str]
    regime_infos:  list[RegimeInfo]
    n_samples:     int


# ─────────────────────────────────────────────────────────────────────────────
# Stability filter (internal)
# ─────────────────────────────────────────────────────────────────────────────

class _RegimeStabilityFilter:
    """
    Suppresses noise in the raw HMM state sequence.

    A regime change is only CONFIRMED after the new state persists for
    at least ``stability_bars`` consecutive bars.  Flicker detection
    monitors how many confirmed changes occur in a rolling window.

    Parameters
    ----------
    stability_bars    : int  Bars the new regime must persist.
    flicker_window    : int  Rolling window for flicker-rate counting.
    flicker_threshold : int  Max allowed confirmed changes in the window.
    """

    def __init__(
        self,
        stability_bars: int = 3,
        flicker_window: int = 20,
        flicker_threshold: int = 4,
    ) -> None:
        self.stability_bars    = stability_bars
        self.flicker_window    = flicker_window
        self.flicker_threshold = flicker_threshold

        self._confirmed_regime:  Optional[int] = None
        self._candidate_regime:  Optional[int] = None
        self._candidate_count:   int = 0
        self._consecutive_bars:  int = 0
        self._bar_index:         int = 0
        self._change_bar_indices: list[int] = []   # bar indices of confirmed changes
        self._just_confirmed_change: bool = False  # True only right after a confirm

    # ── Public ────────────────────────────────────────────────────────────────

    def update(
        self, raw_state: int
    ) -> tuple[int, bool, bool]:
        """
        Ingest one raw HMM state observation.

        Parameters
        ----------
        raw_state : int   Most-probable state from the forward algorithm.

        Returns
        -------
        tuple[int, bool, bool]
            (confirmed_state, just_confirmed_change, in_transition)
        """
        self._bar_index += 1
        self._just_confirmed_change = False

        # ── First observation ────────────────────────────────────────────────
        if self._confirmed_regime is None:
            self._confirmed_regime = raw_state
            self._candidate_regime = raw_state
            self._candidate_count  = self.stability_bars   # immediately confirmed
            self._consecutive_bars = 1
            return self._confirmed_regime, False, False

        # ── Same as confirmed regime ─────────────────────────────────────────
        if raw_state == self._confirmed_regime:
            self._candidate_regime = raw_state
            self._candidate_count  = self.stability_bars
            self._consecutive_bars += 1
            return self._confirmed_regime, False, False

        # ── Different from confirmed regime ──────────────────────────────────
        if raw_state == self._candidate_regime:
            self._candidate_count += 1
        else:
            # New candidate
            self._candidate_regime = raw_state
            self._candidate_count  = 1

        if self._candidate_count >= self.stability_bars:
            # ── Regime change confirmed ──────────────────────────────────────
            self._confirmed_regime = self._candidate_regime
            self._consecutive_bars = self._candidate_count
            self._change_bar_indices.append(self._bar_index)
            self._just_confirmed_change = True
            # DEBUG: live mode re-runs the filter over the full history every
            # bar, so per-change WARNINGs would flood the log. The current-bar
            # regime change is logged at INFO by the caller (main).
            logger.debug(
                "Regime change CONFIRMED: state=%d  consecutive=%d  bar=%d",
                self._confirmed_regime, self._consecutive_bars, self._bar_index,
            )
            return self._confirmed_regime, True, False

        # ── Pending / in transition ──────────────────────────────────────────
        return self._confirmed_regime, False, True

    @property
    def confirmed_regime(self) -> Optional[int]:
        return self._confirmed_regime

    @property
    def consecutive_bars(self) -> int:
        return self._consecutive_bars

    @property
    def just_confirmed_change(self) -> bool:
        """True only if the most recent update() confirmed a regime change."""
        return self._just_confirmed_change

    def get_flicker_rate(self) -> int:
        """Number of confirmed regime changes in the last ``flicker_window`` bars."""
        cutoff = self._bar_index - self.flicker_window
        return sum(1 for b in self._change_bar_indices if b >= cutoff)

    def is_flickering(self) -> bool:
        return self.get_flicker_rate() > self.flicker_threshold

    def reset(self) -> None:
        """Reset to initial state (for walk-forward backtester folds)."""
        self._confirmed_regime  = None
        self._candidate_regime  = None
        self._candidate_count   = 0
        self._consecutive_bars  = 0
        self._bar_index         = 0
        self._change_bar_indices.clear()
        self._just_confirmed_change = False


# ─────────────────────────────────────────────────────────────────────────────
# HMM Engine
# ─────────────────────────────────────────────────────────────────────────────

class HMMEngine:
    """
    Volatility-regime detection engine built on ``hmmlearn.GaussianHMM``.

    Usage (backtesting / live training)
    ------------------------------------
    >>> engine = HMMEngine(config["hmm"])
    >>> fit_result = engine.fit(feature_df)          # train
    >>> states = engine.predict_regime_filtered(feature_df)  # forward algo
    >>> current = states[-1]                         # latest regime

    Parameters
    ----------
    config : dict
        Sub-section ``hmm`` from ``settings.yaml``::

            n_candidates: [3, 4, 5, 6, 7]
            n_init: 10
            covariance_type: full
            min_train_bars: 252
            stability_bars: 3
            flicker_window: 20
            flicker_threshold: 4
            min_confidence: 0.55
    """

    def __init__(self, config: dict) -> None:
        self.config = config

        self._n_candidates:     list[int] = config.get("n_candidates", [3, 4, 5, 6, 7])
        self._n_init:           int       = config.get("n_init", 10)
        self._cov_type:         str       = config.get("covariance_type", "full")
        self._min_train_bars:   int       = config.get("min_train_bars", 252)
        self._min_confidence:   float     = config.get("min_confidence", 0.55)

        self._model             = None          # fitted GaussianHMM
        self._fit_result:       Optional[HMMFitResult]        = None
        self._metadata:         Optional[HMMModelMetadata]    = None
        self._stability_filter  = _RegimeStabilityFilter(
            stability_bars    = config.get("stability_bars",    3),
            flicker_window    = config.get("flicker_window",   20),
            flicker_threshold = config.get("flicker_threshold", 4),
        )
        # Forward-algorithm cache for incremental live updates
        self._last_log_alpha:   Optional[np.ndarray] = None   # shape (n_states,)

    # ─────────────────────────────────────────────────────────────────────────
    # Training
    # ─────────────────────────────────────────────────────────────────────────

    def fit(
        self,
        features: pd.DataFrame,
        feature_names: Optional[list[str]] = None,
    ) -> HMMFitResult:
        """
        Fit a ``GaussianHMM`` on ``features``, selecting ``n_states`` via BIC.

        Steps
        -----
        1. Validate minimum bar count.
        2. For each candidate in ``n_candidates``, fit ``n_init`` random
           initialisations and keep the best log-likelihood per candidate.
        3. Compute BIC for each candidate; select the lowest.
        4. Label states by mean return (ascending).
        5. Assign ``VolRegime`` tiers by volatility rank.
        6. Reset stability filter.

        Parameters
        ----------
        features      : pd.DataFrame
            Standardised features, NaN rows already dropped.  Rows = bars,
            columns = feature dimensions.
        feature_names : list[str], optional

        Returns
        -------
        HMMFitResult

        Raises
        ------
        ValueError   If ``features`` has fewer rows than ``min_train_bars``.
        RuntimeError If every candidate model fails to converge.
        """
        from hmmlearn.hmm import GaussianHMM  # lazy import

        n_samples, n_features = features.shape
        X = features.values.astype(np.float64)

        if n_samples < self._min_train_bars:
            raise ValueError(
                f"Need ≥ {self._min_train_bars} bars; got {n_samples}."
            )

        logger.info(
            "HMMEngine.fit: %d bars × %d features, candidates=%s",
            n_samples, n_features, self._n_candidates,
        )

        best_model    = None
        best_bic      = np.inf
        best_n        = self._n_candidates[0]
        all_bic: dict[int, float] = {}

        for n in self._n_candidates:
            bic, model = self._select_best_model(X, n)
            all_bic[n] = bic
            logger.info("  n_states=%d  BIC=%.2f", n, bic)
            if bic < best_bic:
                best_bic   = bic
                best_model = model
                best_n     = n

        if best_model is None:
            raise RuntimeError("All candidate HMM models failed to converge.")

        logger.info(
            "Selected n_states=%d  BIC=%.2f  log-likelihood=%.2f",
            best_n, best_bic, best_model.score(X),
        )

        self._model = best_model

        # Compute Viterbi sequence (training data only — for diagnostics)
        _, viterbi_seq = best_model.decode(X, algorithm="viterbi")

        # Label states and build RegimeInfo objects
        regime_labels, regime_infos = self._label_states(best_model, n_features)

        # Build fit result
        train_idx  = features.index
        self._fit_result = HMMFitResult(
            n_states       = best_n,
            bic            = best_bic,
            log_likelihood = float(best_model.score(X)),
            all_bic_scores = all_bic,
            state_sequence = viterbi_seq,
            regime_labels  = regime_labels,
            regime_infos   = regime_infos,
            training_start = train_idx[0]  if len(train_idx) else None,
            training_end   = train_idx[-1] if len(train_idx) else None,
            n_features     = n_features,
            feature_names  = feature_names or list(features.columns),
        )

        self._metadata = HMMModelMetadata(
            n_regimes      = best_n,
            bic            = best_bic,
            log_likelihood = float(best_model.score(X)),
            training_date  = utcnow(),
            feature_names  = feature_names or list(features.columns),
            regime_labels  = [r.value for r in regime_labels],
            regime_infos   = regime_infos,
            n_samples      = n_samples,
        )

        # Reset stability filter for fresh inference
        self._stability_filter.reset()
        self._last_log_alpha = None

        return self._fit_result

    # ─────────────────────────────────────────────────────────────────────────
    # Inference — FORWARD ALGORITHM (no look-ahead bias)
    # ─────────────────────────────────────────────────────────────────────────

    def predict_regime_filtered(
        self,
        features: pd.DataFrame,
        reset_filter: bool = False,
    ) -> list[RegimeState]:
        """
        Decode the most likely state at each bar using the FORWARD algorithm.

        P(s_t | obs_{0:t}) — strictly causal; no future data used.

        DO NOT use ``hmmlearn.predict()`` or ``decode()``; both run the
        Viterbi algorithm which leaks future information into past states.

        Parameters
        ----------
        features     : pd.DataFrame
            Feature matrix (rows = bars, latest last).  NaN rows must be
            removed before calling.
        reset_filter : bool
            If True, reset the stability filter before processing.
            Use True for each new walk-forward fold.

        Returns
        -------
        list[RegimeState]
            One :class:`RegimeState` per row, ordered oldest → newest.

        Raises
        ------
        RuntimeError   If called before :meth:`fit`.
        """
        self._ensure_fitted()

        if reset_filter:
            self._stability_filter.reset()
            self._last_log_alpha = None

        X = features.values.astype(np.float64)
        filtered_probs = self._forward_pass(X)   # shape (T, n_states)

        results: list[RegimeState] = []
        timestamps = features.index.tolist()

        for t, (row_probs, ts) in enumerate(zip(filtered_probs, timestamps)):
            raw_state = int(np.argmax(row_probs))
            max_prob  = float(row_probs[raw_state])

            confirmed_state, just_confirmed, in_transition = \
                self._stability_filter.update(raw_state)

            # Use confirmed state for the output
            effective_state = confirmed_state if confirmed_state is not None else raw_state
            eff_prob        = float(row_probs[effective_state])

            ri    = self._fit_result.regime_infos[effective_state]
            label = ri.regime_name

            if max_prob < self._min_confidence:
                label = RegimeLabel.UNKNOWN

            if just_confirmed:
                logger.debug(
                    "Regime CONFIRMED at bar %d (%s): %s  p=%.3f",
                    t, ts, label.value, eff_prob,
                )
            elif in_transition:
                logger.debug(
                    "Regime TRANSITION at bar %d: candidate=%d  p=%.3f",
                    t, raw_state, max_prob,
                )

            state = RegimeState(
                label              = label,
                state_id           = effective_state,
                probability        = eff_prob,
                state_probabilities= row_probs.copy(),
                vol_regime         = ri.vol_regime,
                timestamp          = pd.Timestamp(ts),
                is_confirmed       = just_confirmed or (
                    not in_transition and self._stability_filter.consecutive_bars
                    >= self.config.get("stability_bars", 3)
                ),
                consecutive_bars   = self._stability_filter.consecutive_bars,
                in_transition      = in_transition,
                regime_info        = ri,
            )
            results.append(state)

        return results

    def current_regime(self, features: pd.DataFrame) -> RegimeState:
        """
        Convenience wrapper — return only the last :class:`RegimeState` after
        running the forward algorithm on the full ``features`` window.

        Parameters
        ----------
        features : pd.DataFrame   Rolling window (NaN rows removed).

        Returns
        -------
        RegimeState   The regime at the most recent bar.
        """
        states = self.predict_regime_filtered(features)
        return states[-1]

    def update_regime_online(
        self,
        new_obs: np.ndarray,
        timestamp: Optional[pd.Timestamp] = None,
    ) -> RegimeState:
        """
        Incrementally update the filtered distribution with ONE new observation,
        using the cached ``_last_log_alpha`` from the previous bar.

        This is the hot path for live trading: O(n_states²) per bar.

        Parameters
        ----------
        new_obs   : np.ndarray   Shape (n_features,).
        timestamp : pd.Timestamp, optional

        Returns
        -------
        RegimeState
        """
        self._ensure_fitted()
        n_states = self._model.n_components

        if self._last_log_alpha is None:
            # Cold start — initialise from start probabilities
            log_emit          = self._log_emission_prob(new_obs)
            log_alpha         = np.log(self._model.startprob_ + 1e-300) + log_emit
        else:
            log_transmat = np.log(self._model.transmat_ + 1e-300)
            log_emit     = self._log_emission_prob(new_obs)
            log_alpha    = np.array([
                logsumexp(self._last_log_alpha + log_transmat[:, j]) + log_emit[j]
                for j in range(n_states)
            ])

        # Normalise
        log_alpha -= logsumexp(log_alpha)
        self._last_log_alpha = log_alpha

        row_probs   = np.exp(log_alpha)
        raw_state   = int(np.argmax(row_probs))

        confirmed_state, just_confirmed, in_transition = \
            self._stability_filter.update(raw_state)

        effective_state = confirmed_state if confirmed_state is not None else raw_state
        eff_prob        = float(row_probs[effective_state])

        ri    = self._fit_result.regime_infos[effective_state]
        label = ri.regime_name if eff_prob >= self._min_confidence else RegimeLabel.UNKNOWN

        return RegimeState(
            label              = label,
            state_id           = effective_state,
            probability        = eff_prob,
            state_probabilities= row_probs.copy(),
            vol_regime         = ri.vol_regime,
            timestamp          = timestamp,
            is_confirmed       = just_confirmed or (
                not in_transition and
                self._stability_filter.consecutive_bars >= self.config.get("stability_bars", 3)
            ),
            consecutive_bars   = self._stability_filter.consecutive_bars,
            in_transition      = in_transition,
            regime_info        = ri,
        )

    def predict_regime_proba(
        self, features: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Return the full filtered posterior probability matrix.

        Parameters
        ----------
        features : pd.DataFrame   Feature matrix (NaN rows removed).

        Returns
        -------
        pd.DataFrame
            Shape (T, n_states); column names are ``RegimeLabel`` values.
        """
        self._ensure_fitted()
        X          = features.values.astype(np.float64)
        probs      = self._forward_pass(X)   # (T, n_states)
        col_names  = [ri.regime_name.value for ri in self._fit_result.regime_infos]
        return pd.DataFrame(probs, index=features.index, columns=col_names)

    # ─────────────────────────────────────────────────────────────────────────
    # Stability & flicker accessors
    # ─────────────────────────────────────────────────────────────────────────

    def get_regime_stability(self) -> int:
        """
        Return the number of consecutive bars the *confirmed* regime has
        been active.

        Returns
        -------
        int
        """
        return self._stability_filter.consecutive_bars

    def get_transition_matrix(self) -> pd.DataFrame:
        """
        Return the learned HMM transition matrix as a DataFrame.

        Rows = source state; columns = destination state.
        Column/row names are ``RegimeLabel`` values.

        Returns
        -------
        pd.DataFrame   Shape (n_states, n_states).
        """
        self._ensure_fitted()
        labels = [ri.regime_name.value for ri in self._fit_result.regime_infos]
        return pd.DataFrame(
            self._model.transmat_,
            index=labels,
            columns=labels,
        )

    def detect_regime_change(self) -> bool:
        """
        Return ``True`` only if the *most recent* :meth:`update_regime_online`
        or :meth:`predict_regime_filtered` call produced a freshly confirmed
        regime change (i.e. the last processed bar completed the
        ``stability_bars`` confirmation of a NEW regime).

        This wraps the stability-filter state; it is meaningful only
        immediately after an update call.  For the rolling count of recent
        changes use :meth:`get_regime_flicker_rate` instead.
        """
        return self._stability_filter.just_confirmed_change

    def get_regime_flicker_rate(self) -> int:
        """
        Return the number of confirmed regime changes in the last
        ``flicker_window`` bars.

        Returns
        -------
        int
        """
        return self._stability_filter.get_flicker_rate()

    def is_flickering(self) -> bool:
        """
        Return ``True`` if the flicker rate exceeds ``flicker_threshold``.

        Returns
        -------
        bool
        """
        return self._stability_filter.is_flickering()

    # ─────────────────────────────────────────────────────────────────────────
    # Persistence
    # ─────────────────────────────────────────────────────────────────────────

    def save_model(self, path: str) -> None:
        """
        Serialise the fitted model and metadata to ``path``.

        Creates two files:
        * ``<path>.pkl``  — pickled ``GaussianHMM`` + filter state
        * ``<path>.meta`` — pickled ``HMMModelMetadata``

        Parameters
        ----------
        path : str   Base path (without extension).
        """
        self._ensure_fitted()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

        payload = {
            "model":          self._model,
            "fit_result":     self._fit_result,
            "stability_filter": copy.deepcopy(self._stability_filter),
            "last_log_alpha": self._last_log_alpha,
        }
        with open(f"{path}.pkl", "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

        with open(f"{path}.meta", "wb") as f:
            pickle.dump(self._metadata, f, protocol=pickle.HIGHEST_PROTOCOL)

        logger.info("Model saved to %s.pkl  (n_states=%d, BIC=%.2f)",
                    path, self._fit_result.n_states, self._fit_result.bic)

    def load_model(self, path: str) -> HMMFitResult:
        """
        Load a previously saved model from ``path``.

        Parameters
        ----------
        path : str   Base path (without extension).

        Returns
        -------
        HMMFitResult

        Raises
        ------
        FileNotFoundError   If ``<path>.pkl`` does not exist.
        """
        pkl_path = f"{path}.pkl"
        if not os.path.exists(pkl_path):
            raise FileNotFoundError(f"Model file not found: {pkl_path}")

        with open(pkl_path, "rb") as f:
            payload = pickle.load(f)

        self._model          = payload["model"]
        self._fit_result     = payload["fit_result"]
        self._stability_filter = payload["stability_filter"]
        self._last_log_alpha = payload.get("last_log_alpha")

        meta_path = f"{path}.meta"
        if os.path.exists(meta_path):
            with open(meta_path, "rb") as f:
                self._metadata = pickle.load(f)

        logger.info(
            "Model loaded from %s  (n_states=%d, trained=%s)",
            pkl_path,
            self._fit_result.n_states,
            self._metadata.training_date if self._metadata else "unknown",
        )
        return self._fit_result

    # ─────────────────────────────────────────────────────────────────────────
    # Private — model selection
    # ─────────────────────────────────────────────────────────────────────────

    def _select_best_model(
        self,
        X: np.ndarray,
        n_states: int,
    ) -> tuple[float, object]:
        """
        Fit ``n_init`` random initialisations of GaussianHMM with ``n_states``
        states and return the (BIC, model) pair with the best log-likelihood.

        Parameters
        ----------
        X        : np.ndarray   Shape (T, n_features).
        n_states : int

        Returns
        -------
        tuple[float, GaussianHMM]   (BIC, best model)
        """
        from hmmlearn.hmm import GaussianHMM

        best_ll    = -np.inf
        best_model = None

        for seed in range(self._n_init):
            try:
                model = GaussianHMM(
                    n_components    = n_states,
                    covariance_type = self._cov_type,
                    n_iter          = 200,
                    tol             = 1e-4,
                    random_state    = seed,
                    verbose         = False,
                )
                model.fit(X)
                ll = model.score(X)
                if ll > best_ll:
                    best_ll    = ll
                    best_model = copy.deepcopy(model)
            except Exception as exc:
                logger.debug(
                    "  n_states=%d seed=%d failed: %s", n_states, seed, exc
                )
                continue

        if best_model is None:
            return np.inf, None

        n_params = self._n_params(n_states, X.shape[1])
        bic      = self._compute_bic(best_ll, n_params, X.shape[0])
        return bic, best_model

    # ─────────────────────────────────────────────────────────────────────────
    # Private — state labelling
    # ─────────────────────────────────────────────────────────────────────────

    def _label_states(
        self,
        model,
        n_features: int,
    ) -> tuple[list[RegimeLabel], list[RegimeInfo]]:
        """
        Assign :class:`RegimeLabel` to each hidden state by ranking the mean
        of the FIRST feature dimension (log_ret_1 = expected return).

        Simultaneously assign :class:`VolRegime` tiers by ranking the
        standard deviation of the FIRST feature dimension.

        Parameters
        ----------
        model      : GaussianHMM
        n_features : int

        Returns
        -------
        tuple[list[RegimeLabel], list[RegimeInfo]]
            Index-aligned label list and full info objects.
        """
        n_states = model.n_components
        means    = model.means_          # (n_states, n_features)
        covars   = model.covars_         # (n_states, n_features, n_features) for full

        # Return = mean of dimension 0 (log_ret_1)
        expected_returns = means[:, 0]
        # Volatility = std of dimension 0
        if self._cov_type == "full":
            expected_vols = np.sqrt(np.abs(covars[:, 0, 0]))
        elif self._cov_type in ("diag", "spherical"):
            expected_vols = np.sqrt(np.abs(covars[:, 0]))
        else:  # tied
            expected_vols = np.sqrt(np.abs(covars[0, 0])) * np.ones(n_states)

        # Rank by return (ascending) → assign return-based labels
        return_rank_asc = np.argsort(expected_returns)   # state index order low→high return
        label_template  = _LABEL_TEMPLATES.get(
            n_states,
            [RegimeLabel.UNKNOWN] * n_states,
        )
        # label_for[state_idx] = RegimeLabel
        label_for: list[RegimeLabel] = [RegimeLabel.UNKNOWN] * n_states
        for rank, state_idx in enumerate(return_rank_asc):
            label_for[state_idx] = label_template[rank] if rank < len(label_template) \
                else RegimeLabel.UNKNOWN

        # Rank by vol (ascending) → assign VolRegime tiers
        vol_rank_asc = np.argsort(expected_vols)
        vol_regime_for: list[VolRegime] = [VolRegime.UNKNOWN] * n_states
        if n_states <= 2:
            tiers = ([VolRegime.LOW] * ((n_states + 1) // 2) +
                     [VolRegime.HIGH] * (n_states // 2))
        else:
            # Lowest third → LOW, middle → MID, top third → HIGH
            low_cut = n_states // 3
            high_cut = n_states - n_states // 3
            tiers = (
                [VolRegime.LOW]  * low_cut +
                [VolRegime.MID]  * (high_cut - low_cut) +
                [VolRegime.HIGH] * (n_states - high_cut)
            )
        for rank, state_idx in enumerate(vol_rank_asc):
            vol_regime_for[state_idx] = tiers[rank] if rank < len(tiers) else VolRegime.MID

        # Build strategy recommendations
        def _strategy_for(vr: VolRegime) -> tuple[str, float, float, float]:
            """(strategy_type, max_leverage, max_pos_size, min_confidence)"""
            if vr == VolRegime.LOW:
                return "FULL_EXPOSURE",  1.25, 0.15, 0.55
            elif vr == VolRegime.MID:
                return "MODERATE",       1.00, 0.15, 0.55
            else:
                return "DEFENSIVE",      0.60, 0.10, 0.65

        regime_infos: list[RegimeInfo] = []
        for s in range(n_states):
            strat, max_lev, max_pos, min_conf = _strategy_for(vol_regime_for[s])
            cov_s = covars[s] if self._cov_type == "full" else np.diag(covars[s])
            regime_infos.append(RegimeInfo(
                regime_id               = s,
                regime_name             = label_for[s],
                expected_return         = float(expected_returns[s]),
                expected_volatility     = float(expected_vols[s]),
                vol_regime              = vol_regime_for[s],
                recommended_strategy_type = strat,
                max_leverage_allowed    = max_lev,
                max_position_size_pct   = max_pos,
                min_confidence_to_act   = min_conf,
                emission_mean           = means[s].copy(),
                emission_cov            = cov_s.copy() if cov_s.ndim == 2
                                         else np.diag(cov_s),
            ))

        logger.info(
            "State labels: %s",
            {ri.regime_id: ri.regime_name.value for ri in regime_infos},
        )
        logger.info(
            "VolRegimes: %s",
            {ri.regime_id: ri.vol_regime.value for ri in regime_infos},
        )

        return label_for, regime_infos

    # ─────────────────────────────────────────────────────────────────────────
    # Private — forward algorithm
    # ─────────────────────────────────────────────────────────────────────────

    def _forward_pass(self, X: np.ndarray) -> np.ndarray:
        """
        Forward (filtering) algorithm in log-space.

        At each step t:
          log α_t(j) = log Σ_i [α_{t-1}(i) · A_{ij}] + log b_j(x_t)
                     = logsumexp(log α_{t-1} + log A[:, j]) + log b_j(x_t)

        where A = transmat_, b_j = Gaussian emission pdf of state j.

        After computing the full sequence, each row is normalised:
          P(s_t = j | x_{0:t}) = exp(log α_t(j) − logsumexp(log α_t))

        Stores the final log-alpha in ``_last_log_alpha`` for online updates.

        Parameters
        ----------
        X : np.ndarray   Shape (T, n_features).

        Returns
        -------
        np.ndarray   Shape (T, n_states) — filtered probabilities.
        """
        T        = len(X)
        n_states = self._model.n_components
        log_A    = np.log(self._model.transmat_ + 1e-300)   # (n_states, n_states)

        log_alpha = np.empty((T, n_states), dtype=np.float64)

        # t = 0 : initialisation
        log_emit        = self._log_emission_prob(X[0])
        log_alpha[0]    = np.log(self._model.startprob_ + 1e-300) + log_emit

        # t > 0 : recursion
        for t in range(1, T):
            log_emit = self._log_emission_prob(X[t])
            for j in range(n_states):
                log_alpha[t, j] = logsumexp(log_alpha[t - 1] + log_A[:, j]) + log_emit[j]

        # Cache the last log-alpha for online updates
        self._last_log_alpha = log_alpha[-1].copy()

        # Normalise each row to obtain filtered probabilities
        log_norm = logsumexp(log_alpha, axis=1, keepdims=True)   # (T, 1)
        return np.exp(log_alpha - log_norm)

    def _log_emission_prob(self, obs: np.ndarray) -> np.ndarray:
        """
        Compute log P(obs | state=j) for every state j.

        Uses scipy's ``multivariate_normal.logpdf`` for numerical stability.
        Adds a small regularisation (1e-6 on diagonal) to avoid singular
        covariance issues.

        Parameters
        ----------
        obs : np.ndarray   Shape (n_features,).

        Returns
        -------
        np.ndarray   Shape (n_states,) — log probabilities.
        """
        n_states  = self._model.n_components
        log_probs = np.empty(n_states, dtype=np.float64)

        for s in range(n_states):
            mean = self._model.means_[s]

            if self._cov_type == "full":
                cov = self._model.covars_[s]
            elif self._cov_type == "diag":
                cov = np.diag(self._model.covars_[s])
            elif self._cov_type == "spherical":
                n_f = len(mean)
                cov = self._model.covars_[s] * np.eye(n_f)
            else:  # tied
                cov = self._model.covars_

            # Regularise to prevent singularity
            cov = cov + 1e-6 * np.eye(cov.shape[0])

            try:
                log_probs[s] = multivariate_normal.logpdf(obs, mean=mean, cov=cov,
                                                           allow_singular=True)
            except Exception:
                log_probs[s] = -1e38

        return log_probs

    # ─────────────────────────────────────────────────────────────────────────
    # Private — BIC helpers
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _compute_bic(
        log_likelihood: float,
        n_params: int,
        n_samples: int,
    ) -> float:
        """
        BIC = −2 · log_likelihood + n_params · ln(n_samples).

        Lower BIC = better model (balances fit vs complexity).

        Parameters
        ----------
        log_likelihood : float
        n_params       : int
        n_samples      : int

        Returns
        -------
        float
        """
        return -2.0 * log_likelihood + n_params * np.log(n_samples)

    def _n_params(self, n_states: int, n_features: int) -> int:
        """
        Count free parameters for a GaussianHMM with full covariance.

        Components
        ----------
        Start probabilities  : n_states − 1
        Transition matrix    : n_states × (n_states − 1)
        Emission means       : n_states × n_features
        Emission covars (full): n_states × n_features × (n_features + 1) / 2

        Parameters
        ----------
        n_states   : int
        n_features : int

        Returns
        -------
        int
        """
        start  = n_states - 1
        trans  = n_states * (n_states - 1)
        means  = n_states * n_features

        if self._cov_type == "full":
            covars = n_states * n_features * (n_features + 1) // 2
        elif self._cov_type == "diag":
            covars = n_states * n_features
        elif self._cov_type == "spherical":
            covars = n_states
        else:  # tied
            covars = n_features * (n_features + 1) // 2

        return start + trans + means + covars

    # ─────────────────────────────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _ensure_fitted(self) -> None:
        """Raise RuntimeError if the engine has not been fitted yet."""
        if self._model is None or self._fit_result is None:
            raise RuntimeError(
                "HMMEngine has not been fitted. Call fit() first."
            )

    @property
    def fit_result(self) -> Optional[HMMFitResult]:
        """The most recent fit result, or None before training."""
        return self._fit_result

    @property
    def is_fitted(self) -> bool:
        """True if the engine has a valid fitted model."""
        return self._model is not None and self._fit_result is not None


# ─────────────────────────────────────────────────────────────────────────────
# Volatility-rank regime source (hmm.regime_source: vol_rank)
# ─────────────────────────────────────────────────────────────────────────────

class VolRankEngine:
    """
    A regime source without a hidden-state model: the tier is read straight
    off the ``realized_vol_20`` feature (already a rolling z-score of 20-day
    realised volatility against its own past year).

    ``fit`` takes the training window's terciles of that feature as cut
    points; out of sample a bar is LOW below the first, HIGH above the
    second, MID in between.  Three fixed states, so the strategy map never
    changes shape from fold to fold the way a BIC-selected HMM (3-7 states)
    does.  The same stability filter as the HMM confirms a change only after
    ``stability_bars`` bars, and the same flicker rate is reported.

    Drop-in for :class:`HMMEngine` wherever the back-tester uses it
    (``fit``, ``update_regime_online``, ``predict_regime_filtered``,
    ``is_flickering``, ``get_regime_flicker_rate``).  The posterior is
    reported as 1.0: there is no probability to be unsure about.
    """

    FEATURE = "realized_vol_20"

    def __init__(self, config: dict) -> None:
        self.config = config
        self._stability_filter = _RegimeStabilityFilter(
            stability_bars    = config.get("stability_bars",    3),
            flicker_window    = config.get("flicker_window",   20),
            flicker_threshold = config.get("flicker_threshold", 4),
        )
        self._last_log_alpha = None          # unused; kept for the back-tester's reset
        self._cuts: Optional[tuple[float, float]] = None
        self._feature_idx: int = 0
        self._fit_result: Optional[HMMFitResult] = None

    def fit(self, features: pd.DataFrame, feature_names: Optional[list[str]] = None) -> HMMFitResult:
        if self.FEATURE not in features.columns:
            raise ValueError(f"VolRankEngine needs the {self.FEATURE!r} feature")
        vol = features[self.FEATURE].astype(float)
        lo, hi = (float(q) for q in vol.quantile([1.0 / 3.0, 2.0 / 3.0]))
        self._cuts        = (lo, hi)
        self._feature_idx = list(features.columns).index(self.FEATURE)
        states = np.array([self._state_for(v) for v in vol.to_numpy()])

        tiers  = [VolRegime.LOW, VolRegime.MID, VolRegime.HIGH]
        labels = [RegimeLabel.BULL, RegimeLabel.NEUTRAL, RegimeLabel.BEAR]
        infos  = []
        for s in range(3):
            in_s = vol.to_numpy()[states == s]
            infos.append(RegimeInfo(
                regime_id                 = s,
                regime_name               = labels[s],
                expected_return           = 0.0,
                # rank is all the strategy map reads: keep it strictly increasing
                expected_volatility       = float(in_s.mean()) if len(in_s) else float(s),
                vol_regime                = tiers[s],
                recommended_strategy_type = ("FULL_EXPOSURE", "MODERATE", "DEFENSIVE")[s],
                max_leverage_allowed      = (1.25, 1.0, 0.60)[s],
                max_position_size_pct     = (0.15, 0.15, 0.10)[s],
                min_confidence_to_act     = 0.0,
            ))
        for s in range(1, 3):                # empty buckets: keep the rank order
            if infos[s].expected_volatility <= infos[s - 1].expected_volatility:
                infos[s].expected_volatility = infos[s - 1].expected_volatility + 1e-9
        self._fit_result = HMMFitResult(
            n_states=3, bic=float("nan"), log_likelihood=float("nan"), all_bic_scores={},
            state_sequence=states, regime_labels=labels, regime_infos=infos,
            training_start=features.index[0] if len(features) else None,
            training_end=features.index[-1] if len(features) else None,
            n_features=features.shape[1], feature_names=list(features.columns),
        )
        logger.info("VolRankEngine fitted: %s cuts=(%.3f, %.3f)", self.FEATURE, lo, hi)
        return self._fit_result

    def _state_for(self, value: float) -> int:
        lo, hi = self._cuts
        return 0 if value <= lo else (2 if value >= hi else 1)

    def _ensure_fitted(self) -> None:
        if self._fit_result is None:
            raise RuntimeError("VolRankEngine has not been fitted. Call fit() first.")

    def _state(self, value: float, timestamp) -> RegimeState:
        raw = self._state_for(float(value))
        confirmed, just_confirmed, in_transition = self._stability_filter.update(raw)
        state = confirmed if confirmed is not None else raw
        ri    = self._fit_result.regime_infos[state]
        probs = np.zeros(3)
        probs[state] = 1.0
        return RegimeState(
            label=ri.regime_name, state_id=state, probability=1.0, state_probabilities=probs,
            vol_regime=ri.vol_regime, timestamp=timestamp,
            is_confirmed=just_confirmed or (
                not in_transition
                and self._stability_filter.consecutive_bars >= self.config.get("stability_bars", 3)
            ),
            consecutive_bars=self._stability_filter.consecutive_bars,
            in_transition=in_transition, regime_info=ri,
        )

    def update_regime_online(self, new_obs: np.ndarray, timestamp: Optional[pd.Timestamp] = None) -> RegimeState:
        self._ensure_fitted()
        return self._state(np.asarray(new_obs, dtype=float)[self._feature_idx], timestamp)

    def predict_regime_filtered(self, features: pd.DataFrame, reset_filter: bool = False) -> list[RegimeState]:
        self._ensure_fitted()
        if reset_filter:
            self._stability_filter.reset()
        return [self._state(v, pd.Timestamp(ts))
                for ts, v in features[self.FEATURE].items()]

    def get_regime_flicker_rate(self) -> int:
        return self._stability_filter.get_flicker_rate()

    def is_flickering(self) -> bool:
        return self._stability_filter.is_flickering()

    @property
    def fit_result(self) -> Optional[HMMFitResult]:
        return self._fit_result

    @property
    def is_fitted(self) -> bool:
        return self._fit_result is not None


REGIME_SOURCES = ("hmm", "vol_rank")


def build_regime_engine(hmm_config: dict):
    """
    The regime source ``hmm.regime_source`` names: :class:`HMMEngine`
    (``hmm``, the default) or :class:`VolRankEngine` (``vol_rank``).
    """
    source = str((hmm_config or {}).get("regime_source", "hmm")).lower()
    if source not in REGIME_SOURCES:
        raise ValueError(f"hmm.regime_source must be one of {REGIME_SOURCES}, got {source!r}")
    return VolRankEngine(hmm_config) if source == "vol_rank" else HMMEngine(hmm_config)
