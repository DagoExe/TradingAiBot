"""
tests/test_hmm.py
=================
Unit tests for :class:`~core.hmm_engine.HMMEngine` and supporting
classes (:class:`~core.hmm_engine._RegimeStabilityFilter`, BIC formula, etc.).

Test groups
-----------
TestHMMEngineFit        — model selection, BIC, minimum-bars guard
TestStateLabelling      — return-based labelling for 3-7 states
TestVolRegimeTiers      — volatility-tier assignment
TestForwardAlgorithm    — forward pass correctness vs hmmlearn's score()
TestStabilityFilter     — transition logic, flicker detection
TestBICFormula          — mathematical correctness
TestModelPersistence    — save / load round-trip
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from core.hmm_engine import (
    HMMEngine,
    RegimeLabel,
    VolRegime,
    RegimeState,
    _RegimeStabilityFilter,
)


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def hmm_config() -> dict:
    """Minimal config matching settings.yaml defaults (reduced for speed)."""
    return {
        "n_candidates":    [3, 4, 5],
        "n_init":          3,
        "covariance_type": "full",
        "min_train_bars":  80,
        "stability_bars":  3,
        "flicker_window":  20,
        "flicker_threshold": 4,
        "min_confidence":  0.55,
    }


@pytest.fixture(scope="module")
def hmm_config_3only() -> dict:
    """Config that forces exactly 3 states (fast for unit tests)."""
    return {
        "n_candidates":    [3],
        "n_init":          3,
        "covariance_type": "full",
        "min_train_bars":  80,
        "stability_bars":  3,
        "flicker_window":  20,
        "flicker_threshold": 4,
        "min_confidence":  0.55,
    }


@pytest.fixture(scope="module")
def synthetic_3state_features() -> pd.DataFrame:
    """
    300 bars of 2D features with three clearly separated volatility regimes
    (100 bars each): low-return/low-vol, neutral, high-return/high-vol.
    """
    rng = np.random.default_rng(seed=42)
    n_each = 100

    seg1 = np.column_stack([
        rng.normal(-0.010, 0.003, n_each),   # low return
        rng.normal( 0.003, 0.001, n_each),   # low vol
    ])
    seg2 = np.column_stack([
        rng.normal( 0.001, 0.008, n_each),   # neutral
        rng.normal( 0.008, 0.002, n_each),
    ])
    seg3 = np.column_stack([
        rng.normal( 0.012, 0.015, n_each),   # high return
        rng.normal( 0.015, 0.003, n_each),   # high vol
    ])

    data  = np.vstack([seg1, seg2, seg3])
    index = pd.date_range("2020-01-01", periods=300, freq="B")
    return pd.DataFrame(data, columns=["f0", "f1"], index=index)


@pytest.fixture(scope="module")
def fitted_engine_3state(hmm_config_3only, synthetic_3state_features):
    """A pre-fitted HMMEngine with n_states=3."""
    engine = HMMEngine(hmm_config_3only)
    engine.fit(synthetic_3state_features)
    return engine


# ─────────────────────────────────────────────────────────────────────────────
# HMMEngine.fit()
# ─────────────────────────────────────────────────────────────────────────────

class TestHMMEngineFit:

    def test_fit_returns_fit_result(self, hmm_config_3only, synthetic_3state_features):
        """fit() returns an HMMFitResult without raising."""
        from core.hmm_engine import HMMFitResult
        engine = HMMEngine(hmm_config_3only)
        result = engine.fit(synthetic_3state_features)
        assert result is not None
        assert isinstance(result, HMMFitResult)

    def test_fit_result_has_correct_n_states(self, fitted_engine_3state):
        """Forced 3-state config → n_states == 3."""
        assert fitted_engine_3state.fit_result.n_states == 3

    def test_bic_in_fit_result(self, fitted_engine_3state):
        """BIC must be a finite float."""
        bic = fitted_engine_3state.fit_result.bic
        assert np.isfinite(bic), f"BIC is not finite: {bic}"

    def test_all_bic_scores_logged(self, hmm_config, synthetic_3state_features):
        """all_bic_scores dict must contain an entry for every candidate."""
        engine = HMMEngine(hmm_config)
        result = engine.fit(synthetic_3state_features)
        for n in hmm_config["n_candidates"]:
            assert n in result.all_bic_scores, f"Missing BIC for n={n}"

    def test_bic_selects_lowest(self, hmm_config, synthetic_3state_features):
        """The selected model must have the lowest BIC among all candidates."""
        engine = HMMEngine(hmm_config)
        result = engine.fit(synthetic_3state_features)
        min_bic = min(result.all_bic_scores.values())
        assert np.isclose(result.bic, min_bic, rtol=1e-6), (
            f"Selected BIC {result.bic} != min BIC {min_bic}"
        )

    def test_raises_on_insufficient_data(self, hmm_config_3only):
        """fit() raises ValueError when features has < min_train_bars rows."""
        engine = HMMEngine(hmm_config_3only)
        tiny   = pd.DataFrame(
            np.random.randn(10, 2), columns=["f0", "f1"]
        )
        with pytest.raises(ValueError, match=r"80|bars|min_train|insufficient"):
            engine.fit(tiny)

    def test_fit_sets_is_fitted(self, fitted_engine_3state):
        """is_fitted must be True after a successful fit."""
        assert fitted_engine_3state.is_fitted is True

    def test_stability_filter_reset_after_fit(self, hmm_config_3only, synthetic_3state_features):
        """After re-fitting, consecutive_bars resets to 0 or 1."""
        engine = HMMEngine(hmm_config_3only)
        engine.fit(synthetic_3state_features)
        engine.fit(synthetic_3state_features)   # second fit
        assert engine.get_regime_stability() <= 1

    def test_unfitted_engine_raises(self, hmm_config_3only):
        """predict_regime_filtered on unfitted engine raises RuntimeError."""
        engine = HMMEngine(hmm_config_3only)
        with pytest.raises(RuntimeError):
            engine.predict_regime_filtered(pd.DataFrame([[1, 2]], columns=["f0", "f1"]))


# ─────────────────────────────────────────────────────────────────────────────
# State labelling (return-based)
# ─────────────────────────────────────────────────────────────────────────────

class TestStateLabelling:

    def test_regime_infos_count_matches_n_states(self, fitted_engine_3state):
        """len(regime_infos) == n_states."""
        n = fitted_engine_3state.fit_result.n_states
        assert len(fitted_engine_3state.fit_result.regime_infos) == n

    def test_all_states_have_non_unknown_labels(self, fitted_engine_3state):
        """Every state must have a label != UNKNOWN after fitting."""
        for ri in fitted_engine_3state.fit_result.regime_infos:
            assert ri.regime_name != RegimeLabel.UNKNOWN, (
                f"State {ri.regime_id} has UNKNOWN label"
            )

    def test_labels_ascending_by_return(self, fitted_engine_3state):
        """
        RegimeInfo objects must be orderable by expected_return so that
        state with lowest return < state with highest return.
        """
        infos = sorted(
            fitted_engine_3state.fit_result.regime_infos,
            key=lambda r: r.expected_return,
        )
        # The first state has lowest return → should be BEAR
        assert infos[0].regime_name == RegimeLabel.BEAR
        assert infos[-1].regime_name == RegimeLabel.BULL

    def test_3state_labels_are_bear_neutral_bull(self, fitted_engine_3state):
        """3-state model uses exactly BEAR, NEUTRAL, BULL labels."""
        labels = {ri.regime_name for ri in fitted_engine_3state.fit_result.regime_infos}
        assert labels == {RegimeLabel.BEAR, RegimeLabel.NEUTRAL, RegimeLabel.BULL}

    def test_label_template_4states(self, hmm_config):
        """4-state model uses CRASH, BEAR, BULL, EUPHORIA.
        Uses a dedicated 4-regime dataset (400 bars) to ensure convergence.
        """
        rng    = np.random.default_rng(seed=1234)
        n_each = 100
        # Four clearly separated regimes: crash, bear, bull, euphoria
        segs = [
            np.column_stack([rng.normal(-0.025, 0.005, n_each),
                             rng.normal(0.030, 0.003, n_each)]),   # crash
            np.column_stack([rng.normal(-0.006, 0.006, n_each),
                             rng.normal(0.009, 0.002, n_each)]),   # bear
            np.column_stack([rng.normal(0.005, 0.009, n_each),
                             rng.normal(0.010, 0.002, n_each)]),   # bull
            np.column_stack([rng.normal(0.020, 0.015, n_each),
                             rng.normal(0.020, 0.004, n_each)]),   # euphoria
        ]
        data  = np.vstack(segs)
        idx   = pd.date_range("2020-01-01", periods=400, freq="B")
        feats = pd.DataFrame(data, columns=["f0", "f1"], index=idx)

        cfg    = {**hmm_config, "n_candidates": [4], "n_init": 5}
        engine = HMMEngine(cfg)
        result = engine.fit(feats)
        labels = {ri.regime_name for ri in result.regime_infos}
        assert labels == {
            RegimeLabel.CRASH, RegimeLabel.BEAR,
            RegimeLabel.BULL,  RegimeLabel.EUPHORIA,
        }


# ─────────────────────────────────────────────────────────────────────────────
# VolRegime tier assignment
# ─────────────────────────────────────────────────────────────────────────────

class TestVolRegimeTiers:

    def test_vol_regimes_assigned(self, fitted_engine_3state):
        """Every RegimeInfo has a non-UNKNOWN VolRegime."""
        for ri in fitted_engine_3state.fit_result.regime_infos:
            assert ri.vol_regime != VolRegime.UNKNOWN

    def test_lowest_vol_state_is_low(self, fitted_engine_3state):
        """State with smallest expected_volatility → VolRegime.LOW."""
        infos = fitted_engine_3state.fit_result.regime_infos
        min_vol_info = min(infos, key=lambda r: r.expected_volatility)
        assert min_vol_info.vol_regime == VolRegime.LOW

    def test_highest_vol_state_is_high(self, fitted_engine_3state):
        """State with largest expected_volatility → VolRegime.HIGH."""
        infos = fitted_engine_3state.fit_result.regime_infos
        max_vol_info = max(infos, key=lambda r: r.expected_volatility)
        assert max_vol_info.vol_regime == VolRegime.HIGH

    def test_leverage_increases_with_low_vol(self, fitted_engine_3state):
        """LOW vol states must allow more leverage than HIGH vol states."""
        infos = fitted_engine_3state.fit_result.regime_infos
        low_lev  = min(ri.max_leverage_allowed for ri in infos if ri.vol_regime == VolRegime.LOW)
        high_lev = max(ri.max_leverage_allowed for ri in infos if ri.vol_regime == VolRegime.HIGH)
        assert low_lev > high_lev


# ─────────────────────────────────────────────────────────────────────────────
# Forward algorithm
# ─────────────────────────────────────────────────────────────────────────────

class TestForwardAlgorithm:

    def test_forward_probs_sum_to_one(self, fitted_engine_3state, synthetic_3state_features):
        """P(s_t | obs_{0:t}) must sum to 1.0 for every bar."""
        X      = synthetic_3state_features.values
        probs  = fitted_engine_3state._forward_pass(X)
        row_sums = probs.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-6,
                                   err_msg="Filtered probabilities don't sum to 1")

    def test_forward_probs_non_negative(self, fitted_engine_3state, synthetic_3state_features):
        """All filtered probabilities must be ≥ 0."""
        X     = synthetic_3state_features.values
        probs = fitted_engine_3state._forward_pass(X)
        assert np.all(probs >= -1e-12), "Negative probability encountered"

    def test_log_likelihood_consistent(self, fitted_engine_3state, synthetic_3state_features):
        """
        The log-likelihood from the forward algorithm must match
        hmmlearn's model.score() to within 1 % relative tolerance.
        """
        from scipy.special import logsumexp

        X            = synthetic_3state_features.values
        model        = fitted_engine_3state._model
        log_transmat = np.log(model.transmat_ + 1e-300)

        # Reimplement the log-alpha forward pass to compute total log-likelihood
        n_states = model.n_components
        T = len(X)
        log_alpha = np.empty((T, n_states))
        log_emit  = fitted_engine_3state._log_emission_prob(X[0])
        log_alpha[0] = np.log(model.startprob_ + 1e-300) + log_emit
        for t in range(1, T):
            log_emit = fitted_engine_3state._log_emission_prob(X[t])
            for j in range(n_states):
                log_alpha[t, j] = logsumexp(log_alpha[t - 1] + log_transmat[:, j]) + log_emit[j]

        fwd_ll   = logsumexp(log_alpha[-1])
        model_ll = model.score(X)

        assert np.isclose(fwd_ll, model_ll, rtol=0.01), (
            f"Forward LL {fwd_ll:.4f} != model.score() {model_ll:.4f}"
        )

    def test_predict_regime_returns_state_per_bar(
        self, fitted_engine_3state, synthetic_3state_features
    ):
        """predict_regime_filtered returns one RegimeState per input bar."""
        states = fitted_engine_3state.predict_regime_filtered(
            synthetic_3state_features, reset_filter=True
        )
        assert len(states) == len(synthetic_3state_features)

    def test_predict_regime_returns_valid_state_ids(
        self, fitted_engine_3state, synthetic_3state_features
    ):
        """All state_id values must be valid indices into regime_infos."""
        n = fitted_engine_3state.fit_result.n_states
        states = fitted_engine_3state.predict_regime_filtered(
            synthetic_3state_features, reset_filter=True
        )
        for s in states:
            assert 0 <= s.state_id < n

    def test_proba_dataframe_shape(self, fitted_engine_3state, synthetic_3state_features):
        """predict_regime_proba returns a DataFrame with shape (T, n_states)."""
        proba = fitted_engine_3state.predict_regime_proba(synthetic_3state_features)
        assert proba.shape == (len(synthetic_3state_features),
                               fitted_engine_3state.fit_result.n_states)
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)

    def test_get_transition_matrix_shape(self, fitted_engine_3state):
        """get_transition_matrix() returns a (n_states, n_states) DataFrame."""
        tm = fitted_engine_3state.get_transition_matrix()
        n  = fitted_engine_3state.fit_result.n_states
        assert tm.shape == (n, n)
        np.testing.assert_allclose(tm.sum(axis=1), 1.0, atol=1e-6,
                                   err_msg="Transition matrix rows don't sum to 1")


# ─────────────────────────────────────────────────────────────────────────────
# Stability filter
# ─────────────────────────────────────────────────────────────────────────────

class TestStabilityFilter:

    def test_first_observation_immediately_confirmed(self):
        """The very first state is confirmed without waiting stability_bars."""
        sf = _RegimeStabilityFilter(stability_bars=3)
        confirmed, just_confirmed, in_transition = sf.update(0)
        assert confirmed == 0
        assert in_transition is False

    def test_stable_sequence_unchanged(self):
        """A constant state sequence returns the same state throughout."""
        sf = _RegimeStabilityFilter(stability_bars=3)
        for _ in range(50):
            confirmed, _, _ = sf.update(0)
        assert confirmed == 0

    def test_new_state_requires_stability_bars(self):
        """After stability_bars consecutive observations of state 1, regime changes."""
        sf = _RegimeStabilityFilter(stability_bars=3)
        sf.update(0)  # initialise

        # Two observations of state 1 → NOT yet confirmed
        sf.update(1)
        sf.update(1)
        confirmed_before, _, _ = sf.update(0)  # back to 0 (resets candidate)
        assert confirmed_before == 0

        # Three consecutive observations of state 1 → NOW confirmed
        sf.update(1)
        sf.update(1)
        confirmed_now, just_changed, in_tx = sf.update(1)
        assert just_changed is True
        assert confirmed_now == 1

    def test_in_transition_flag(self):
        """in_transition is True while candidate count < stability_bars."""
        sf = _RegimeStabilityFilter(stability_bars=3)
        sf.update(0)  # initialise on state 0

        _, _, tx1 = sf.update(1)   # 1st bar of new state → in_transition
        assert tx1 is True
        _, _, tx2 = sf.update(1)   # 2nd bar → still in_transition
        assert tx2 is True
        _, confirmed_change, tx3 = sf.update(1)   # 3rd bar → confirmed
        assert confirmed_change is True
        assert tx3 is False

    def test_consecutive_bars_increments_on_same_regime(self):
        """consecutive_bars increments every bar in the confirmed regime."""
        sf = _RegimeStabilityFilter(stability_bars=1)
        for i in range(10):
            sf.update(0)
        assert sf.consecutive_bars == 10

    def test_flicker_rate_counts_confirmed_changes(self):
        """Flicker rate equals the number of confirmed changes in the window."""
        sf = _RegimeStabilityFilter(stability_bars=1, flicker_window=20, flicker_threshold=4)
        # Force rapid alternation between states 0 and 1
        for _ in range(10):
            sf.update(0)
            sf.update(1)
        rate = sf.get_flicker_rate()
        assert rate > 0

    def test_is_flickering_above_threshold(self):
        """is_flickering() returns True when rate > flicker_threshold."""
        sf = _RegimeStabilityFilter(stability_bars=1, flicker_window=20, flicker_threshold=2)
        for _ in range(10):
            sf.update(0)
            sf.update(1)
        assert sf.is_flickering() is True

    def test_reset_clears_state(self):
        """reset() sets the filter back to initial state."""
        sf = _RegimeStabilityFilter(stability_bars=3)
        sf.update(0)
        sf.update(1)
        sf.reset()
        assert sf.confirmed_regime is None
        assert sf.consecutive_bars == 0
        assert sf.get_flicker_rate() == 0


# ─────────────────────────────────────────────────────────────────────────────
# BIC formula
# ─────────────────────────────────────────────────────────────────────────────

class TestBICFormula:

    def test_bic_formula_correctness(self):
        """BIC = -2 * LL + k * ln(n)."""
        engine = HMMEngine({"n_candidates": [3], "n_init": 1,
                             "covariance_type": "full", "min_train_bars": 10,
                             "stability_bars": 1, "flicker_window": 10,
                             "flicker_threshold": 99, "min_confidence": 0.0})
        ll, k, n = -1000.0, 50, 500
        expected = -2 * ll + k * np.log(n)
        result   = engine._compute_bic(ll, k, n)
        assert np.isclose(result, expected, rtol=1e-10)

    def test_bic_increases_with_more_params(self):
        """BIC must penalise complexity (more params → higher BIC, same LL)."""
        engine = HMMEngine({"n_candidates": [3], "n_init": 1,
                             "covariance_type": "full", "min_train_bars": 10,
                             "stability_bars": 1, "flicker_window": 10,
                             "flicker_threshold": 99, "min_confidence": 0.0})
        bic_simple  = engine._compute_bic(-500.0, 10, 1000)
        bic_complex = engine._compute_bic(-500.0, 50, 1000)
        assert bic_complex > bic_simple

    def test_n_params_full_covariance(self):
        """n_params for full cov must include triangular covariance entries."""
        engine = HMMEngine({"covariance_type": "full", "n_candidates": [3],
                             "n_init": 1, "min_train_bars": 10,
                             "stability_bars": 1, "flicker_window": 10,
                             "flicker_threshold": 99, "min_confidence": 0.0})
        n_s, n_f = 3, 5
        expected = (
            (n_s - 1)
            + n_s * (n_s - 1)
            + n_s * n_f
            + n_s * n_f * (n_f + 1) // 2
        )
        assert engine._n_params(n_s, n_f) == expected


# ─────────────────────────────────────────────────────────────────────────────
# Model persistence (save / load round-trip)
# ─────────────────────────────────────────────────────────────────────────────

class TestModelPersistence:

    def test_save_load_roundtrip(
        self, fitted_engine_3state, synthetic_3state_features
    ):
        """Loaded model produces identical predictions to the original."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test_model")
            fitted_engine_3state.save_model(path)

            loaded_engine = HMMEngine({
                **fitted_engine_3state.config,
                "n_candidates": [fitted_engine_3state.fit_result.n_states],
            })
            loaded_engine.load_model(path)

            # Compare predictions
            original_states = fitted_engine_3state.predict_regime_filtered(
                synthetic_3state_features.iloc[:50], reset_filter=True
            )
            loaded_states = loaded_engine.predict_regime_filtered(
                synthetic_3state_features.iloc[:50], reset_filter=True
            )

            for i, (o, l) in enumerate(zip(original_states, loaded_states)):
                np.testing.assert_allclose(
                    o.state_probabilities, l.state_probabilities, rtol=1e-8,
                    err_msg=f"Prediction mismatch at bar {i} after load",
                )

    def test_load_raises_on_missing_file(self, hmm_config_3only):
        """load_model raises FileNotFoundError for non-existent path."""
        engine = HMMEngine(hmm_config_3only)
        with pytest.raises(FileNotFoundError):
            engine.load_model("/nonexistent/path/model")


# ─────────────────────────────────────────────────────────────────────────────
# Phase 9 — Required named tests (canonical names from the project spec)
# ─────────────────────────────────────────────────────────────────────────────

class TestPhase9RequiredNames:
    """
    Canonical test names mandated by the Phase 9 specification.

    These tests complement the existing coverage by using the exact function
    names required by the spec.  The goal is a single unambiguous entry point
    for each property.
    """

    def test_feature_engineering_no_lookahead(self):
        """
        Feature values at bar T must be identical whether computed on
        bars[0:T] or bars[0:T+100].

        This is the canonical Phase 9 look-ahead bias check for the
        feature-engineering pipeline.  The full expanded suite lives in
        tests/test_look_ahead.py; this test provides a concise single-shot
        verification in the HMM context.
        """
        from data.feature_engineering import FeatureEngineer

        fe_cfg = {"hmm": {"zscore_window": 252}}
        fe     = FeatureEngineer(fe_cfg)

        # Build 600 bars of synthetic OHLCV
        rng    = np.random.default_rng(seed=77)
        n_bars = 600
        ret    = rng.normal(0.0003, 0.012, n_bars)
        close  = 200.0 * np.exp(np.cumsum(ret))
        spread = np.abs(rng.normal(0, 0.004, n_bars)) * close
        ohlcv  = pd.DataFrame({
            "open":   close,
            "high":   close + spread,
            "low":    close - spread,
            "close":  close,
            "volume": rng.integers(1_000_000, 5_000_000, n_bars).astype(float),
        }, index=pd.bdate_range("2019-01-01", periods=n_bars))

        # Feature matrix computed on bars[0 : T+1]
        T_bar = 400
        fs_short = fe.build_features(ohlcv.iloc[:T_bar + 1],   symbol="SPY")
        fs_long  = fe.build_features(ohlcv.iloc[:T_bar + 100], symbol="SPY")

        ts_T = ohlcv.index[T_bar]
        row_short = fs_short.df.loc[ts_T]
        row_long  = fs_long.df.loc[ts_T]

        # Drop NaN entries (warm-up period)
        valid_short = row_short.dropna()
        valid_long  = row_long.dropna()

        assert len(valid_short) > 0, (
            "All features are NaN at bar T — increase T_bar past warm-up period."
        )

        np.testing.assert_allclose(
            valid_short.values,
            valid_long[valid_short.index].values,
            rtol=1e-10,
            err_msg=(
                "LOOK-AHEAD BIAS in FeatureEngineer: feature values at bar T "
                "differ when computed from bars[0:T] vs bars[0:T+100]."
            ),
        )

    def test_minimum_training_data(self, hmm_config_3only):
        """
        fit() must raise ValueError when fewer than min_train_bars rows are
        supplied.

        The canonical Phase 9 name for the minimum-data guard test.
        """
        engine = HMMEngine(hmm_config_3only)
        tiny   = pd.DataFrame(
            np.random.default_rng(42).standard_normal((5, 2)),
            columns=["f0", "f1"],
        )
        with pytest.raises(ValueError):
            engine.fit(tiny)

    def test_model_persistence(self, fitted_engine_3state, synthetic_3state_features):
        """
        Saving and reloading the model must produce bit-identical predictions.

        The canonical Phase 9 name for the persistence / round-trip test.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "phase9_model")
            fitted_engine_3state.save_model(path)

            restored = HMMEngine({
                **fitted_engine_3state.config,
                "n_candidates": [fitted_engine_3state.fit_result.n_states],
            })
            restored.load_model(path)

            window = synthetic_3state_features.iloc[:60]
            orig   = fitted_engine_3state.predict_regime_filtered(window, reset_filter=True)
            loaded = restored.predict_regime_filtered(window, reset_filter=True)

            for i, (o, l) in enumerate(zip(orig, loaded)):
                np.testing.assert_allclose(
                    o.state_probabilities,
                    l.state_probabilities,
                    rtol=1e-8,
                    err_msg=f"Loaded model prediction mismatch at bar {i}.",
                )

    def test_bic_model_selection(self, hmm_config, synthetic_3state_features):
        """
        The fitted model must be the one with the globally minimum BIC.

        The canonical Phase 9 name for the BIC selection test.
        """
        engine = HMMEngine(hmm_config)
        result = engine.fit(synthetic_3state_features)
        min_bic = min(result.all_bic_scores.values())
        assert np.isclose(result.bic, min_bic, rtol=1e-6), (
            f"Selected BIC {result.bic:.4f} != min BIC {min_bic:.4f}"
        )

    def test_regime_labels_sorted_by_return(self, fitted_engine_3state):
        """
        RegimeInfo objects must be sortable by expected_return such that
        the lowest-return regime has the lowest label rank.

        The canonical Phase 9 name for the return-ordering test.
        """
        infos = sorted(
            fitted_engine_3state.fit_result.regime_infos,
            key=lambda r: r.expected_return,
        )
        assert infos[0].regime_name  == RegimeLabel.BEAR, (
            f"Lowest-return regime expected BEAR, got {infos[0].regime_name}"
        )
        assert infos[-1].regime_name == RegimeLabel.BULL, (
            f"Highest-return regime expected BULL, got {infos[-1].regime_name}"
        )

    def test_convergence_logged(self, hmm_config, synthetic_3state_features):
        """
        HMMFitResult.all_bic_scores must contain an entry for every
        n_candidates value.

        The canonical Phase 9 name for the convergence / logging test.
        """
        engine = HMMEngine(hmm_config)
        result = engine.fit(synthetic_3state_features)
        for n in hmm_config["n_candidates"]:
            assert n in result.all_bic_scores, (
                f"BIC score missing for n_states={n} in all_bic_scores. "
                "All candidate models must be logged even if not selected."
            )


# ─────────────────────────────────────────────────────────────────────────────
# Regression tests — detect_regime_change semantics (fix #15)
# ─────────────────────────────────────────────────────────────────────────────

class TestDetectRegimeChangeSemantics:
    """detect_regime_change must mean "change confirmed on the LAST bar",
    not "any confirmed change in the last flicker_window bars"."""

    def test_filter_just_confirmed_flag(self):
        f = _RegimeStabilityFilter(stability_bars=2, flicker_window=20,
                                   flicker_threshold=4)
        f.update(0)                       # first observation
        assert f.just_confirmed_change is False
        f.update(1)                       # candidate bar 1/2
        assert f.just_confirmed_change is False
        f.update(1)                       # candidate bar 2/2 -> CONFIRMED
        assert f.just_confirmed_change is True
        f.update(1)                       # same regime persists
        assert f.just_confirmed_change is False, (
            "Flag must clear on the next bar — a change 1..20 bars ago is "
            "flicker history, not a fresh confirmation"
        )

    def test_engine_detect_regime_change_delegates(self):
        engine = HMMEngine({"stability_bars": 2, "flicker_window": 20,
                            "flicker_threshold": 4})
        flt = engine._stability_filter
        flt.update(0)
        flt.update(1)
        flt.update(1)                     # freshly confirmed
        assert engine.detect_regime_change() is True
        flt.update(1)                     # no new confirmation
        assert engine.detect_regime_change() is False

    def test_reset_clears_flag(self):
        f = _RegimeStabilityFilter(stability_bars=1)
        f.update(0)
        f.update(1)                       # stability_bars=1 -> instant confirm
        assert f.just_confirmed_change is True
        f.reset()
        assert f.just_confirmed_change is False
