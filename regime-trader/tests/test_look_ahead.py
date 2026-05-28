"""
tests/test_look_ahead.py
========================
Look-ahead bias tests — MANDATORY for backtesting integrity.

ANY failure in this file invalidates the entire backtest.

Test strategy
-------------
For each feature at each sampled bar index ``t``:
  1. Compute features on the FULL bar history.
  2. Recompute features on the TRUNCATED history bars[0 : t+1].
  3. Assert the value at bar ``t`` is identical in both computations.

For the HMM forward algorithm:
  - Fit the model on training data.
  - Predict P(state_T | obs_{0:T}) on a sequence of length T.
  - Predict P(state_T | obs_{0:T+100}) on the same prefix + 100 extra bars.
  - Assert the probability vector at position T is identical.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.feature_engineering import FeatureEngineer, FEATURE_NAMES
from core.hmm_engine import HMMEngine


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def sample_bars() -> pd.DataFrame:
    """600 bars of synthetic OHLCV data with realistic price dynamics."""
    rng = np.random.default_rng(seed=7)
    n = 600
    log_ret = rng.normal(0.0004, 0.012, n)
    close = 100.0 * np.exp(np.cumsum(log_ret))
    spread = np.abs(rng.normal(0, 0.005, n))
    high   = close * (1 + spread)
    low    = close * (1 - spread)
    volume = rng.uniform(1_000_000, 5_000_000, n)

    return pd.DataFrame(
        {"open": close, "high": high, "low": low, "close": close, "volume": volume},
        index=pd.date_range("2019-01-01", periods=n, freq="B"),
    )


@pytest.fixture(scope="module")
def feature_engineer() -> FeatureEngineer:
    return FeatureEngineer(config={"hmm": {"zscore_window": 252}})


@pytest.fixture(scope="module")
def full_features(sample_bars, feature_engineer) -> pd.DataFrame:
    """Pre-computed feature matrix on the full bar history."""
    fs = feature_engineer.build_features(sample_bars, symbol="TEST")
    return fs.df


@pytest.fixture(scope="module")
def hmm_config_minimal() -> dict:
    return {
        "n_candidates":    [3],
        "n_init":          2,
        "covariance_type": "full",
        "min_train_bars":  80,
        "stability_bars":  1,
        "flicker_window":  10,
        "flicker_threshold": 99,
        "min_confidence":  0.0,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Helper
# ─────────────────────────────────────────────────────────────────────────────

def _valid_indices(features: pd.DataFrame, min_idx: int = 300) -> list[int]:
    """Return indices of non-NaN rows after min_idx."""
    valid_mask = features.notna().all(axis=1)
    return [i for i in range(min_idx, len(features)) if valid_mask.iloc[i]]


# ─────────────────────────────────────────────────────────────────────────────
# MANDATORY TEST — from project spec
# ─────────────────────────────────────────────────────────────────────────────

class TestMandatoryNoLookAhead:
    """
    The project specification mandates this exact test:

        def test_no_look_ahead_bias():
            model = train_hmm(full_data)
            regime_short = predict_regime_filtered(data[0:400])[-1]
            regime_long  = predict_regime_filtered(data[0:500])[400]
            assert regime_short == regime_long
    """

    def test_no_look_ahead_bias(
        self, sample_bars, feature_engineer, full_features, hmm_config_minimal
    ):
        """
        Regime at bar T must be IDENTICAL whether computed on data[0:T] or
        data[0:T+100].  Any difference is look-ahead bias.
        """
        # Build HMM features and train on first 300 bars
        hmm_feats = feature_engineer.build_hmm_features(sample_bars)
        if len(hmm_feats) < 400:
            pytest.skip("Not enough valid bars for this test.")

        engine = HMMEngine(hmm_config_minimal)
        engine.fit(hmm_feats.iloc[:300])

        # SHORT: predict on exactly bars 0..399 → take last state
        short_seq  = hmm_feats.iloc[:400]
        states_short = engine.predict_regime_filtered(short_seq, reset_filter=True)
        regime_short = states_short[-1]

        # LONG: predict on bars 0..499 → take state at position 399
        long_seq   = hmm_feats.iloc[:500]
        states_long = engine.predict_regime_filtered(long_seq, reset_filter=True)
        regime_long = states_long[399]

        assert regime_short.state_id == regime_long.state_id, (
            f"LOOK-AHEAD BIAS DETECTED: "
            f"short={regime_short.state_id}  long={regime_long.state_id}"
        )

        # Probabilities should also match (within floating-point tolerance)
        np.testing.assert_allclose(
            regime_short.state_probabilities,
            regime_long.state_probabilities,
            rtol=1e-6,
            err_msg="LOOK-AHEAD BIAS: probability vectors differ",
        )


# ─────────────────────────────────────────────────────────────────────────────
# Feature look-ahead tests
# ─────────────────────────────────────────────────────────────────────────────

class TestFeatureLookAhead:
    """
    Verify that each feature value at bar t uses only bars 0…t.
    Tests a random sample of bars for efficiency.
    """

    SAMPLE_N   = 15    # number of bars to test per feature
    MIN_IDX    = 300   # first bar where all features can be valid

    def _check_feature(
        self,
        feature_name: str,
        full_features: pd.DataFrame,
        sample_bars: pd.DataFrame,
        feature_engineer: FeatureEngineer,
    ) -> None:
        """Parametric helper — checks one feature across SAMPLE_N bars."""
        if feature_name not in full_features.columns:
            pytest.skip(f"Feature '{feature_name}' not in full_features.")

        valid = _valid_indices(full_features, self.MIN_IDX)
        if not valid:
            pytest.skip("No valid indices after min_idx.")

        rng     = np.random.default_rng(seed=99)
        indices = sorted(rng.choice(valid, size=min(self.SAMPLE_N, len(valid)), replace=False))

        for idx in indices:
            ts           = full_features.index[idx]
            partial_bars = sample_bars.loc[sample_bars.index <= ts]
            partial_fs   = feature_engineer.build_features(
                partial_bars, symbol="TEST", feature_set=[feature_name]
            )
            if partial_fs.df.dropna().empty:
                continue

            pv = partial_fs.df.iloc[-1][feature_name]
            fv = full_features.iloc[idx][feature_name]

            if np.isnan(pv) or np.isnan(fv):
                continue

            assert np.isclose(pv, fv, rtol=1e-5, atol=1e-8), (
                f"LOOK-AHEAD BIAS in '{feature_name}' at bar {idx} "
                f"(ts={ts}): partial={pv:.8f}  full={fv:.8f}"
            )

    def test_log_ret_1(self, full_features, sample_bars, feature_engineer):
        self._check_feature("log_ret_1", full_features, sample_bars, feature_engineer)

    def test_log_ret_5(self, full_features, sample_bars, feature_engineer):
        self._check_feature("log_ret_5", full_features, sample_bars, feature_engineer)

    def test_log_ret_20(self, full_features, sample_bars, feature_engineer):
        self._check_feature("log_ret_20", full_features, sample_bars, feature_engineer)

    def test_realized_vol_20(self, full_features, sample_bars, feature_engineer):
        self._check_feature("realized_vol_20", full_features, sample_bars, feature_engineer)

    def test_vol_ratio(self, full_features, sample_bars, feature_engineer):
        self._check_feature("vol_ratio", full_features, sample_bars, feature_engineer)

    def test_vol_norm(self, full_features, sample_bars, feature_engineer):
        self._check_feature("vol_norm", full_features, sample_bars, feature_engineer)

    def test_adx_14(self, full_features, sample_bars, feature_engineer):
        self._check_feature("adx_14", full_features, sample_bars, feature_engineer)

    def test_sma50_slope(self, full_features, sample_bars, feature_engineer):
        self._check_feature("sma50_slope", full_features, sample_bars, feature_engineer)

    def test_rsi_14_zscore(self, full_features, sample_bars, feature_engineer):
        self._check_feature("rsi_14_zscore", full_features, sample_bars, feature_engineer)

    def test_dist_sma200(self, full_features, sample_bars, feature_engineer):
        self._check_feature("dist_sma200", full_features, sample_bars, feature_engineer)

    def test_roc_10(self, full_features, sample_bars, feature_engineer):
        self._check_feature("roc_10", full_features, sample_bars, feature_engineer)

    def test_roc_20(self, full_features, sample_bars, feature_engineer):
        self._check_feature("roc_20", full_features, sample_bars, feature_engineer)

    def test_atr_norm_14(self, full_features, sample_bars, feature_engineer):
        self._check_feature("atr_norm_14", full_features, sample_bars, feature_engineer)

    def test_builtin_no_lookahead_check(
        self, full_features, sample_bars, feature_engineer
    ):
        """
        FeatureEngineer.no_lookahead_check() must pass on the full feature
        matrix (uses internal random-sampling verification).
        """
        valid_features = full_features.dropna()
        result = feature_engineer.no_lookahead_check(
            features=full_features,
            raw_bars=sample_bars,
            sample_n=10,
        )
        assert result is True, "FeatureEngineer.no_lookahead_check() returned False"


# ─────────────────────────────────────────────────────────────────────────────
# HMM forward-algorithm look-ahead tests
# ─────────────────────────────────────────────────────────────────────────────

class TestHMMLookAhead:
    """Verify the forward algorithm does not use future observations."""

    def test_forward_algo_deterministic_same_prefix(
        self, sample_bars, feature_engineer, hmm_config_minimal
    ):
        """
        Running the forward algorithm twice on the same prefix must produce
        identical results (determinism check).
        """
        hmm_feats = feature_engineer.build_hmm_features(sample_bars)
        if len(hmm_feats) < 200:
            pytest.skip("Insufficient bars.")

        engine = HMMEngine(hmm_config_minimal)
        engine.fit(hmm_feats.iloc[:200])

        prefix = hmm_feats.iloc[:150]
        states1 = engine.predict_regime_filtered(prefix, reset_filter=True)
        states2 = engine.predict_regime_filtered(prefix, reset_filter=True)

        for i, (s1, s2) in enumerate(zip(states1, states2)):
            np.testing.assert_allclose(
                s1.state_probabilities, s2.state_probabilities,
                rtol=1e-10,
                err_msg=f"Non-determinism at bar {i}",
            )

    def test_no_future_contamination_multiple_horizons(
        self, sample_bars, feature_engineer, hmm_config_minimal
    ):
        """
        For several test timestamps T, assert that the regime at T is the same
        whether the forward pass uses data[0:T+1], data[0:T+50], or
        data[0:T+100].
        """
        hmm_feats = feature_engineer.build_hmm_features(sample_bars)
        if len(hmm_feats) < 350:
            pytest.skip("Insufficient bars.")

        engine = HMMEngine(hmm_config_minimal)
        engine.fit(hmm_feats.iloc[:200])

        test_positions = [210, 230, 250]
        extensions     = [0, 50, 100]

        for pos in test_positions:
            reference_states = engine.predict_regime_filtered(
                hmm_feats.iloc[: pos + 1], reset_filter=True
            )
            ref_prob = reference_states[-1].state_probabilities

            for ext in extensions[1:]:
                if pos + ext >= len(hmm_feats):
                    continue
                extended_states = engine.predict_regime_filtered(
                    hmm_feats.iloc[: pos + 1 + ext], reset_filter=True
                )
                ext_prob = extended_states[pos].state_probabilities

                np.testing.assert_allclose(
                    ref_prob, ext_prob, rtol=1e-6,
                    err_msg=(
                        f"LOOK-AHEAD BIAS at pos={pos}, extension={ext}: "
                        f"probabilities changed when future bars were added."
                    ),
                )

    def test_online_update_matches_batch(
        self, sample_bars, feature_engineer, hmm_config_minimal
    ):
        """
        update_regime_online() processed bar-by-bar must produce the same
        result as predict_regime_filtered() on the full sequence.
        """
        hmm_feats = feature_engineer.build_hmm_features(sample_bars)
        if len(hmm_feats) < 220:
            pytest.skip("Insufficient bars.")

        engine_batch  = HMMEngine(hmm_config_minimal)
        engine_online = HMMEngine(hmm_config_minimal)

        # Both engines get the same fitted model
        fit_window = hmm_feats.iloc[:200]
        engine_batch.fit(fit_window)
        engine_online.fit(fit_window)

        test_window  = hmm_feats.iloc[200:220]
        batch_states = engine_batch.predict_regime_filtered(test_window, reset_filter=True)

        # Online: process one bar at a time
        engine_online._last_log_alpha = None
        engine_online._stability_filter.reset()

        online_probs: list[np.ndarray] = []
        for i in range(len(test_window)):
            obs   = test_window.iloc[i].values.astype(np.float64)
            state = engine_online.update_regime_online(obs, test_window.index[i])
            online_probs.append(state.state_probabilities)

        for i, (bstate, oprob) in enumerate(zip(batch_states, online_probs)):
            np.testing.assert_allclose(
                bstate.state_probabilities, oprob, rtol=1e-6,
                err_msg=f"Batch vs online mismatch at step {i}",
            )


# ─────────────────────────────────────────────────────────────────────────────
# Walk-forward backtester look-ahead tests
# ─────────────────────────────────────────────────────────────────────────────

class TestBacktesterLookAhead:
    """Verify the backtester never leaks test-window data into training."""

    def test_train_window_strictly_before_test_window(self, sample_bars, feature_engineer):
        """
        For every walk-forward fold the training window must end strictly
        before the test window begins.
        """
        from backtest.backtester import Backtester

        config = {
            "backtest": {
                "slippage_pct":    0.0005,
                "initial_capital": 100_000,
                "train_window":    120,
                "test_window":     60,
                "step_size":       60,
                "risk_free_rate":  0.045,
            },
            "hmm":      {"n_candidates": [3], "n_init": 1,
                         "covariance_type": "full", "min_train_bars": 80,
                         "stability_bars": 1, "flicker_window": 10,
                         "flicker_threshold": 99, "min_confidence": 0.0},
            "strategy": {},
            "risk":     {},
            "broker":   {"timeframe": "1Day"},
            "monitoring": {},
        }
        symbols = ["SPY"]

        backtester = Backtester(config, symbols)

        # _build_folds expects a dict[symbol -> DataFrame]
        bars_by_sym = {"SPY": sample_bars.copy()}

        try:
            folds = backtester._build_folds(bars_by_sym)
        except NotImplementedError:
            pytest.skip("Backtester._build_folds not yet implemented.")

        primary_bars = bars_by_sym["SPY"]

        assert len(folds) > 0, "No folds generated."

        for fold in folds:
            # train_end is exclusive upper bound — last training bar is at [train_end - 1]
            train_last_ts  = primary_bars.index[fold.train_end - 1]
            test_first_ts  = primary_bars.index[fold.test_start]
            assert train_last_ts < test_first_ts, (
                f"Fold {fold.fold_id}: last train bar {train_last_ts} >= "
                f"first test bar {test_first_ts} — DATA LEAKAGE!"
            )
            # train_end == test_start (contiguous, no gap, no overlap)
            assert fold.train_end == fold.test_start, (
                f"Fold {fold.fold_id}: gap or overlap between train_end "
                f"({fold.train_end}) and test_start ({fold.test_start})."
            )
