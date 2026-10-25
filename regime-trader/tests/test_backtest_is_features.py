"""IS-window features: full warm-up behind them, nothing from after train_end."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest.backtester import Backtester

_CFG = {
    "backtest": {"train_window": 252, "test_window": 126, "step_size": 126,
                 "feature_warmup": 170},
    "hmm":      {"n_candidates": [3], "n_init": 1, "min_train_bars": 252},
    "strategy": {}, "risk": {}, "broker": {"timeframe": "1Day"}, "monitoring": {},
}


def _bars(n: int, seed: int = 0) -> pd.DataFrame:
    rng   = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    idx   = pd.bdate_range("2018-01-02", periods=n)
    return pd.DataFrame({
        "open":   close * (1 + rng.normal(0, 0.002, n)),
        "high":   close * 1.005,
        "low":    close * 0.995,
        "close":  close,
        "volume": rng.integers(1_000_000, 2_000_000, n).astype(float),
    }, index=idx)


@pytest.fixture()
def bt():
    return Backtester(_CFG, ["SPY"])


def test_first_fold_starts_after_the_feature_warmup(bt):
    folds = bt._build_folds({"SPY": _bars(900)})
    assert folds[0].train_start == 170
    assert folds[0].train_end - folds[0].train_start == 252


def test_warmup_shrinks_when_data_is_short(bt):
    # 400 bars = 252 + 126 + 22 spare: the warm-up may use only the spare 22.
    folds = bt._build_folds({"SPY": _bars(400)})
    assert len(folds) == 1
    assert folds[0].train_start == 22


def test_every_is_window_is_fully_valid(bt):
    bars = _bars(900)
    for fi in bt._build_folds({"SPY": bars}):
        feats = bt._is_features(bars, fi)
        assert len(feats) == fi.train_end - fi.train_start == 252
        assert feats.index[0]  == bars.index[fi.train_start]
        assert feats.index[-1] == bars.index[fi.train_end - 1]
        assert not feats.isna().any().any()


def test_is_features_ignore_bars_after_train_end(bt):
    bars = _bars(900)
    fi   = bt._build_folds({"SPY": bars})[0]
    base = bt._is_features(bars, fi)

    tampered = bars.copy()
    tampered.iloc[fi.train_end:, :] = tampered.iloc[fi.train_end:, :] * 7.0
    pd.testing.assert_frame_equal(base, bt._is_features(tampered, fi))
