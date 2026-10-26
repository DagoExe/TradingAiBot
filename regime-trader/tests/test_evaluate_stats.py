"""
tools/evaluate.py statistics: the equal-beta comparison, the block bootstrap,
the forward windows of the regime test and the causal trailing-vol split.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tools import evaluate as ev


def _rets(n=500, seed=0):
    rng = np.random.default_rng(seed)
    m = rng.normal(0.0004, 0.01, n)
    return m, 0.5 * m + rng.normal(0, 0.004, n)


class TestPairedDelta:
    def test_a_scaled_copy_is_no_better(self):
        m, a = _rets()
        d_sh, d_alpha = ev.paired_delta(a, 3.0 * a, m, rf=0.045)
        assert d_sh == pytest.approx(0.0, abs=1e-9)
        assert d_alpha == pytest.approx(0.0, abs=1e-12)

    def test_extra_return_shows_as_alpha(self):
        m, a = _rets()
        d_sh, d_alpha = ev.paired_delta(a + 0.0002, a, m, rf=0.0)
        assert d_alpha == pytest.approx(252 * 0.0002, rel=1e-6)
        assert d_sh > 0

    def test_alpha_matches_perf_row_definition(self):
        m, a = _rets()
        beta = ev._beta(a, m)
        assert 252 * (a - beta * m).mean() == pytest.approx(
            ev.paired_delta(a, m, m, rf=0.0)[1], rel=1e-9)


class TestAtBeta:
    def test_scaling_matches_a_rerun_at_that_exposure(self):
        m, a = _rets()
        idx = pd.bdate_range("2020-01-01", periods=len(a) + 1)
        mkt = pd.Series(np.r_[0.0, m], index=idx)
        bars = pd.DataFrame({"close": 100 * (1 + mkt).cumprod()})

        def row(r):
            nav = pd.Series(np.r_[1.0, np.cumprod(1 + r)], index=idx) * 1e5
            out = ev.perf_row(nav, bars, 0.045)
            return out

        base, twice = row(a), row(2.0 * a)
        alpha, sharpe = ev.at_beta(base, twice["beta"])
        assert alpha == pytest.approx(twice["alpha"], rel=1e-6)
        assert sharpe == pytest.approx(twice["sharpe"], rel=1e-6)
        assert ev.at_beta(base, base["beta"]) == pytest.approx((base["alpha"], base["sharpe"]))


class TestBootstrapPieces:
    def test_block_index(self):
        rng = np.random.default_rng(0)
        ix = ev._block_index(103, 20, rng)
        assert len(ix) == 103 and ix.min() >= 0 and ix.max() < 103
        # consecutive inside a block
        assert all(ix[i + 1] - ix[i] == 1 for i in range(19))

    def test_percentile(self):
        null = np.arange(100, dtype=float)
        assert ev._percentile(49.5, null) == pytest.approx(50.0)
        assert ev._percentile(50.0, null) == pytest.approx(50.5)   # a tie counts half
        assert ev._percentile(1000.0, null) == 100.0
        assert np.isnan(ev._percentile(float("nan"), null))


class TestForward:
    def test_forward_window_starts_the_bar_after(self):
        idx = pd.bdate_range("2024-01-01", periods=30)
        ret = pd.Series(0.0, index=idx)
        ret.iloc[10] = 0.10                     # the return OF bar 10
        g, v = ev._forward(ret, 5)
        assert g.iloc[10] == 0.0                # bar 10's own return is not "forward"
        assert g.iloc[9] == pytest.approx(0.10) and g.iloc[5] == pytest.approx(0.10)
        assert g.iloc[4] == 0.0
        assert g.iloc[-5:].isna().all() and not np.isnan(g.iloc[-6])

    def test_trailing_vol_tier_is_causal(self):
        rng = np.random.default_rng(2)
        idx = pd.bdate_range("2020-01-01", periods=400)
        ret = pd.Series(rng.normal(0, 0.01, 400), index=idx)
        full = ev._trailing_vol_tier(ret)
        bent = ret.copy()
        bent.iloc[300:] *= 5
        pd.testing.assert_series_equal(ev._trailing_vol_tier(bent).iloc[:300], full.iloc[:300])
        assert set(full.dropna().unique()) <= {"LOW", "MID", "HIGH"}
