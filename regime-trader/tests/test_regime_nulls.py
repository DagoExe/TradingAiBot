"""
Null regime sources (hmm.regime_source: constant | shuffled) and the simple
reference timing rules: is the regime's timing worth anything?

The shuffled path must be the model's own path, rearranged and nothing else:
with the permutation switched off it reproduces the ``hmm`` run to the cent.
The reference rules must only read bars up to the decision bar.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

import backtest.backtester as backtester_mod
from backtest.backtester import Backtester
from backtest.regime_nulls import (
    ReplayEngine,
    constant_regime,
    exposure_book_returns,
    permute_runs,
    reference_exposure,
    regime_runs,
    shuffled_steps,
)
from core.hmm_engine import HMMEngine
from core.regime_strategies import StrategyOrchestrator
from main import load_config


# ── run permutation ──────────────────────────────────────────────────────────

class TestPermuteRuns:
    KEYS = list("LLLMMHHHHLLMMMMMHL")

    def test_runs(self):
        assert regime_runs(list("AABCCC")) == [(0, 2), (2, 3), (3, 6)]
        assert regime_runs([]) == []

    def test_output_is_the_runs_whole_in_another_order(self):
        perm = permute_runs(self.KEYS, np.random.default_rng(3))
        assert sorted(perm) == list(range(len(self.KEYS)))
        runs = regime_runs(self.KEYS)
        # walk the output: every block is one original run, contiguous and in order
        i, used = 0, []
        while i < len(perm):
            run = next(r for r in runs if r[0] == perm[i])
            assert list(perm[i:i + run[1] - run[0]]) == list(range(*run))
            used.append(run)
            i += run[1] - run[0]
        assert sorted(used) == runs
        shuffled = [self.KEYS[j] for j in perm]
        assert sorted(shuffled) == sorted(self.KEYS)     # same share of each tier

    def test_seeded(self):
        a = permute_runs(self.KEYS, np.random.default_rng(7))
        b = permute_runs(self.KEYS, np.random.default_rng(7))
        assert list(a) == list(b)

    def test_bars_without_a_regime_stay_put(self):
        steps = ["a", "b", None, "c", "d", None]
        tiers = ["LOW", "HIGH", None, "LOW", "MID", None]
        out = shuffled_steps(steps, tiers, seed=1, fold=0)
        assert out[2] is None and out[5] is None
        assert sorted(s for s in out if s) == ["a", "b", "c", "d"]
        assert out == shuffled_steps(steps, tiers, seed=1, fold=0)


class TestConstantRegime:
    @pytest.mark.parametrize("tier", ["low", "mid", "high"])
    def test_the_step_trades_the_chosen_tier(self, tier):
        infos, step = constant_regime(tier)
        orch = StrategyOrchestrator({"strategy": {}}, infos, ["SPY"])
        assert orch.strategy_for(step.state.state_id).vol_tier == tier.upper()
        assert step.state.probability == 1.0 and not step.state.in_transition
        assert not step.flickering

    def test_unknown_tier_is_refused(self):
        with pytest.raises(ValueError):
            constant_regime("medium-rare")

    def test_replay_engine(self):
        _, step = constant_regime("mid")
        eng = ReplayEngine([step, None])
        ts = pd.Timestamp("2024-01-02")
        assert eng.state_at(0, ts).timestamp == ts
        assert eng.state_at(1, ts) is None and not eng.is_flickering()
        assert eng.state_at(5, ts) is None


# ── reference rules: causal ──────────────────────────────────────────────────

def _closes(n=400, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    ret = rng.normal(0.0003, 0.012, (n, 3))
    return pd.DataFrame(100 * np.exp(np.cumsum(ret, axis=0)), index=idx, columns=["SPY", "A", "B"])


class TestReferenceRules:
    @pytest.mark.parametrize("rule", ["sma200", "vol_target"])
    def test_no_look_ahead(self, rule):
        close = _closes()
        full  = reference_exposure(close, rule)
        for cut in (220, 300, 399):
            part = reference_exposure(close.iloc[:cut], rule)
            pd.testing.assert_series_equal(full.iloc[:cut], part, check_names=False)
        # changing the future does not move the past
        bent = close.copy()
        bent.iloc[300:] *= 0.5
        pd.testing.assert_series_equal(reference_exposure(bent, rule).iloc[:300], full.iloc[:300])

    def test_sma200_is_out_until_the_average_exists(self):
        e = reference_exposure(_closes(), "sma200", cap=0.8)
        assert (e.iloc[:199] == 0).all()
        assert set(e.unique()) <= {0.0, 0.8}

    def test_vol_target_is_clipped_to_the_cap(self):
        e = reference_exposure(_closes(), "vol_target", cap=0.8, target_vol=10.0)
        assert e.max() <= 0.8 and e.iloc[25:].min() == pytest.approx(0.8)

    def test_book_earns_from_the_next_bar(self):
        close = _closes(30)
        expo  = pd.Series(0.0, index=close.index)
        expo.iloc[10] = 1.0                         # decided on bar 10's close
        r = exposure_book_returns(close, expo, slippage=0.0)
        ew = close.pct_change().mean(axis=1)
        assert r.iloc[10] == 0.0
        assert r.iloc[11] == pytest.approx(ew.iloc[11])
        assert r.iloc[12] == 0.0


# ── in the back-tester ───────────────────────────────────────────────────────

SYMS = ["SPY", "AAA", "BBB"]


def _bars(n=520, seed=11):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2019-01-01", periods=n)
    # calm and stormy stretches, so the HMM has regimes to find
    vol = np.where((np.arange(n) // 60) % 3 == 2, 0.025, 0.008)
    common = rng.normal(0.0004, 1.0, n) * vol
    frames = {}
    for k, s in enumerate(SYMS):
        r = 0.5 * common + rng.normal(0, 1.0, n) * vol
        c = 100 * np.exp(np.cumsum(r))
        o = c * (1 + rng.normal(0, 0.002, n))
        frames[s] = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.004,
                                  "low": np.minimum(o, c) * 0.996, "close": c,
                                  "volume": 1e6}, index=idx)
    return pd.concat(frames, names=["symbol", "timestamp"])


def _config(source="hmm", sizing="pooled", **hmm):
    cfg = copy.deepcopy(load_config("config/settings.yaml"))
    cfg["hmm"].update({"n_candidates": [3], "n_init": 1, "regime_source": source, **hmm})
    cfg["backtest"].update({"train_window": 252, "test_window": 40, "step_size": 40,
                            "feature_warmup": 170, "simulate_stops": False,
                            "simulate_circuit_breaker": False, "sizing": sizing})
    cfg["broker"]["symbols"] = list(SYMS)
    return cfg


@pytest.fixture(scope="module")
def bars():
    return _bars()


@pytest.fixture(scope="module")
def model_runs(bars):
    return {sz: Backtester(_config("hmm", sz), SYMS).run(bars, verbose=False)
            for sz in ("pooled", "per_symbol")}


class TestShuffledInTheBacktest:
    @pytest.mark.parametrize("sizing", ["pooled", "per_symbol"])
    def test_without_the_permutation_it_is_the_model_run(self, bars, model_runs, sizing, monkeypatch):
        monkeypatch.setattr(backtester_mod, "shuffled_steps", lambda steps, tiers, seed, fold: list(steps))
        res = Backtester(_config("shuffled", sizing), SYMS).run(bars, verbose=False)
        ref = model_runs[sizing]
        pd.testing.assert_series_equal(res.combined_nav, ref.combined_nav)
        pd.testing.assert_series_equal(res.metadata["exposure"], ref.metadata["exposure"])
        assert list(res.metadata["regimes"]["tier"]) == list(ref.metadata["regimes"]["tier"])

    def test_same_tiers_other_order_and_no_refit(self, bars, model_runs, monkeypatch):
        bt = Backtester(_config("shuffled", "pooled", shuffle_seed=1), SYMS)
        a = bt.run(bars, verbose=False)
        fits = []
        orig = HMMEngine.fit
        monkeypatch.setattr(HMMEngine, "fit", lambda self, *a, **k: fits.append(1) or orig(self, *a, **k))
        a2 = bt.run(bars, verbose=False)
        bt.set_shuffle_seed(2)
        b = bt.run(bars, verbose=False)
        assert fits == []                                         # the kept paths were reused
        pd.testing.assert_series_equal(a.combined_nav, a2.combined_nav)
        ref = model_runs["pooled"].metadata["regimes"]["tier"]
        for res in (a, b):
            t = res.metadata["regimes"]["tier"]
            assert t.value_counts().to_dict() == ref.value_counts().to_dict()
        assert list(a.metadata["regimes"]["tier"]) != list(b.metadata["regimes"]["tier"]) \
            or list(a.metadata["regimes"]["tier"]) != list(ref)

    def test_a_second_run_on_the_same_instance_is_the_same_run(self, bars, model_runs):
        # per_symbol: the live RiskManager's duplicate guard must not carry over
        bt = Backtester(_config("hmm", "per_symbol"), SYMS)
        bt.run(bars, verbose=False)
        again = bt.run(bars, verbose=False)
        pd.testing.assert_series_equal(again.combined_nav, model_runs["per_symbol"].combined_nav)

    def test_other_bars_drop_the_kept_paths(self, bars):
        bt = Backtester(_config("shuffled", "pooled"), SYMS)
        bt.run(bars, verbose=False)
        kept = dict(bt._paths)
        other = bars.copy()
        other["close"] = other["close"] * 1.01
        bt.run(other, verbose=False)
        assert bt._paths.keys() == kept.keys() and all(bt._paths[k] is not kept[k] for k in kept)


class TestConstantInTheBacktest:
    @pytest.mark.parametrize("tier", ["low", "high"])
    def test_every_bar_trades_the_one_tier(self, bars, tier):
        res = Backtester(_config("constant", "per_symbol", constant_tier=tier), SYMS).run(bars, verbose=False)
        assert set(res.metadata["regimes"]["tier"]) == {tier.upper()}
        expo = res.metadata["exposure"]
        assert len(expo) == len(res.combined_nav) and expo.max() <= 1.0

    def test_exposure_follows_the_tier_cap(self, bars):
        lo = Backtester(_config("constant", "pooled", constant_tier="low"), SYMS).run(bars, verbose=False)
        hi = Backtester(_config("constant", "pooled", constant_tier="high"), SYMS).run(bars, verbose=False)
        assert lo.metadata["exposure"].mean() > hi.metadata["exposure"].mean()

    def test_unknown_tier_is_refused_at_construction(self):
        with pytest.raises(ValueError):
            Backtester(_config("constant", constant_tier="tepid"), SYMS)


class TestLiveRefusesNullSources:
    @pytest.mark.parametrize("source", ["constant", "shuffled"])
    def test_live_loop_refuses(self, source):
        import main
        trader = main.LiveTrader.__new__(main.LiveTrader)
        trader._hmm_cfg = {"regime_source": source}
        trader.config = {}
        with pytest.raises(RuntimeError, match="back-test only"):
            trader._load_or_train_hmm()
