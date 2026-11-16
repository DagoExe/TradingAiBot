"""
tests/test_news_look_ahead.py
=============================
MANDATORY, like tests/test_look_ahead.py: the news / event filter may only
use what was public before the decision.

Two levels.  The filter alone: push a headline or a filing past the decision's
cut-off and the decision must forget it; pile anything at all onto the future
and no earlier decision may move.  Then the whole back-test: the same future,
added to the cache, must leave the equity curve up to that day untouched to
the cent.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from backtest.backtester import Backtester
from data import trading_calendar as cal
from main import load_config
from news_helpers import make_filter, news_config, ny, write_calendar, write_filings, write_news


# ─────────────────────────────────────────────────────────────────────────────
# The filter alone
# ─────────────────────────────────────────────────────────────────────────────

BAD = [(1, "2024-06-11 14:00", -0.9, 1), (2, "2024-06-11 15:00", -0.8, 1), (3, "2024-06-11 19:30", -0.7, 1)]


def _shift(rows, delta):
    return [(rid, pd.Timestamp(when, tz="UTC") + pd.Timedelta(delta), score, n) for rid, when, score, n in rows]


def _sentiment_filter(cache):
    return make_filter(cache, calendar={"enabled": False})


class TestHeadlinesAndTheCutOff:
    """Decision on Tuesday June 11 2024: the cut-off is 16:00 New York, 20:00 UTC."""

    def test_bad_news_before_the_close_counts(self, tmp_path):
        write_news(tmp_path, "AAPL", BAD)
        assert _sentiment_filter(tmp_path).assess("AAPL", "2024-06-11").hit

    @pytest.mark.parametrize("delta", ["31min", "6h", "1D", "30D"])
    def test_the_same_news_published_after_the_close_does_not(self, tmp_path, delta):
        write_news(tmp_path, "AAPL", _shift(BAD, delta))
        flt = _sentiment_filter(tmp_path)
        late = [ts for _, ts, _, _ in _shift(BAD, delta) if ts >= pd.Timestamp("2024-06-11 20:00", tz="UTC")]
        assert late, "the shift must push at least one headline past the cut-off"
        assert not flt.assess("AAPL", "2024-06-11").hit

    def test_moved_one_day_on_it_counts_for_the_next_decision_instead(self, tmp_path):
        write_news(tmp_path, "AAPL", _shift(BAD, "1D"))
        flt = _sentiment_filter(tmp_path)
        assert not flt.assess("AAPL", "2024-06-11").hit
        assert flt.assess("AAPL", "2024-06-12").hit

    def test_a_headline_rewritten_later_counts_from_the_rewrite(self, tmp_path):
        """The cache holds the LAST text: it is available from its last update, not its creation."""
        from data.news_feed import AlpacaNewsProvider
        raw = {"id": 9, "headline": "Apple warns on revenue", "symbols": ["AAPL"],
               "created_at": "2024-06-11T14:00:00Z", "updated_at": "2024-06-12T02:00:00Z"}
        item = AlpacaNewsProvider.parse(raw)
        rows = [(9, item.available_at, -0.9, 1), (2, "2024-06-11 15:00", -0.9, 1), (3, "2024-06-11 16:00", -0.9, 1)]
        write_news(tmp_path, "AAPL", rows)
        flt = _sentiment_filter(tmp_path)
        assert flt.sentiment("AAPL", cal.session_close("2024-06-11"))[1] == 2      # the rewritten one is out
        assert not flt.assess("AAPL", "2024-06-11").hit


class TestFilingsAndTheCutOff:
    def _flt(self, cache):
        return make_filter(cache, calendar={"fomc": {"before": 0}, "cpi": {"before": 0}, "nfp": {"before": 0},
                                            "earnings": {"before": 0, "after": 0},
                                            "sec_8k": {"after": 2, "items": ["2.05"]}},
                           sentiment={"enabled": False})

    def test_filed_before_the_close_it_is_known_at_the_decision(self, tmp_path):
        write_filings(tmp_path, "META", [(ny("2024-02-13 15:59"), ["2.05"])])
        assert self._flt(tmp_path).assess("META", "2024-02-13").hit

    @pytest.mark.parametrize("when", ["2024-02-13 16:00", "2024-02-13 16:01", "2024-02-13 23:00",
                                      "2024-02-14 08:00"])
    def test_filed_at_or_after_the_close_it_is_not(self, tmp_path, when):
        write_filings(tmp_path, "META", [(ny(when), ["2.05"])])
        flt = self._flt(tmp_path)
        assert not flt.assess("META", "2024-02-13").hit
        assert flt.assess("META", "2024-02-14").hit

    def test_sec_read_before_the_close_cannot_vouch_for_the_decision(self, tmp_path):
        """A cache last filled at noon does not know what was filed at three: the rule must abstain."""
        write_filings(tmp_path, "META", [], fetched_at="2024-02-13 17:00")      # 12:00 New York
        out = self._flt(tmp_path).assess("META", "2024-02-13")
        assert not out.hit and out.unavailable == ["sec_edgar"]


def _random_cache(cache, seed, symbols, days):
    """Headlines with random scores on every session of ``days``, for every symbol."""
    rng = np.random.default_rng(seed)
    for symbol in symbols:
        rows, rid = [], 0
        for day in days:
            for _ in range(int(rng.integers(2, 7))):
                rid += 1
                when = day + pd.Timedelta(hours=float(rng.uniform(5, 23)))          # UTC, some after the close
                rows.append((f"{symbol}{rid}", when, float(np.clip(rng.normal(-0.25, 0.5), -1, 1)),
                             int(rng.integers(1, 5))))
        write_news(cache, symbol, rows)


class TestTheFutureCannotReachBack:
    DAYS    = cal.sessions("2024-03-01", "2024-05-31")
    SYMBOLS = ["AAPL", "MSFT"]

    def _decisions(self, cache):
        flt = make_filter(cache)
        return {(s, str(d.date())): (v.action, tuple(v.reasons), tuple(v.unavailable))
                for s in self.SYMBOLS for d in self.DAYS for v in [flt.assess(s, d)]}

    def _setup(self, cache):
        write_calendar(cache / "calendar.yaml", fomc=["2024-03-20", "2024-05-01"],
                       cpi=["2024-03-12", "2024-04-10", "2024-05-15"], nfp=["2024-03-08", "2024-04-05", "2024-05-03"])
        _random_cache(cache, 5, self.SYMBOLS, self.DAYS)
        write_filings(cache, "AAPL", [(ny("2024-05-02 16:30"), ["2.02"]), (ny("2024-03-14 11:00"), ["2.05"])])
        write_filings(cache, "MSFT", [(ny("2024-04-25 16:05"), ["2.02"])])

    def test_the_fixture_has_every_kind_of_verdict(self, tmp_path):
        self._setup(tmp_path)
        seen = " ".join(" ".join(r) for _, r, _ in self._decisions(tmp_path).values())
        for word in ("FOMC", "CPI", "NFP", "earnings", "8-K", "sentiment"):
            assert word in seen, word

    @pytest.mark.parametrize("cut", ["2024-03-13", "2024-04-09", "2024-05-01"])
    def test_whatever_is_added_after_a_day_no_decision_up_to_it_moves(self, tmp_path, cut):
        self._setup(tmp_path)
        before  = self._decisions(tmp_path)
        cut_day = pd.Timestamp(cut)
        after_close = cal.session_close(cut_day)
        # a flood of the worst possible news, and a filing, from one second after that close
        flood = [(f"late{i}", after_close + pd.Timedelta(seconds=1 + 3600 * i), -1.0, 1) for i in range(400)]
        for symbol in self.SYMBOLS:
            write_news(tmp_path, symbol, flood, append=True)
        write_filings(tmp_path, "MSFT", [(ny("2024-04-25 16:05"), ["2.02"]),
                                         (after_close + pd.Timedelta(seconds=1), ["2.05"])])
        after = self._decisions(tmp_path)
        past   = [k for k in before if pd.Timestamp(k[1]) <= cut_day]
        future = [k for k in before if pd.Timestamp(k[1]) > cut_day]
        assert all(before[k] == after[k] for k in past)
        assert any(before[k] != after[k] for k in future), "the flood must be able to change something"

    def test_truncating_the_cache_at_a_day_gives_the_same_decisions_up_to_it(self, tmp_path):
        """The other direction: decide with only what existed at the time."""
        full_dir, cut_dir = tmp_path / "full", tmp_path / "cut"
        self._setup(full_dir)
        cut_day = pd.Timestamp("2024-04-09")
        close   = cal.session_close(cut_day)
        write_calendar(cut_dir / "calendar.yaml", fomc=["2024-03-20", "2024-05-01"],
                       cpi=["2024-03-12", "2024-04-10", "2024-05-15"], nfp=["2024-03-08", "2024-04-05", "2024-05-03"])
        from data.news_feed import NewsFeed
        feed = NewsFeed.from_config(news_config(full_dir), offline=True)
        for symbol in self.SYMBOLS:
            rows  = feed.news(symbol, "2000-01-01", close)                  # only what was public by then
            score = make_filter(full_dir).scores.scores(symbol)
            write_news(cut_dir, symbol, [(r.id, r.available_at, score[r.id], r.n_symbols)
                                         for r in rows.itertuples()], through=str(close))
        write_filings(cut_dir, "AAPL", [(ny("2024-03-14 11:00"), ["2.05"])], fetched_at=str(close))
        write_filings(cut_dir, "MSFT", [], fetched_at=str(close))
        full, cut = self._decisions(full_dir), self._decisions(cut_dir)
        for key in full:
            if pd.Timestamp(key[1]) > cut_day:
                continue
            # the truncated cache cannot vouch for earnings still ahead, so that
            # rule abstains there; every verdict it does give must be the same
            if "earnings_calendar" in cut[key][2]:
                assert set(cut[key][1]) <= set(full[key][1])
            else:
                assert cut[key][:2] == full[key][:2], key


# ─────────────────────────────────────────────────────────────────────────────
# The whole back-test
# ─────────────────────────────────────────────────────────────────────────────

SYMS = ["SPY", "AAA", "BBB"]
N    = 300
DAYS = cal.sessions("2019-01-02", "2021-12-31")[:N]
OOS  = DAYS[240:]                       # the fold's out-of-sample bars (see _config)


def _bars(seed=3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = {}
    common = rng.normal(0.0005, 0.007, N)
    for s in SYMS:
        r = 0.6 * common + rng.normal(0.0002, 0.007, N)
        c = 100 * np.exp(np.cumsum(r))
        o = c * (1 + rng.normal(0, 0.002, N))
        frames[s] = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.004,
                                  "low": np.minimum(o, c) * 0.996, "close": c, "volume": 1e6}, index=DAYS)
    return pd.concat(frames, names=["symbol", "timestamp"])


def _config(cache, **news) -> dict:
    cfg = copy.deepcopy(load_config("config/settings.yaml"))
    cfg["hmm"].update({"regime_source": "constant", "constant_tier": "low"})
    cfg["backtest"].update({"train_window": 120, "test_window": 60, "step_size": 60, "feature_warmup": 170,
                            "simulate_stops": True, "simulate_circuit_breaker": True,
                            "sizing": "per_symbol", "initial_capital": 100_000})
    cfg["broker"]["symbols"] = list(SYMS)
    cfg["broker"]["sectors"] = {}
    cfg["risk"].update({"correlation_reject": 1.01, "correlation_reduce": 1.01, "max_single_position": 0.30})
    cfg["news"] = news_config(cache, **news)["news"]
    cfg["news"]["calendar"]["funds"] = ["SPY"]
    return cfg


def _fill_cache(cache) -> None:
    write_calendar(cache / "calendar.yaml",
                   fomc=[str(OOS[6].date()), str(OOS[33].date())],
                   cpi=[str(OOS[12].date()), str(OOS[41].date())],
                   nfp=[str(OOS[20].date()), str(OOS[50].date())])
    _random_cache(cache, 9, ["AAA", "BBB"], OOS)
    write_news(cache, "SPY", [])
    write_filings(cache, "AAA", [(cal.session_close(OOS[15]) + pd.Timedelta(minutes=5), ["2.02"]),
                                 (cal.session_open(OOS[27]) + pd.Timedelta(hours=1), ["2.05"])])
    write_filings(cache, "BBB", [(cal.session_open(OOS[44]) - pd.Timedelta(hours=2), ["2.02"])])


def _run(cfg, bars):
    res = Backtester(cfg, SYMS).run(bars, verbose=False)
    return res.combined_nav, res.metadata["filter_log"], res.metadata["fills"]


@pytest.fixture(scope="module")
def bars():
    return _bars()


@pytest.fixture(scope="module")
def baseline(bars, tmp_path_factory):
    cache = tmp_path_factory.mktemp("news_base")
    _fill_cache(cache)
    off      = _run(_config(cache, enabled=False), bars)
    shadow   = _run(_config(cache, enforce=False), bars)
    enforced = _run(_config(cache), bars)
    return {"off": off, "shadow": shadow, "enforced": enforced}


class TestInTheBacktest:
    def test_the_filter_really_stopped_entries(self, baseline):
        nav_off, _, fills_off = baseline["off"]
        nav_on, log, fills_on = baseline["enforced"]
        assert len(log) and log["enforced"].any()
        assert not nav_on.equals(nav_off)
        assert len(fills_on) != len(fills_off) or not np.allclose(fills_on["notional"], fills_off["notional"])
        kinds = " ".join(log["reasons"])
        for word in ("FOMC", "CPI", "NFP", "earnings", "8-K", "sentiment"):
            assert word in kinds, word

    def test_shadow_mode_is_the_unfiltered_run_to_the_cent(self, baseline):
        nav_off, log_off, fills_off = baseline["off"]
        nav_shadow, log_shadow, fills_shadow = baseline["shadow"]
        pd.testing.assert_series_equal(nav_shadow, nav_off)
        pd.testing.assert_frame_equal(fills_shadow, fills_off)
        assert len(log_off) == 0 and len(log_shadow) > 0
        assert not log_shadow["enforced"].any()

    def test_shadow_log_says_what_the_enforced_run_did_on_the_first_day_they_differ(self, baseline):
        log_shadow, log_on = baseline["shadow"][1], baseline["enforced"][1]
        first = log_on["decision"].min()
        key   = ["decision", "symbol", "action", "reasons"]
        assert (log_shadow[log_shadow["decision"] == first][key].reset_index(drop=True)
                .equals(log_on[log_on["decision"] == first][key].reset_index(drop=True)))

    @pytest.mark.parametrize("cut", [18, 30, 45])
    def test_news_added_after_a_bar_cannot_move_the_curve_up_to_it(self, bars, baseline, tmp_path, cut):
        nav_a, log_a, _ = baseline["enforced"]
        _fill_cache(tmp_path)
        cut_day = OOS[cut]
        close   = cal.session_close(cut_day)
        flood   = [(f"late{i}", close + pd.Timedelta(seconds=1 + 1800 * i), -1.0, 1) for i in range(1500)]
        for symbol in ("AAA", "BBB"):
            write_news(tmp_path, symbol, flood, append=True)
        write_filings(tmp_path, "BBB", [(cal.session_open(OOS[44]) - pd.Timedelta(hours=2), ["2.02"]),
                                        (close + pd.Timedelta(seconds=1), ["2.05"])])
        nav_b, log_b, _ = _run(_config(tmp_path), bars)

        # the decision at the close of `cut_day` trades at the next open and is marked at that
        # close: everything through the session after the cut must be identical
        through = OOS[cut + 1]
        pd.testing.assert_series_equal(nav_a[nav_a.index <= through], nav_b[nav_b.index <= through])
        day = str(cut_day.date())
        pd.testing.assert_frame_equal(log_a[log_a["decision"] <= day].reset_index(drop=True),
                                      log_b[log_b["decision"] <= day].reset_index(drop=True))
        assert not nav_a.equals(nav_b), "the flood must be able to change what comes after"

    def test_pooled_sizing_ignores_the_filter(self, bars, tmp_path):
        _fill_cache(tmp_path)
        cfg = _config(tmp_path)
        cfg["backtest"]["sizing"] = "pooled"
        bt = Backtester(cfg, SYMS)
        assert bt._entry_filter is None
        assert len(bt.run(bars, verbose=False).metadata["filter_log"]) == 0


def test_every_position_in_the_fills_log_is_closed_before_it_is_opened_again(baseline):
    """Stops, breaker exits and the end of a fold all leave a line: the log alone gives each position's life."""
    for name in ("off", "enforced"):
        fills = baseline[name][2]
        assert "fold" in set(fills["kind"])
        for symbol, g in fills.groupby("symbol", sort=False):
            qty = 0.0
            for f in g.itertuples():
                qty += f.qty if f.side == "buy" else -f.qty
                assert qty > -1e-6, (name, symbol, f.timestamp)
                if f.kind in ("stop", "breaker", "fold"):
                    assert abs(qty) < 1e-6, (name, symbol, f.timestamp, f.kind)
