"""
tests/test_news_filter.py
=========================
core/news_filter.py: when the entry filter stands in the way, when it stands
aside, and how the risk manager applies it.

Dates used throughout (New York, 2024): CPI at 08:30 and the FOMC statement
at 14:00 both fell on Wednesday June 12; July 4 was a Thursday; AAPL reported
after the close on Thursday May 2.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from core.news_filter import EntryFilter, FilterSettings, entry_blocked
from core.regime_strategies import Direction, Signal
from core.risk_manager import (
    CircuitBreakerLevel,
    PortfolioState,
    Position,
    RejectionReason,
    RiskManager,
)
from news_helpers import (
    make_filter,
    news_config,
    ny,
    write_calendar,
    write_earnings_calendar,
    write_filings,
    write_news,
)

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def cache(tmp_path):
    write_calendar(tmp_path / "calendar.yaml", fomc=["2024-06-12"], cpi=["2024-06-12"],
                   nfp=["2024-07-05"])
    return tmp_path


def verdict(flt: EntryFilter, symbol: str, exec_day: str, decision_day: str | None = None):
    """The filter's answer for an entry made in ``exec_day``, decided the session before."""
    from data import trading_calendar as cal
    decision = decision_day or cal.previous_session(exec_day)
    return flt.assess(symbol, decision, exec_day)


# ── settings ─────────────────────────────────────────────────────────────────

class TestSettings:
    def test_everything_is_off_by_default(self):
        s = FilterSettings.from_config({})
        assert not s.enabled and not s.enforce and not s.calendar_enabled and not s.sentiment_enabled
        assert EntryFilter.from_config({}) is None
        assert EntryFilter.from_config({"news": {"enabled": False, "calendar": {"enabled": True}}}) is None

    def test_the_shipped_settings_keep_it_off(self):
        import main as main_mod
        for name in ("settings.yaml", "settings_small.yaml"):
            cfg = main_mod.load_config(str(ROOT / "config" / name))
            s   = FilterSettings.from_config(cfg)
            assert not s.enabled and not s.enforce, name
            assert not s.calendar_enabled and not s.sentiment_enabled, name
            assert EntryFilter.from_config(cfg) is None

    def test_an_unknown_action_is_refused(self):
        with pytest.raises(ValueError, match="news.action"):
            FilterSettings.from_config({"news": {"action": "sell_everything"}})

    def test_a_disabled_filter_allows_everything(self, cache):
        flt = make_filter(cache, enabled=False)
        assert not verdict(flt, "SPY", "2024-06-12").hit


# ── scheduled macro events ───────────────────────────────────────────────────

class TestMacroWindows:
    def test_an_event_out_during_the_session_stops_that_sessions_entry(self, cache):
        flt = make_filter(cache, calendar={"cpi": {"before": 0}, "nfp": {"before": 0}})
        hit = verdict(flt, "SPY", "2024-06-12")
        assert hit.action == "block" and hit.reasons == ["FOMC later this session"]
        assert not verdict(flt, "SPY", "2024-06-11").hit         # the day before is not "before"
        assert not verdict(flt, "SPY", "2024-06-13").hit         # after: 0

    def test_after_stops_the_next_sessions_entry(self, cache):
        flt = make_filter(cache, calendar={"fomc": {"before": 0, "after": 1},
                                           "cpi": {"before": 0}, "nfp": {"before": 0}})
        assert not verdict(flt, "SPY", "2024-06-12").hit
        assert verdict(flt, "SPY", "2024-06-13").reasons == ["FOMC 1 session ago"]
        assert not verdict(flt, "SPY", "2024-06-14").hit

    def test_an_event_out_before_the_bell_stops_the_session_before(self, cache):
        flt = make_filter(cache, calendar={"fomc": {"before": 0}, "nfp": {"before": 0}})
        assert verdict(flt, "SPY", "2024-06-11").reasons == ["CPI in 1 session"]
        assert not verdict(flt, "SPY", "2024-06-12").hit         # that open already has the number
        assert not verdict(flt, "SPY", "2024-06-10").hit

    def test_after_on_a_pre_market_event_is_the_open_that_trades_on_it(self, cache):
        flt = make_filter(cache, calendar={"fomc": {"before": 0}, "nfp": {"before": 0},
                                           "cpi": {"before": 0, "after": 1}})
        assert verdict(flt, "SPY", "2024-06-12").reasons == ["CPI before this open"]
        assert not verdict(flt, "SPY", "2024-06-13").hit

    def test_wider_windows(self, cache):
        flt = make_filter(cache, calendar={"fomc": {"before": 0}, "nfp": {"before": 0},
                                           "cpi": {"before": 2, "after": 2}})
        hits = [d for d in ("2024-06-07", "2024-06-10", "2024-06-11", "2024-06-12", "2024-06-13", "2024-06-14")
                if verdict(flt, "SPY", d).hit]
        assert hits == ["2024-06-10", "2024-06-11", "2024-06-12", "2024-06-13"]

    def test_sessions_not_days_across_a_holiday(self, cache):
        flt = make_filter(cache, calendar={"fomc": {"before": 0}, "cpi": {"before": 0}})
        # payrolls on Friday July 5; Thursday July 4 is closed: the session before is Wednesday
        assert verdict(flt, "SPY", "2024-07-03").reasons == ["NFP in 1 session"]
        assert not verdict(flt, "SPY", "2024-07-02").hit

    def test_both_events_of_one_day_are_named(self, cache):
        hit = verdict(make_filter(cache), "AAPL", "2024-06-12")
        assert hit.reasons == ["FOMC later this session"]
        assert verdict(make_filter(cache), "AAPL", "2024-06-11").reasons == ["CPI in 1 session"]

    def test_past_the_calendars_last_day_the_rule_stands_aside(self, tmp_path):
        write_calendar(tmp_path / "calendar.yaml", fomc=["2024-06-12"], valid_through="2024-06-11")
        out = verdict(make_filter(tmp_path, sentiment={"enabled": False}), "SPY", "2024-06-12")
        assert not out.hit and out.unavailable == ["calendar_file"]

    def test_a_missing_calendar_file_blocks_nothing(self, tmp_path):
        out = verdict(make_filter(tmp_path, calendar_file=tmp_path / "nowhere.yaml"), "SPY", "2024-06-12")
        assert not out.hit and "calendar_file" in out.unavailable


# ── earnings ─────────────────────────────────────────────────────────────────

def _earnings_only(cache, **window):
    return make_filter(cache, calendar={"fomc": {"before": 0}, "cpi": {"before": 0}, "nfp": {"before": 0},
                                        "earnings": window or {"before": 1, "after": 1},
                                        "sec_8k": {"after": 0}}, sentiment={"enabled": False})


class TestEarnings:
    def test_results_after_the_close(self, cache):
        write_filings(cache, "AAPL", [(ny("2024-05-02 16:30"), ["2.02", "9.01"])])
        flt = _earnings_only(cache)
        assert not verdict(flt, "AAPL", "2024-05-01").hit
        assert verdict(flt, "AAPL", "2024-05-02").reasons == ["AAPL earnings in 1 session"]
        assert verdict(flt, "AAPL", "2024-05-03").reasons == ["AAPL earnings before this open"]
        assert not verdict(flt, "AAPL", "2024-05-06").hit

    def test_results_before_the_bell(self, cache):
        write_filings(cache, "AAPL", [(ny("2024-05-02 07:00"), ["2.02"])])
        flt = _earnings_only(cache)
        assert verdict(flt, "AAPL", "2024-05-01").reasons == ["AAPL earnings in 1 session"]
        assert verdict(flt, "AAPL", "2024-05-02").reasons == ["AAPL earnings before this open"]
        assert not verdict(flt, "AAPL", "2024-05-03").hit

    def test_results_during_the_session(self, cache):
        write_filings(cache, "AAPL", [(ny("2024-05-02 11:00"), ["2.02"])])
        flt = _earnings_only(cache)
        assert verdict(flt, "AAPL", "2024-05-02").reasons == ["AAPL earnings later this session"]
        assert verdict(flt, "AAPL", "2024-05-03").reasons == ["AAPL earnings 1 session ago"]
        assert not verdict(flt, "AAPL", "2024-05-01").hit

    def test_it_is_that_companys_business_only(self, cache):
        write_filings(cache, "AAPL", [(ny("2024-05-02 16:30"), ["2.02"])])
        write_filings(cache, "MSFT", [])
        flt = _earnings_only(cache)
        assert not verdict(flt, "MSFT", "2024-05-02").hit
        assert not verdict(flt, "SPY", "2024-05-02").hit and verdict(flt, "SPY", "2024-05-02").unavailable == []

    def test_live_without_a_calendar_ahead_the_rule_stands_aside(self, cache):
        # SEC read on the morning of May 1: it cannot know that results are due on the 2nd
        write_filings(cache, "AAPL", [], fetched_at="2024-05-01 13:35")
        out = verdict(_earnings_only(cache), "AAPL", "2024-05-02")
        assert not out.hit and out.unavailable == ["earnings_calendar"]

    def test_live_with_the_calendar_ahead(self, cache):
        write_filings(cache, "AAPL", [], fetched_at="2024-05-01 21:30")
        write_earnings_calendar(cache, "AAPL", [("2024-05-02", "amc")], "2024-04-24", "2024-06-15",
                                fetched_at="2024-05-01 21:30")
        flt = _earnings_only(cache)
        assert verdict(flt, "AAPL", "2024-05-02").reasons == ["AAPL earnings in 1 session"]
        assert not verdict(flt, "AAPL", "2024-05-01").hit

    def test_a_calendar_read_too_long_ago_is_not_trusted(self, cache):
        write_filings(cache, "AAPL", [], fetched_at="2024-05-01 21:30")
        write_earnings_calendar(cache, "AAPL", [("2024-05-02", "amc")], "2024-04-10", "2024-06-15",
                                fetched_at="2024-04-20 12:00")
        out = verdict(_earnings_only(cache), "AAPL", "2024-05-02")
        assert not out.hit and out.unavailable == ["earnings_calendar"]

    def test_a_date_without_an_hour_stops_both_candidates(self, cache):
        write_filings(cache, "AAPL", [], fetched_at="2024-05-01 21:30")
        write_earnings_calendar(cache, "AAPL", [("2024-05-02", "")], "2024-04-24", "2024-06-15",
                                fetched_at="2024-04-30 21:30")
        flt = _earnings_only(cache, before=1, after=0)
        write_filings(cache, "AAPL", [], fetched_at="2024-04-30 21:30")
        assert verdict(flt, "AAPL", "2024-05-01").hit           # if it is before the bell on the 2nd
        write_filings(cache, "AAPL", [], fetched_at="2024-05-01 21:30")
        write_earnings_calendar(cache, "AAPL", [("2024-05-02", "")], "2024-04-24", "2024-06-15",
                                fetched_at="2024-05-01 21:30")
        flt = _earnings_only(cache, before=1, after=0)
        assert verdict(flt, "AAPL", "2024-05-02").hit           # if it is after the close on the 2nd

    def test_an_amended_filing_is_not_a_second_release(self, cache):
        import json
        path = cache / "edgar" / "AAPL.json"
        write_filings(cache, "AAPL", [(ny("2024-05-02 16:30"), ["2.02"])])
        data = json.loads(path.read_text())
        data["filings"].append({"form": "8-K/A", "accepted": ny("2024-05-20 10:00").isoformat(),
                                "items": ["2.02"]})
        path.write_text(json.dumps(data))
        assert not verdict(_earnings_only(cache), "AAPL", "2024-05-20").hit


# ── material filings ─────────────────────────────────────────────────────────

def _filings_only(cache, after=2):
    return make_filter(cache, calendar={"fomc": {"before": 0}, "cpi": {"before": 0}, "nfp": {"before": 0},
                                        "earnings": {"before": 0, "after": 0},
                                        "sec_8k": {"after": after, "items": ["2.05", "4.02"]}},
                       sentiment={"enabled": False})


class TestFilings:
    def test_blocks_the_next_decisions_after_it_is_public(self, cache):
        # accepted Tuesday at 10:00: public before that day's close
        write_filings(cache, "META", [(ny("2024-02-13 10:00"), ["2.05"])])
        flt  = _filings_only(cache)
        days = [d for d in ("2024-02-12", "2024-02-13", "2024-02-14", "2024-02-15")
                if flt.assess("META", d).hit]
        assert days == ["2024-02-13", "2024-02-14"]
        assert "8-K 2.05" in flt.assess("META", "2024-02-13").reasons[0]

    def test_a_filing_after_the_close_cannot_touch_that_days_decision(self, cache):
        write_filings(cache, "META", [(ny("2024-02-13 16:30"), ["2.05"])])
        flt = _filings_only(cache)
        assert not flt.assess("META", "2024-02-13").hit          # decided at 16:00, filed at 16:30
        assert flt.assess("META", "2024-02-14").hit and flt.assess("META", "2024-02-15").hit
        assert not flt.assess("META", "2024-02-16").hit

    def test_a_weekend_filing_counts_from_monday(self, cache):
        write_filings(cache, "META", [(ny("2024-02-10 16:05"), ["4.02"])])
        flt = _filings_only(cache, after=1)
        assert not flt.assess("META", "2024-02-09").hit
        assert flt.assess("META", "2024-02-12").hit and not flt.assess("META", "2024-02-13").hit

    def test_routine_items_are_ignored(self, cache):
        write_filings(cache, "META", [(ny("2024-02-13 10:00"), ["5.02", "9.01"])])
        assert not _filings_only(cache).assess("META", "2024-02-13").hit

    def test_sec_not_read_since_the_cut_off_means_no_verdict(self, cache):
        write_filings(cache, "META", [(ny("2024-02-13 10:00"), ["2.05"])], fetched_at="2024-02-13 15:00")
        out = _filings_only(cache).assess("META", "2024-02-13")        # cut-off 21:00 UTC, read at 15:00
        assert not out.hit and out.unavailable == ["sec_edgar"]

    def test_sec_never_read(self, cache):
        out = _filings_only(cache).assess("META", "2024-02-13")
        assert not out.hit and out.unavailable == ["sec_edgar"]

    def test_funds_file_nothing(self, cache):
        out = _filings_only(cache).assess("SPY", "2024-02-13")
        assert not out.hit and out.unavailable == []


# ── sentiment ────────────────────────────────────────────────────────────────

def _sentiment_only(cache, **sent):
    return make_filter(cache, calendar={"enabled": False}, sentiment=sent or {})


# decision Tuesday June 11 2024: the cut-off is 16:00 New York = 20:00 UTC
CUT = pd.Timestamp("2024-06-11 20:00", tz="UTC")


class TestSentiment:
    def test_strongly_negative_news_blocks(self, cache):
        write_news(cache, "AAPL", [(1, "2024-06-11 10:00", -0.9, 1), (2, "2024-06-11 12:00", -0.5, 2),
                                   (3, "2024-06-11 19:59", 0.2, 1)])
        out = _sentiment_only(cache).assess("AAPL", "2024-06-11")
        assert out.action == "block" and out.reasons == ["sentiment -0.40 over 3 headlines in 24h"]

    def test_the_threshold_is_inclusive_and_fixed(self, cache):
        write_news(cache, "AAPL", [(1, "2024-06-11 10:00", -0.3, 1), (2, "2024-06-11 12:00", -0.3, 1),
                                   (3, "2024-06-11 13:00", -0.3, 1)])
        assert _sentiment_only(cache).assess("AAPL", "2024-06-11").hit
        write_news(cache, "AAPL", [(1, "2024-06-11 10:00", -0.29, 1), (2, "2024-06-11 12:00", -0.29, 1),
                                   (3, "2024-06-11 13:00", -0.29, 1)])
        assert not _sentiment_only(cache).assess("AAPL", "2024-06-11").hit

    def test_too_few_headlines_is_no_verdict(self, cache):
        write_news(cache, "AAPL", [(1, "2024-06-11 10:00", -0.9, 1), (2, "2024-06-11 12:00", -0.9, 1)])
        out = _sentiment_only(cache).assess("AAPL", "2024-06-11")
        assert not out.hit and out.unavailable == []

    def test_only_the_24_hours_before_the_close_count(self, cache):
        write_news(cache, "AAPL", [
            (1, "2024-06-10 19:59:59", -1.0, 1),      # a second too old
            (2, "2024-06-10 20:00:00", -0.6, 1),      # first instant of the window
            (3, "2024-06-11 12:00:00", -0.6, 1),
            (4, "2024-06-11 19:59:59", -0.6, 1),      # last instant
            (5, "2024-06-11 20:00:00", +1.0, 1),      # the close itself: not before it
            (6, "2024-06-11 22:00:00", +1.0, 1),      # after the close
        ])
        flt = _sentiment_only(cache)
        assert flt.sentiment("AAPL", CUT) == (pytest.approx(-0.6), 3, True)
        assert flt.assess("AAPL", "2024-06-11").hit

    def test_articles_about_many_companies_are_not_about_this_one(self, cache):
        write_news(cache, "AAPL", [(1, "2024-06-11 10:00", -0.9, 4), (2, "2024-06-11 11:00", -0.9, 9),
                                   (3, "2024-06-11 12:00", -0.9, 1), (4, "2024-06-11 13:00", -0.9, 3)])
        mean, n, complete = _sentiment_only(cache).sentiment("AAPL", CUT)
        assert n == 2 and complete
        assert not _sentiment_only(cache).assess("AAPL", "2024-06-11").hit       # 2 < min_items

    def test_a_headline_without_a_score_silences_the_rule(self, cache):
        write_news(cache, "AAPL", [(1, "2024-06-11 10:00", -0.9, 1), (2, "2024-06-11 11:00", -0.9, 1),
                                   (3, "2024-06-11 12:00", None, 1)])
        out = _sentiment_only(cache).assess("AAPL", "2024-06-11")
        assert not out.hit and out.unavailable == ["news_sentiment"]

    def test_a_cache_that_does_not_reach_the_cut_off_silences_the_rule(self, cache):
        rows = [(i, "2024-06-11 10:00", -0.9, 1) for i in range(3)]
        write_news(cache, "AAPL", rows, through="2024-06-11 19:00")
        out = _sentiment_only(cache).assess("AAPL", "2024-06-11")
        assert not out.hit and out.unavailable == ["news_sentiment"]
        write_news(cache, "AAPL", rows, since="2024-06-11 00:00")              # starts inside the window
        assert _sentiment_only(cache).assess("AAPL", "2024-06-11").unavailable == ["news_sentiment"]

    def test_no_news_at_all_is_not_bad_news(self, cache):
        write_news(cache, "AAPL", [])
        out = _sentiment_only(cache).assess("AAPL", "2024-06-11")
        assert not out.hit and out.unavailable == []

    def test_good_news_never_adds_anything(self, cache):
        write_news(cache, "AAPL", [(i, "2024-06-11 10:00", 0.95, 1) for i in range(5)])
        out = _sentiment_only(cache).assess("AAPL", "2024-06-11")
        assert out.action == "allow" and out.size_mult == 1.0


# ── annotate: what reaches the risk manager ──────────────────────────────────

def _signal(symbol="AAPL", price=100.0, stop=96.0, metadata=None) -> Signal:
    return Signal(symbol=symbol, direction=Direction.LONG, confidence=0.8, entry_price=price,
                  stop_loss=stop, take_profit=None, position_size_pct=0.95, leverage=1.0,
                  regime_id=0, regime_name="BULL", regime_probability=0.8,
                  timestamp=pd.Timestamp("2024-06-11"), reasoning="", strategy_name="LowVolBull",
                  metadata={"vol_tier": "LOW", **(metadata or {})})


class TestAnnotate:
    def test_enforced_block_is_written_into_the_signal(self, cache):
        sigs = [_signal("AAPL"), _signal("SPY")]
        rows = make_filter(cache).annotate(sigs, "2024-06-11", held=["SPY"])
        assert all(entry_blocked(s) for s in sigs)                 # the FOMC is market-wide
        assert sigs[0].metadata["news_filter"]["reason"] == "FOMC later this session"
        assert [(r["symbol"], r["action"], r["enforced"], r["held"]) for r in rows] == [
            ("AAPL", "block", True, False), ("SPY", "block", True, True)]
        assert rows[0]["decision"] == "2024-06-11" and rows[0]["exec_session"] == "2024-06-12"

    def test_shadow_mode_only_logs(self, cache):
        sig  = _signal("AAPL")
        rows = make_filter(cache, enforce=False).annotate([sig], "2024-06-11")
        meta = sig.metadata["news_filter"]
        assert not entry_blocked(sig) and meta["action"] == "allow" and meta["would"] == "block"
        assert rows[0]["action"] == "block" and rows[0]["enforced"] is False

    def test_a_quiet_day_leaves_no_row(self, cache):
        sig = _signal("SPY")
        assert make_filter(cache, sentiment={"enabled": False}).annotate([sig], "2024-06-17") == []
        assert sig.metadata["news_filter"]["action"] == "allow"

    def test_scale_carries_the_multiplier(self, cache):
        sig = _signal("SPY")
        make_filter(cache, action="scale", scale_mult=0.4).annotate([sig], "2024-06-11")
        assert sig.metadata["news_filter"]["action"] == "scale" and sig.metadata["news_filter"]["mult"] == 0.4
        assert not entry_blocked(sig)

    def test_a_filter_that_breaks_leaves_the_signal_alone(self, cache, monkeypatch):
        flt = make_filter(cache)
        monkeypatch.setattr(flt, "assess", lambda *a, **k: 1 / 0)
        sig  = _signal("SPY")
        rows = flt.annotate([sig], "2024-06-11")
        assert sig.metadata["news_filter"]["action"] == "allow"
        assert rows[0]["unavailable"] == "filter_error" and rows[0]["action"] == "allow"

    def test_upcoming_names_the_sessions_it_would_stop(self, cache):
        write_filings(cache, "AAPL", [(ny("2024-06-13 16:30"), ["2.02"])])
        up = make_filter(cache).upcoming("2024-06-10", sessions=5, symbols=["AAPL", "SPY"])
        got = [(r["kind"], r["symbol"], r["session"], r["blocks"]) for r in up]
        assert got == [("cpi", None, "2024-06-12", ["2024-06-11"]),
                       ("fomc", None, "2024-06-12", ["2024-06-12"]),
                       ("earnings", "AAPL", "2024-06-14", ["2024-06-13", "2024-06-14"])]


# ── the risk manager applies it — to entries only ────────────────────────────

def _state(positions=None, equity=1_000.0) -> PortfolioState:
    positions = positions or {}
    held = sum(p.current_value for p in positions.values())
    return PortfolioState(
        equity=equity, cash=equity - held, buying_power=equity - held, positions=positions,
        daily_pnl=0.0, weekly_pnl=0.0, peak_equity=equity, daily_open_equity=equity,
        weekly_open_equity=equity, drawdown_from_peak=0.0,
        circuit_breaker_status=CircuitBreakerLevel.NONE, flicker_rate=0.0, daily_trades_count=0,
        timestamp=pd.Timestamp("2024-06-12 14:30"),
    )


def _held(symbol, value, price=100.0) -> Position:
    return Position(symbol=symbol, shares=value / price, entry_price=price, stop_loss=price * 0.96,
                    current_price=price, entry_time=pd.Timestamp("2024-05-01"))


class _FreshRiskManager:
    """A new RiskManager per decision: its duplicate guard refuses one symbol twice in 60 s."""

    @staticmethod
    def validate_signal(signal, state):
        return RiskManager({"risk": {"max_exposure": 0.98, "max_single_position": 0.33,
                                     "max_leverage": 1.0, "min_position_usd": 5, "max_concurrent": 3},
                            "hmm": {}, "strategy": {"low_vol_leverage": 1.0}}).validate_signal(signal, state)


@pytest.fixture
def rm(tmp_path, monkeypatch):
    import core.risk_manager as rm_mod
    monkeypatch.setattr(rm_mod, "_HALT_LOCK_FILE", tmp_path / "trading_halted.lock")
    return _FreshRiskManager()


BLOCK = {"news_filter": {"action": "block", "mult": 0.0, "reason": "FOMC later this session"}}
SCALE = {"news_filter": {"action": "scale", "mult": 0.5, "reason": "sentiment -0.40 over 3 headlines"}}


class TestRiskManagerAppliesIt:
    def test_a_blocked_entry_is_refused_with_its_reason(self, rm):
        d = rm.validate_signal(_signal(metadata=BLOCK), _state())
        assert not d.approved and d.rejection_code is RejectionReason.NEWS_FILTER
        assert "FOMC later this session" in d.rejection_reason

    def test_a_blocked_add_is_refused_too(self, rm):
        d = rm.validate_signal(_signal(metadata=BLOCK), _state({"AAPL": _held("AAPL", 50.0)}))
        assert not d.approved and d.rejection_code is RejectionReason.NEWS_FILTER

    def test_an_order_that_sells_is_never_held_up(self, rm):
        # held 400 of a 1000 book; the sizing wants ~167: a reduction
        d = rm.validate_signal(_signal(metadata=BLOCK), _state({"AAPL": _held("AAPL", 400.0)}))
        assert d.approved and d.risk_metrics["is_reduction"]

    def test_a_close_is_never_held_up(self, rm):
        import dataclasses
        flat = dataclasses.replace(_signal(metadata=BLOCK), direction=Direction.FLAT)
        assert rm.validate_signal(flat, _state({"AAPL": _held("AAPL", 400.0)})).approved

    def test_no_verdict_no_change(self, rm):
        plain = rm.validate_signal(_signal(), _state())
        allow = rm.validate_signal(
            _signal(metadata={"news_filter": {"action": "allow", "mult": 1.0, "reason": "", "would": "block"}}),
            _state())
        assert plain.approved and allow.approved
        assert plain.risk_metrics["size_pct"] == allow.risk_metrics["size_pct"]

    def test_scale_halves_a_new_entry(self, rm):
        full = rm.validate_signal(_signal(), _state()).risk_metrics["size_pct"]
        half = rm.validate_signal(_signal(metadata=SCALE), _state())
        assert half.approved and half.risk_metrics["size_pct"] == pytest.approx(full * 0.5)
        assert any("News filter" in m for m in half.modifications)

    def test_scale_never_turns_an_add_into_a_sale(self, rm):
        full   = rm.validate_signal(_signal(), _state()).risk_metrics["size_pct"]      # ≈ 16.7% of NAV
        held   = {"AAPL": _held("AAPL", 1_000.0 * full * 0.8)}                          # 80% of the target held
        scaled = rm.validate_signal(_signal(metadata=SCALE), _state(held))
        assert scaled.approved and not scaled.risk_metrics["is_reduction"]
        assert scaled.risk_metrics["position_value"] == pytest.approx(1_000.0 * full * 0.8)   # stays put

    def test_scale_leaves_a_genuine_reduction_exactly_as_it_was(self, rm):
        held  = {"AAPL": _held("AAPL", 400.0)}
        plain = rm.validate_signal(_signal(), _state(held))
        news  = rm.validate_signal(_signal(metadata=SCALE), _state(held))
        assert plain.risk_metrics["is_reduction"] and news.risk_metrics["is_reduction"]
        assert plain.risk_metrics["size_pct"] == news.risk_metrics["size_pct"]
