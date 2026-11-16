"""
tests/test_news_live.py
=======================
The news / event filter in the LIVE loop (main.py), on Telegram and in the
dashboard's API.

What must hold whatever the news sources do:

* the session plan asks the filter once, and an entry it refuses gets no slot;
* in shadow mode nothing changes but the log;
* a filter that breaks, or a source that is down, leaves the signals alone
  and is reported — in the log, the event feed and on Telegram;
* nothing on the way OUT of a position (stops, the trailing ratchet, forced
  closes, the circuit breaker) goes anywhere near it.
"""
from __future__ import annotations

import collections
import inspect
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

import main
import monitoring.web_dashboard as web
from core.news_filter import entry_blocked
from core.regime_strategies import StopPolicy
from monitoring.telegram_notifier import TelegramNotifier, render_news
from news_helpers import make_filter, write_calendar, write_filings

SYMS = ["SPY", "GOOGL"]
DAY1 = pd.Timestamp("2026-09-29")          # the decision bar (a Tuesday)
DAY2 = pd.Timestamp("2026-09-30")          # the session the orders go out in


def _bar(sym, day, close):
    return {"symbol": sym, "timestamp": day + pd.Timedelta(hours=4), "open": close, "high": close,
            "low": close, "close": close, "volume": 1_000.0}


@pytest.fixture
def verdicts(monkeypatch):
    """Every row the bot would append to logs/news_filter.jsonl — captured, never written."""
    rows = []
    monkeypatch.setattr(web, "append_news_filter", lambda row, *a, **k: rows.append(row))
    return rows


@pytest.fixture
def bot(monkeypatch, verdicts):
    monkeypatch.setattr(main, "_is_market_hours", lambda: True)
    monkeypatch.setattr(main, "_ny_today", lambda: DAY2)
    b = object.__new__(main.LiveTrader)
    b.symbols, b.dry_run, b.config = SYMS, True, {}
    b._broker_cfg  = {"timeframe": "1Day"}
    b._bar_buffers = {s: collections.deque(maxlen=main._BAR_BUFFER_SIZE) for s in SYMS}
    for s in SYMS:
        for d in pd.bdate_range(end=DAY1, periods=main._FEATURE_MIN_BARS):
            b._bar_buffers[s].append({**_bar(s, d, 100.0), "timestamp": d})
    b._current_regime_state, b._last_regime_name, b._regime_asof = None, "UNKNOWN", None
    b._day_signals, b._gap_logged, b._planned_slots, b._stop_outs = {}, set(), None, {}
    b._stop_policy, b._signals_paused, b._bar_count = StopPolicy(), False, 0
    b._recent_events = collections.deque(maxlen=50)
    b._entry_filter = b._news_feed = b._news_scorer = None
    b._news_rows, b._news_status, b._news_ok, b._news_warned = collections.deque(maxlen=100), {}, {}, set()
    b._shutdown = SimpleNamespace(is_set=lambda: True, wait=lambda t: None)
    b.telegram = MagicMock()
    b.position_tracker = MagicMock()
    b.position_tracker.positions = {}
    b.position_tracker.get_notionals.return_value = {}
    b.hmm_engine = MagicMock(is_flickering=MagicMock(return_value=False))
    for name in ("_roll_session_counters", "_update_trailing_stops", "_check_circuit_breaker",
                 "_refresh_dashboard", "_save_snapshot_now", "_retrain_weekly"):
        setattr(b, name, MagicMock())
    b._should_retrain = MagicMock(return_value=False)

    def _regime(primary, bars_df=None):
        b._current_regime_state = SimpleNamespace(is_confirmed=True)
        b._last_regime_name = "BULL"
        return True
    b._update_market_regime = _regime
    b.orchestrator = SimpleNamespace(generate_signals=lambda symbols, bars_by_symbol, regime_state, is_flickering: [
        SimpleNamespace(symbol=symbols[0], stop_loss=90.0, direction="LONG", position_size_pct=0.10)])
    b._execute_signals = MagicMock()
    return b


@pytest.fixture
def cache(tmp_path):
    """The FOMC statement is on DAY2: with `before: 1` nothing is bought that morning."""
    write_calendar(tmp_path / "calendar.yaml", fomc=[str(DAY2.date())])
    write_filings(tmp_path, "GOOGL", [])
    return tmp_path


def _poll(bot, times=1):
    for _ in range(times):
        for s in SYMS:
            bot._process_bar(_bar(s, DAY2, 101.0))


def _sent_signals(bot):
    return [sig for call in bot._execute_signals.call_args_list for sig in call.args[0]]


# ── the session plan ─────────────────────────────────────────────────────────

class TestSessionPlan:
    def test_off_by_default_nothing_is_asked_and_nothing_is_marked(self, bot, verdicts):
        _poll(bot)
        assert bot._planned_slots == (DAY2, 2)
        assert all(not hasattr(s, "metadata") for s in _sent_signals(bot))
        assert verdicts == [] and not bot.telegram.notify_news_filter.called
        assert bot._news_block() == {"enabled": False}

    def test_an_enforced_block_takes_the_slot_away_and_marks_the_signal(self, bot, cache, verdicts):
        bot._entry_filter = make_filter(cache, sentiment={"enabled": False})
        _poll(bot, times=3)                                       # three polls of the same session
        assert bot._planned_slots == (DAY2, 0)
        sent = _sent_signals(bot)
        assert len(sent) == 6 and all(entry_blocked(s) for s in sent)       # the RiskManager refuses them
        assert sent[0].metadata["news_filter"]["reason"] == "FOMC later this session"
        # judged once per session, not once per poll
        assert [(r["symbol"], r["action"], r["enforced"]) for r in verdicts] == [
            ("SPY", "block", True), ("GOOGL", "block", True)]
        assert verdicts[0]["decision"] == "2026-09-29" and verdicts[0]["exec_session"] == "2026-09-30"
        assert bot.telegram.notify_news_filter.call_count == 2
        assert [e["kind"] for e in bot._recent_events] == ["news", "news"]
        assert "held back" in bot._recent_events[0]["text"]

    def test_shadow_mode_changes_nothing_but_the_log(self, bot, cache, verdicts):
        bot._entry_filter = make_filter(cache, enforce=False, sentiment={"enabled": False})
        _poll(bot)
        assert bot._planned_slots == (DAY2, 2)                    # both keep their slot
        sent = _sent_signals(bot)
        assert not any(entry_blocked(s) for s in sent)
        assert sent[0].metadata["news_filter"] == {"action": "allow", "mult": 1.0,
                                                   "reason": "FOMC later this session", "would": "block"}
        assert [r["enforced"] for r in verdicts] == [False, False]
        kwargs = bot.telegram.notify_news_filter.call_args.kwargs
        assert kwargs["enforced"] is False and kwargs["action"] == "block"
        assert "shadow" in bot._recent_events[0]["text"]

    def test_a_held_symbol_keeps_its_slot_its_add_is_what_is_refused(self, bot, cache, verdicts):
        bot._entry_filter = make_filter(cache, sentiment={"enabled": False})
        bot.position_tracker.positions = {"SPY": SimpleNamespace(qty=5.0)}
        bot.position_tracker.get_notionals.return_value = {"SPY": 500.0}
        _poll(bot)
        assert bot._planned_slots == (DAY2, 1)                    # SPY held; GOOGL sits out
        assert [(r["symbol"], r["held"]) for r in verdicts] == [("SPY", True), ("GOOGL", False)]
        assert bot.telegram.notify_news_filter.call_args_list[0].kwargs["held"] is True

    def test_a_quiet_session_is_untouched(self, bot, tmp_path, verdicts):
        write_calendar(tmp_path / "calendar.yaml", fomc=["2026-10-28"])
        write_filings(tmp_path, "GOOGL", [])
        bot._entry_filter = make_filter(tmp_path, sentiment={"enabled": False})
        _poll(bot)
        assert bot._planned_slots == (DAY2, 2) and verdicts == []
        assert not bot.telegram.notify_news_filter.called

    def test_a_filter_that_raises_leaves_the_signals_alone(self, bot, cache, verdicts):
        flt = make_filter(cache, sentiment={"enabled": False})
        flt.annotate = MagicMock(side_effect=RuntimeError("cache on fire"))
        bot._entry_filter = flt
        _poll(bot)
        assert bot._planned_slots == (DAY2, 2)
        assert bot._execute_signals.call_count == 2
        assert all(not hasattr(s, "metadata") for s in _sent_signals(bot))

    def test_a_source_that_cannot_vouch_is_said_once_and_blocks_nothing(self, bot, tmp_path, verdicts, caplog):
        write_calendar(tmp_path / "calendar.yaml", fomc=[str(DAY2.date())], valid_through="2026-01-01")
        write_filings(tmp_path, "GOOGL", [])
        bot._entry_filter = make_filter(tmp_path, sentiment={"enabled": False})
        with caplog.at_level("WARNING"):
            _poll(bot, times=2)
        assert bot._planned_slots == (DAY2, 2)
        assert {r["unavailable"] for r in verdicts} == {"calendar_file"}
        assert not bot.telegram.notify_news_filter.called
        assert sum("calendar_file could not vouch" in r.message for r in caplog.records) == 1


# ── sources going down and coming back ───────────────────────────────────────

class TestSources:
    DOWN = {"alpaca_news": {"configured": True, "ok": False, "error": "HTTP 500"}}
    UP   = {"alpaca_news": {"configured": True, "ok": True, "error": ""}}

    def test_down_is_said_once_and_so_is_back(self, bot, caplog):
        need = {"alpaca_news"}
        with caplog.at_level("WARNING"):
            bot._note_news_status(self.DOWN, need)
            bot._note_news_status(self.DOWN, need)                 # still down: not said again
        bot._note_news_status(self.UP, need)
        bot._note_news_status(self.UP, need)
        calls = [c.args for c in bot.telegram.notify_news_source.call_args_list]
        assert calls == [("alpaca_news", False, "HTTP 500"), ("alpaca_news", True, "")]
        assert sum("is DOWN" in r.message for r in caplog.records) == 1
        assert [e["text"] for e in bot._recent_events] == ["source alpaca_news down: HTTP 500",
                                                           "source alpaca_news is back"]

    def test_a_source_nobody_needs_is_not_news(self, bot):
        bot._note_news_status({"finnhub": {"configured": False, "ok": None, "error": "not configured"}}, set())
        assert not bot.telegram.notify_news_source.called

    def test_a_missing_credential_is_reported_as_such(self, bot):
        bot._note_news_status({"finnhub": {"configured": False, "ok": None, "error": ""}}, {"finnhub"})
        assert bot.telegram.notify_news_source.call_args.args == ("finnhub", False, "not configured")

    def test_the_refresh_thread_survives_anything(self, bot, cache):
        bot._entry_filter = make_filter(cache, sentiment={"enabled": False})
        bot._news_feed = MagicMock()
        bot._news_feed.refresh.side_effect = RuntimeError("the internet is gone")
        bot._refresh_news_once()                                   # must not raise

    def test_only_the_sources_the_rules_need_are_asked(self, bot, cache):
        flt = make_filter(cache, sentiment={"enabled": False})
        bot._entry_filter, bot._news_feed = flt, MagicMock()
        bot._news_feed.refresh.return_value = {}
        bot._refresh_news_once()
        assert bot._news_feed.refresh.call_args.kwargs["sources"] == ["sec_edgar", "finnhub"]
        assert flt.sources_needed(["SPY"]) == {"calendar_file"}            # a fund: no company source
        both = make_filter(cache)
        assert both.sources_needed(SYMS) == {"calendar_file", "sec_edgar", "finnhub",
                                             "alpaca_news", "news_sentiment"}

    def test_deciding_never_touches_a_provider(self, cache):
        """The trading loop only reads the cache: a provider that explodes on use is never used."""
        class Explodes:
            configured = True
            def __getattr__(self, name):
                raise AssertionError(f"the filter called the network: {name}")
        flt = make_filter(cache)
        flt.feed.alpaca = flt.feed.edgar = flt.feed.finnhub = Explodes()
        assert flt.assess("GOOGL", DAY1, DAY2).hit
        assert flt.upcoming(DAY1, symbols=SYMS)


# ── nothing on the way out goes near it ──────────────────────────────────────

class TestExitsNeverPassThroughIt:
    EXIT_PATHS = ("_update_trailing_stops", "_check_circuit_breaker", "_force_close_positions",
                  "_close_excess_positions", "_repair_missing_stops", "_sync_stop_prices",
                  "_on_trade_event", "_roll_session_counters", "_maybe_sync_positions")

    @pytest.mark.parametrize("name", EXIT_PATHS)
    def test_no_exit_path_mentions_the_filter(self, name):
        source = inspect.getsource(getattr(main.LiveTrader, name))
        assert "news" not in source.lower() and "_entry_filter" not in source

    def test_the_filter_is_consulted_in_one_place_only(self):
        source = inspect.getsource(main.LiveTrader)
        assert source.count("self._annotate_news(") == 1                # the session plan
        assert source.count(".annotate(") == 1                           # inside _annotate_news

    def test_stops_and_breaker_run_on_a_bar_even_when_everything_is_refused(self, bot, cache):
        bot._entry_filter = make_filter(cache, sentiment={"enabled": False})
        _poll(bot)
        assert bot._update_trailing_stops.call_count == 2 and bot._check_circuit_breaker.call_count == 2


# ── what the dashboards are told ─────────────────────────────────────────────

class TestSurfaces:
    def test_snapshot_block(self, bot, cache):
        bot._entry_filter = flt = make_filter(cache, sentiment={"enabled": False})
        bot._news_feed = flt.feed
        _poll(bot)
        block = bot._news_block()
        assert block["enabled"] and block["enforce"] and block["action"] == "block"
        assert block["rules"] == {"calendar": True, "sentiment": False}
        assert [(u["kind"], u["session"], u["blocks"]) for u in block["upcoming"]] == [
            ("fomc", "2026-09-30", ["2026-09-30"])]
        assert [r["symbol"] for r in block["today"]] == ["SPY", "GOOGL"]
        names = {s["name"]: s for s in block["sources"]}
        assert names["calendar_file"]["needed"] and names["calendar_file"]["ok"]
        assert names["alpaca_news"]["needed"] is False
        json.dumps(block)                                           # plain values only

    def test_api_passes_the_block_through_and_survives_an_old_snapshot(self, bot, cache):
        bot._entry_filter = flt = make_filter(cache, sentiment={"enabled": False})
        bot._news_feed = flt.feed
        _poll(bot)
        payload = web.build_state_payload({"total_nav": 100.0, "news": bot._news_block()})
        assert payload["news"]["enabled"] and payload["news"]["upcoming"][0]["label"] == "FOMC"
        assert payload["news"]["today"][0]["reasons"] == "FOMC later this session"
        old = web.build_state_payload({"total_nav": 100.0})
        assert old["news"]["enabled"] is False and old["news"]["upcoming"] == []
        junk = web.build_state_payload({"total_nav": 100.0, "news": "not a dict"})
        assert junk["news"]["enabled"] is False

    def test_the_verdict_log_is_one_json_line_each(self, tmp_path):
        path = tmp_path / "logs" / "news_filter.jsonl"
        web.append_news_filter({"symbol": "SPY", "action": "block", "reasons": "FOMC later this session"}, path)
        web.append_news_filter({"symbol": "QQQ", "action": "block", "reasons": "CPI in 1 session"}, path)
        lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
        assert [x["symbol"] for x in lines] == ["SPY", "QQQ"]

    def test_telegram_text(self):
        assert render_news(None) == "" and render_news({"enabled": False}) == ""
        text = render_news({
            "enabled": True, "enforce": True,
            "upcoming": [{"kind": "fomc", "label": "FOMC", "session": "2026-09-30", "blocks": ["2026-09-30"]},
                         {"kind": "earnings", "label": "GOOGL earnings", "session": "2026-10-27", "blocks": []}],
            "today": [{"symbol": "SPY", "action": "block", "held": False, "reasons": "FOMC later this session"},
                      {"symbol": "QQQ", "action": "allow", "held": False, "reasons": ""}],
            "sources": [{"name": "finnhub", "needed": True, "configured": True, "ok": False, "error": "HTTP 401"},
                        {"name": "alpaca_news", "needed": False, "configured": True, "ok": False, "error": "x"}],
        })
        assert "(enforced)" in text and "09-30</code> FOMC — no entries 09-30" in text
        assert "GOOGL earnings" in text and "Held back today" in text
        assert "<code>SPY</code> entry: FOMC later this session" in text and "QQQ" not in text
        assert "Finnhub unavailable" in text and "Alpaca news" not in text
        quiet = render_news({"enabled": True, "enforce": False, "upcoming": [], "today": [], "sources": []})
        assert "shadow" in quiet and "No scheduled event" in quiet and "Nothing held back today" in quiet

    def test_daily_summary_carries_the_block(self):
        tg = TelegramNotifier()
        tg._enabled, tg._tg_cfg = True, {}
        tg._send, tg.send_equity_chart = MagicMock(), MagicMock()
        news = {"enabled": True, "enforce": True, "upcoming": [], "sources": [],
                "today": [{"symbol": "SPY", "action": "block", "held": False, "reasons": "CPI in 1 session"}]}
        tg.notify_daily_summary(100.0, 1.0, 0.01, "BULL", ["SPY"], 2, news=news)
        assert "News / event filter" in tg._send.call_args.args[0] and "CPI in 1 session" in tg._send.call_args.args[0]
        tg.notify_daily_summary(100.0, 1.0, 0.01, "BULL", ["SPY"], 2)
        assert "News / event filter" not in tg._send.call_args.args[0]

    def test_alerts_can_be_switched_off(self):
        tg = TelegramNotifier()
        tg._enabled, tg._tg_cfg, tg._send = True, {"alerts": {"news": False}}, MagicMock()
        tg.notify_news_filter("SPY", "block", "FOMC later this session", enforced=True)
        tg.notify_news_source("finnhub", False, "HTTP 401")
        assert not tg._send.called
        tg._tg_cfg = {}
        tg.notify_news_filter("SPY", "block", "FOMC later this session", enforced=False)
        assert "would be held back" in tg._send.call_args.args[0] and "Shadow mode" in tg._send.call_args.args[0]
        tg.notify_news_source("finnhub", False, "HTTP 401")
        assert "Finnhub unavailable" in tg._send.call_args.args[0] and "keeps trading" in tg._send.call_args.args[0]
