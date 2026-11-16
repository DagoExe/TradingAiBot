"""
tests/test_news_feed.py
=======================
data/news_feed.py: rate limits, back-off, one provider per source, the disk
cache — and the rule that a source which does not answer costs nothing but
its own data.  No test here touches the network.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
import pytest

from data.news_feed import (
    AlpacaNewsProvider,
    EdgarProvider,
    FinnhubProvider,
    HttpClient,
    NewsFeed,
    NewsItem,
    RateLimiter,
    SourceUnavailable,
    StaticCalendar,
)

ROOT = Path(__file__).resolve().parent.parent


# ── fakes ────────────────────────────────────────────────────────────────────

class Clock:
    """A clock that only moves when something sleeps on it."""

    def __init__(self, start: float = 1_000.0) -> None:
        self.now, self.slept = start, []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


class Response:
    def __init__(self, status=200, payload=None, headers=None, text=""):
        self.status_code, self._payload = status, payload
        self.headers, self.text = headers or {}, text

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class Session:
    """Hands back the queued responses in order and records every call."""

    def __init__(self, *responses):
        self.queue, self.calls = list(responses), []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append({"url": url, "params": dict(params or {}), "headers": dict(headers or {})})
        item = self.queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class DownSession:
    """
    Every GET fails the way ``requests`` fails when the network is down: the
    text of the error carries the whole URL, query string included.
    """

    def get(self, url, params=None, headers=None, timeout=None):
        import requests
        asked = requests.Request("GET", url, params=params).prepare().url
        raise requests.ConnectionError(
            f"HTTPSConnectionPool(host='x.test', port=443): Max retries exceeded with url: {asked}")


def _http(*responses, retries=4):
    clock = Clock()
    http  = HttpClient(RateLimiter(1000, 1.0, clock, clock.sleep), Session(*responses),
                       max_retries=retries, sleep=clock.sleep, clock=clock)
    return http, clock


def _down_http(retries=1):
    clock = Clock()
    return HttpClient(RateLimiter(1000, 1.0, clock, clock.sleep), DownSession(),
                      max_retries=retries, sleep=clock.sleep, clock=clock)


# ── rate limiter ─────────────────────────────────────────────────────────────

class TestRateLimiter:
    def test_calls_inside_the_budget_do_not_wait(self):
        clock = Clock()
        lim   = RateLimiter(3, 10.0, clock, clock.sleep)
        assert [lim.acquire() for _ in range(3)] == [0.0, 0.0, 0.0]
        assert clock.slept == []

    def test_the_call_over_the_budget_waits_for_the_window(self):
        clock = Clock()
        lim   = RateLimiter(3, 10.0, clock, clock.sleep)
        for _ in range(3):
            lim.acquire()
        clock.now += 4.0
        assert lim.acquire() == pytest.approx(6.0)          # until the first call is 10 s old
        assert lim.acquire() == pytest.approx(0.0)          # the next two left the window with it
        assert clock.slept == [pytest.approx(6.0)]

    def test_never_more_than_the_budget_in_any_window(self):
        clock = Clock()
        lim   = RateLimiter(5, 1.0, clock, clock.sleep)
        stamps = []
        for _ in range(40):
            lim.acquire()
            stamps.append(clock.now)
        for i in range(len(stamps) - 5):
            assert stamps[i + 5] - stamps[i] >= 1.0 - 1e-9


# ── HTTP: back-off ───────────────────────────────────────────────────────────

class TestHttpClient:
    def test_429_waits_as_long_as_the_server_says_then_succeeds(self):
        http, clock = _http(Response(429, headers={"Retry-After": "7"}), Response(200, {"ok": 1}))
        assert http.get_json("https://x.test/a") == {"ok": 1}
        assert clock.slept == [7.0]

    def test_429_with_alpacas_reset_header(self):
        http, clock = _http(Response(429, headers={"X-RateLimit-Reset": "1012"}), Response(200, {}))
        http.get_json("https://x.test/a")
        assert clock.slept == [pytest.approx(12.0)]

    def test_429_without_a_hint_backs_off_exponentially(self):
        http, clock = _http(Response(429), Response(429), Response(429), Response(200, {"ok": 1}))
        assert http.get_json("https://x.test/a") == {"ok": 1}
        assert clock.slept == [1.0, 2.0, 4.0]

    def test_5xx_and_network_errors_are_retried(self):
        http, clock = _http(Response(503), ConnectionError("reset"), Response(200, {"ok": 1}))
        assert http.get_json("https://x.test/a") == {"ok": 1}
        assert clock.slept == [1.0, 2.0]

    def test_a_bad_key_is_not_retried(self):
        http, clock = _http(Response(401, text='{"error":"Invalid API key"}'), Response(200, {}))
        with pytest.raises(SourceUnavailable, match="401"):
            http.get_json("https://x.test/a")
        assert clock.slept == [] and len(http._session.calls) == 1

    def test_gives_up_after_the_retries(self):
        http, clock = _http(*[Response(429) for _ in range(3)], retries=2)
        with pytest.raises(SourceUnavailable, match="3 attempts"):
            http.get_json("https://x.test/a")
        assert clock.slept == [1.0, 2.0]

    def test_a_wait_the_server_asks_for_is_capped(self):
        http, clock = _http(Response(429, headers={"Retry-After": "86400"}), Response(200, {}))
        http.get_json("https://x.test/a")
        assert clock.slept == [60.0]

    def test_every_attempt_goes_through_the_limiter(self):
        clock   = Clock()
        limiter = RateLimiter(1, 5.0, clock, clock.sleep)
        http    = HttpClient(limiter, Session(Response(200, {}), Response(200, {}), Response(200, {})),
                             sleep=clock.sleep, clock=clock)
        for _ in range(3):
            http.get_json("https://x.test/a")
        assert clock.slept == [5.0, 5.0]


# ── Alpaca news ──────────────────────────────────────────────────────────────

def _raw(i, created, updated=None, symbols=("AAPL",), headline="h"):
    return {"id": i, "headline": headline, "created_at": created, "updated_at": updated or created,
            "symbols": list(symbols), "url": None}


class TestAlpacaNews:
    def test_pages_until_the_token_runs_out(self):
        http, _ = _http(
            Response(200, {"news": [_raw(1, "2024-01-02T10:00:00Z")], "next_page_token": "abc"}),
            Response(200, {"news": [_raw(2, "2024-01-02T11:00:00Z")], "next_page_token": None}),
        )
        prov  = AlpacaNewsProvider("key", "secret", http)
        items = prov.fetch("AAPL", pd.Timestamp("2024-01-02", tz="UTC"), pd.Timestamp("2024-01-03", tz="UTC"))
        assert [it.id for it in items] == ["1", "2"]
        first, second = http._session.calls
        assert first["headers"]["APCA-API-KEY-ID"] == "key"
        assert first["params"]["limit"] == 50 and first["params"]["sort"] == "asc"
        assert "page_token" not in first["params"] and second["params"]["page_token"] == "abc"

    def test_a_headline_is_available_from_its_last_update(self):
        item = AlpacaNewsProvider.parse(_raw(7, "2024-01-02T10:00:00Z", "2024-01-05T09:00:00Z",
                                             symbols=("aapl", "MSFT")))
        assert item.created_at == pd.Timestamp("2024-01-02 10:00", tz="UTC")
        assert item.available_at == pd.Timestamp("2024-01-05 09:00", tz="UTC")
        assert item.symbols == ("AAPL", "MSFT")

    def test_a_malformed_item_is_dropped_not_raised(self):
        assert AlpacaNewsProvider.parse({"headline": "no id, no time"}) is None

    def test_without_keys_it_is_not_configured(self):
        prov = AlpacaNewsProvider("", "")
        assert not prov.configured
        with pytest.raises(SourceUnavailable):
            prov.fetch("AAPL", pd.Timestamp("2024-01-02", tz="UTC"), pd.Timestamp("2024-01-03", tz="UTC"))


# ── SEC EDGAR ────────────────────────────────────────────────────────────────

BLOCK = {
    "form":               ["10-Q", "8-K", "8-K", "4", "8-K/A"],
    "acceptanceDateTime": ["2024-05-03T10:00:00.000Z", "2024-05-02T20:30:28.000Z",
                           "2024-02-10T21:05:00.000Z", "2024-02-01T12:00:00.000Z",
                           "2024-01-05T13:00:00.000Z"],
    "items":              ["", "2.02,9.01", "2.05", "", "5.02"],
}


class TestEdgar:
    def test_only_8k_rows_with_their_items(self):
        rows = EdgarProvider.parse(BLOCK)
        assert [r["form"] for r in rows] == ["8-K", "8-K", "8-K/A"]
        assert rows[0]["items"] == ["2.02", "9.01"] and rows[1]["items"] == ["2.05"]
        assert rows[0]["accepted"].startswith("2024-05-02T20:30:28")

    def test_every_request_names_the_caller(self):
        http, _ = _http(Response(200, {"filings": {"recent": BLOCK, "files": [{"name": "old.json"}]}}),
                        Response(200, {"form": ["8-K"], "acceptanceDateTime": ["2019-01-30T21:31:00.000Z"],
                                       "items": ["2.02"]}))
        rows = EdgarProvider("Jane Doe jane@example.com", http).fetch(320193)
        assert len(rows) == 4 and rows[0]["accepted"].startswith("2019-01-30")      # oldest first
        calls = http._session.calls
        assert calls[0]["url"].endswith("CIK0000320193.json") and calls[1]["url"].endswith("old.json")
        assert all(c["headers"]["User-Agent"] == "Jane Doe jane@example.com" for c in calls)

    def test_without_a_contact_no_request_is_made(self):
        http, _ = _http()
        prov = EdgarProvider("", http)
        assert not prov.configured
        with pytest.raises(SourceUnavailable, match="SEC_EDGAR_USER_AGENT"):
            prov.fetch(320193)
        assert http._session.calls == []

    def test_ticker_map(self):
        http, _ = _http(Response(200, {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple"},
                                       "1": {"cik_str": 789019, "ticker": "msft", "title": "Microsoft"}}))
        assert EdgarProvider("Jane jane@example.com", http).tickers() == {"AAPL": 320193, "MSFT": 789019}


# ── Finnhub ──────────────────────────────────────────────────────────────────

class TestFinnhub:
    def test_earnings_rows_for_the_symbol_only(self):
        http, _ = _http(Response(200, {"earningsCalendar": [
            {"symbol": "AAPL", "date": "2024-08-01", "hour": "amc"},
            {"symbol": "MSFT", "date": "2024-07-30", "hour": "amc"},
            {"symbol": "AAPL", "date": "2024-05-02", "hour": ""},
        ]}))
        rows = FinnhubProvider("k", http).fetch("AAPL", pd.Timestamp("2024-05-01").date(),
                                                pd.Timestamp("2024-08-31").date())
        assert rows == [{"date": "2024-05-02", "hour": ""}, {"date": "2024-08-01", "hour": "amc"}]

    def test_the_key_travels_in_a_header_never_in_the_url(self):
        http, _ = _http(Response(200, {"earningsCalendar": []}))
        FinnhubProvider("k3y", http).fetch("AAPL", pd.Timestamp("2024-05-01").date(),
                                           pd.Timestamp("2024-08-31").date())
        call = http._session.calls[0]
        assert call["headers"] == {"X-Finnhub-Token": "k3y"}
        assert call["params"] == {"from": "2024-05-01", "to": "2024-08-31", "symbol": "AAPL"}
        assert "k3y" not in call["url"]

    def test_a_network_error_does_not_carry_the_key(self):
        # requests names the URL it was asking for in the error.  The key used
        # to be in that URL, and the error is logged and shown as it is.
        with pytest.raises(SourceUnavailable) as err:
            FinnhubProvider("s3cr3t-k3y", _down_http()).fetch(
                "AAPL", pd.Timestamp("2024-05-01").date(), pd.Timestamp("2024-08-31").date())
        assert "symbol=AAPL" in str(err.value)          # the URL is in the text…
        assert "s3cr3t-k3y" not in str(err.value)       # …and the key is not in the URL

    def test_without_a_key_it_is_not_configured(self):
        with pytest.raises(SourceUnavailable, match="FINNHUB_API_KEY"):
            FinnhubProvider("").fetch("AAPL", pd.Timestamp("2024-05-01").date(), pd.Timestamp("2024-08-31").date())


# ── the calendar file ────────────────────────────────────────────────────────

class TestStaticCalendar:
    def test_the_shipped_file(self):
        cal = StaticCalendar(ROOT / "config" / "event_calendar.yaml").load()
        assert cal.error == ""
        by = {}
        for ev in cal.events:
            by.setdefault(ev.kind, []).append(ev)
        assert set(by) == {"fomc", "cpi", "nfp"}
        in_2019 = lambda kind: [e for e in by[kind] if e.time.year == 2019]
        assert len(in_2019("fomc")) == 8 and len(in_2019("cpi")) == 12 and len(in_2019("nfp")) == 12
        # times are New York's: 14:00 is 19:00 UTC in winter and 18:00 in summer
        fomc = {e.time.tz_convert("America/New_York").strftime("%Y-%m-%d %H:%M") for e in by["fomc"]}
        assert "2019-01-30 14:00" in fomc and "2019-07-31 14:00" in fomc
        times = {str(e.time) for e in by["fomc"]}
        assert "2019-01-30 19:00:00+00:00" in times and "2019-07-31 18:00:00+00:00" in times
        assert all(e.symbol is None and e.scheduled for e in cal.events)

    def test_what_was_not_on_the_calendar_beforehand_is_not_in_the_file(self):
        cal  = StaticCalendar(ROOT / "config" / "event_calendar.yaml").load()
        days = {str(e.time.tz_convert("America/New_York").date()) for e in cal.events if e.kind == "fomc"}
        assert not days & {"2020-03-03", "2020-03-15", "2020-03-18", "2019-10-04"}
        assert "2020-01-29" in days and "2020-04-29" in days

    def test_it_vouches_only_up_to_valid_through(self, tmp_path):
        path = tmp_path / "cal.yaml"
        path.write_text("valid_through: 2024-12-31\nevents:\n  cpi:\n    time: '08:30'\n"
                        "    timing: open\n    dates: [2024-06-12]\n", encoding="utf-8")
        cal = StaticCalendar(path).load()
        assert cal.covers("2024-12-31") and not cal.covers("2025-01-02")

    def test_a_missing_or_broken_file_is_an_empty_calendar_that_covers_nothing(self, tmp_path):
        cal = StaticCalendar(tmp_path / "nope.yaml").load()
        assert cal.events == [] and cal.error and not cal.covers("2024-01-02")
        bad = tmp_path / "bad.yaml"
        bad.write_text("events: [this is not, a mapping", encoding="utf-8")
        assert StaticCalendar(bad).load().error


# ── the feed ─────────────────────────────────────────────────────────────────

class FakeAlpaca:
    name, configured = "alpaca_news", True

    def __init__(self, items=(), fail_on=()):
        self.items, self.fail_on, self.calls = list(items), set(fail_on), []

    def fetch(self, symbol, start, end):
        self.calls.append((symbol, start, end))
        if symbol in self.fail_on:
            raise SourceUnavailable("HTTP 500")
        return [it for it in self.items if symbol in it.symbols and start <= it.available_at <= end]


def _item(i, when, symbols=("AAPL",), headline="x"):
    ts = pd.Timestamp(when, tz="UTC")
    return NewsItem(str(i), "alpaca", tuple(symbols), headline, ts, ts)


def _feed(tmp_path, alpaca=None, **kw):
    cal = StaticCalendar(ROOT / "config" / "event_calendar.yaml").load()
    return NewsFeed(tmp_path / "news", cal, alpaca=alpaca, **kw)


D = lambda s: pd.Timestamp(s, tz="UTC")


class TestFeedNews:
    def test_refresh_writes_the_cache_and_reading_needs_no_provider(self, tmp_path):
        alpaca = FakeAlpaca([_item(1, "2024-01-02 10:00"), _item(2, "2024-01-03 15:00", ("AAPL", "MSFT"))])
        assert _feed(tmp_path, alpaca).refresh_news(["AAPL"], D("2024-01-01"), D("2024-01-10"))
        offline = _feed(tmp_path)                                  # a second feed, no provider
        rows = offline.news("AAPL", D("2024-01-01"), D("2024-01-10"))
        assert list(rows["id"]) == ["1", "2"] and list(rows["n_symbols"]) == [1, 2]
        assert offline.news_covered("AAPL", D("2024-01-02"), D("2024-01-09"))
        assert not offline.news_covered("AAPL", D("2023-12-31"), D("2024-01-05"))
        assert not offline.news_covered("MSFT", D("2024-01-02"), D("2024-01-05"))

    def test_the_window_is_half_open_on_available_at(self, tmp_path):
        alpaca = FakeAlpaca([_item(1, "2024-01-02 21:00"), _item(2, "2024-01-03 21:00")])
        feed = _feed(tmp_path, alpaca)
        feed.refresh_news(["AAPL"], D("2024-01-01"), D("2024-01-10"))
        assert list(feed.news("AAPL", D("2024-01-02 21:00"), D("2024-01-03 21:00"))["id"]) == ["1"]

    def test_only_the_missing_ends_are_fetched(self, tmp_path):
        alpaca = FakeAlpaca([_item(1, "2024-01-05 10:00")])
        feed = _feed(tmp_path, alpaca)
        feed.refresh_news(["AAPL"], D("2024-01-03"), D("2024-01-07"))
        feed.refresh_news(["AAPL"], D("2024-01-04"), D("2024-01-06"))       # inside: nothing to do
        feed.refresh_news(["AAPL"], D("2024-01-01"), D("2024-01-09"))       # both ends
        assert [(a, b) for _, a, b in alpaca.calls] == [
            (D("2024-01-03"), D("2024-01-07")),
            (D("2024-01-01"), D("2024-01-03")),
            (D("2024-01-07"), D("2024-01-09")),
        ]
        assert feed.news_coverage("AAPL") == (D("2024-01-01"), D("2024-01-09"))
        assert len(feed.news("AAPL", D("2024-01-01"), D("2024-01-09"))) == 1       # no duplicate

    def test_a_failing_source_is_reported_and_nothing_is_raised(self, tmp_path):
        alpaca = FakeAlpaca([_item(1, "2024-01-05 10:00", ("MSFT",))], fail_on={"AAPL"})
        feed = _feed(tmp_path, alpaca)
        assert feed.refresh_news(["AAPL", "MSFT"], D("2024-01-03"), D("2024-01-07")) is False
        st = feed.status()["alpaca_news"]
        assert st["ok"] is False and "AAPL" in st["error"] and st["last_ok"] is None
        assert feed.news_coverage("AAPL") is None                       # nothing claimed for the failure
        assert feed.news_covered("MSFT", D("2024-01-04"), D("2024-01-06"))      # the other one went through
        alpaca.fail_on.clear()
        assert feed.refresh_news(["AAPL", "MSFT"], D("2024-01-03"), D("2024-01-07")) is True
        assert feed.status()["alpaca_news"]["ok"] is True and feed.status()["alpaca_news"]["error"] == ""

    def test_refresh_never_raises_whatever_breaks(self, tmp_path):
        class Broken:
            name, configured = "alpaca_news", True
            def fetch(self, *a):
                raise RuntimeError("anything at all")
        feed   = _feed(tmp_path, Broken())
        status = feed.refresh(["AAPL"], D("2024-01-03"), D("2024-01-07"))
        assert status["alpaca_news"]["ok"] is False
        assert status["sec_edgar"]["configured"] is False and status["finnhub"]["configured"] is False
        assert status["calendar_file"]["ok"] is True

    def test_the_recent_quarter_hour_is_never_asked_for(self, tmp_path):
        alpaca = FakeAlpaca()
        feed   = _feed(tmp_path, alpaca)
        now    = pd.Timestamp.now(tz="UTC")
        feed.refresh_news(["AAPL"], now - pd.Timedelta(days=1), now + pd.Timedelta(days=1))
        assert alpaca.calls[0][2] <= now - pd.Timedelta(minutes=15)


class FakeEdgar:
    name, configured = "sec_edgar", True

    def __init__(self, filings):
        self.filings, self.calls = filings, []

    def tickers(self):
        return {"AAPL": 320193}

    def fetch(self, cik):
        self.calls.append(cik)
        return list(self.filings)


FILINGS = [
    {"form": "8-K", "accepted": "2024-05-02T20:30:28+00:00", "items": ["2.02", "9.01"]},
    {"form": "8-K", "accepted": "2024-02-10T21:05:00+00:00", "items": ["2.05"]},
    {"form": "8-K", "accepted": "2024-01-20T14:00:00+00:00", "items": ["5.02"]},
    {"form": "8-K/A", "accepted": "2024-05-10T14:00:00+00:00", "items": ["2.02"]},
]


class TestFeedCompanyEvents:
    def test_earnings_and_material_filings_from_sec(self, tmp_path):
        feed = _feed(tmp_path, edgar=FakeEdgar(FILINGS))
        assert feed.refresh_filings(["AAPL"])
        events = _feed(tmp_path).company_events("AAPL")                 # read back offline
        kinds  = [(e.kind, e.scheduled, str(e.time.date())) for e in events]
        assert kinds == [("sec_8k", False, "2024-02-10"), ("earnings", True, "2024-05-02")]
        assert "2.05" in events[0].label
        assert feed.filings_through("AAPL") is not None

    def test_funds_are_not_asked_about_and_have_no_events(self, tmp_path):
        edgar = FakeEdgar(FILINGS)
        feed  = _feed(tmp_path, edgar=edgar, funds=["SPY"])
        feed.refresh_filings(["SPY", "AAPL"])
        assert edgar.calls == [320193] and feed.is_fund("spy")
        assert feed.company_events("SPY") == [] and feed.filings_through("SPY") is None

    def test_a_symbol_sec_does_not_list_gets_an_empty_file_not_an_error(self, tmp_path):
        feed = _feed(tmp_path, edgar=FakeEdgar(FILINGS))
        assert feed.refresh_filings(["QQQ"])
        assert feed.company_events("QQQ") == [] and feed.filings_through("QQQ") is not None

    def test_the_calendar_ahead_adds_dates_sec_does_not_have_yet(self, tmp_path):
        class FakeFinnhub:
            name, configured = "finnhub", True
            def fetch(self, symbol, start, end):
                return [{"date": "2024-05-02", "hour": "amc"}, {"date": "2024-08-01", "hour": "amc"},
                        {"date": "2024-10-31", "hour": ""}]
        feed = _feed(tmp_path, edgar=FakeEdgar(FILINGS), finnhub=FakeFinnhub())
        feed.refresh_filings(["AAPL"])
        assert feed.refresh_earnings(["AAPL"], "2024-04-25", "2024-12-31")
        earnings = [(str(e.time.tz_convert("America/New_York").date()), e.timing, e.source)
                    for e in feed.company_events("AAPL") if e.kind == "earnings"]
        assert earnings == [("2024-05-02", "auto", "sec_edgar"),           # filed: the calendar's copy dropped
                            ("2024-08-01", "after", "finnhub"),
                            ("2024-10-31", "unknown", "finnhub")]
        since, through, fetched = feed.earnings_calendar_span("AAPL")
        assert (str(since.date()), str(through.date())) == ("2024-04-25", "2024-12-31")
        assert fetched.tzinfo is not None

    def test_unconfigured_sources_report_it(self, tmp_path):
        feed = _feed(tmp_path)
        assert feed.refresh_filings(["AAPL"]) is False and feed.refresh_earnings(["AAPL"], "2024-01-01", "2024-02-01") is False
        st = feed.status()
        assert "SEC_EDGAR_USER_AGENT" in st["sec_edgar"]["error"] and "FINNHUB_API_KEY" in st["finnhub"]["error"]

    def test_from_config_offline_has_no_provider(self, tmp_path):
        cfg  = {"news": {"cache_dir": str(tmp_path / "c"), "calendar": {"funds": ["SPY"]}}}
        feed = NewsFeed.from_config(cfg, env={"ALPACA_API_KEY": "k", "ALPACA_SECRET_KEY": "s"}, offline=True)
        assert feed.alpaca is None and feed.edgar is None and feed.finnhub is None and feed.is_fund("SPY")
        live = NewsFeed.from_config(cfg, env={"ALPACA_API_KEY": "k", "ALPACA_SECRET_KEY": "s"})
        assert live.alpaca.configured and not live.edgar.configured and not live.finnhub.configured
        assert live.cache_dir == tmp_path / "c"


# ── coverage as spans ────────────────────────────────────────────────────────

class TestCoverageSpans:
    """A study's back-fill and the live loop's last few days are far apart: two spans, no bridge."""

    def test_a_request_far_from_the_cache_starts_a_new_span(self, tmp_path):
        alpaca = FakeAlpaca([_item(1, "2019-03-05 10:00"), _item(2, "2026-11-12 10:00")])
        feed = _feed(tmp_path, alpaca)
        feed.refresh_news(["AAPL"], D("2019-03-01"), D("2019-03-20"))
        feed.refresh_news(["AAPL"], D("2026-11-10"), D("2026-11-14"))
        assert feed.news_spans("AAPL") == [(D("2019-03-01"), D("2019-03-20")),
                                           (D("2026-11-10"), D("2026-11-14"))]
        # nothing was fetched, and nothing is claimed, for the seven years between
        assert [(a, b) for _, a, b in alpaca.calls] == [(D("2019-03-01"), D("2019-03-20")),
                                                        (D("2026-11-10"), D("2026-11-14"))]
        assert feed.news_covered("AAPL", D("2019-03-04"), D("2019-03-05"))
        assert feed.news_covered("AAPL", D("2026-11-11"), D("2026-11-12"))
        assert not feed.news_covered("AAPL", D("2022-01-03"), D("2022-01-04"))
        assert not feed.news_covered("AAPL", D("2019-03-19"), D("2026-11-11"))      # across the hole
        assert feed.news_coverage("AAPL") == (D("2026-11-10"), D("2026-11-14"))     # the latest one

    def test_spans_that_come_to_touch_become_one(self, tmp_path):
        feed = _feed(tmp_path, FakeAlpaca())
        feed.refresh_news(["AAPL"], D("2024-01-01"), D("2024-01-05"))
        feed.refresh_news(["AAPL"], D("2024-01-10"), D("2024-01-15"))
        assert len(feed.news_spans("AAPL")) == 2
        feed.refresh_news(["AAPL"], D("2024-01-03"), D("2024-01-12"))               # fills the hole
        assert feed.news_spans("AAPL") == [(D("2024-01-01"), D("2024-01-15"))]

    def test_a_long_back_fill_is_fetched_and_claimed_a_month_at_a_time(self, tmp_path):
        class Dies(FakeAlpaca):
            def fetch(self, symbol, start, end):
                if len(self.calls) == 2:
                    self.calls.append((symbol, start, end))
                    raise SourceUnavailable("connection lost")
                return super().fetch(symbol, start, end)
        alpaca = Dies()
        feed = _feed(tmp_path, alpaca)
        assert feed.refresh_news(["AAPL"], D("2024-01-01"), D("2024-06-01")) is False
        (since, through), = feed.news_spans("AAPL")
        assert since == D("2024-01-01") and through == D("2024-03-03")               # two pieces of 31 days
        assert all((b - a).days <= 31 for _, a, b in alpaca.calls)
        # the next run picks up where that one stopped
        alpaca.calls.clear()
        alpaca.__class__ = FakeAlpaca
        assert feed.refresh_news(["AAPL"], D("2024-01-01"), D("2024-06-01")) is True
        assert alpaca.calls[0][1] == D("2024-03-03")
        assert feed.news_spans("AAPL") == [(D("2024-01-01"), D("2024-06-01"))]

    def test_the_first_cache_layout_is_still_read(self, tmp_path):
        meta = tmp_path / "news" / "alpaca" / "AAPL.meta.json"
        meta.parent.mkdir(parents=True)
        meta.write_text(json.dumps({"since": "2024-01-01T00:00:00+00:00", "through": "2024-02-01T00:00:00+00:00"}))
        feed = _feed(tmp_path)
        assert feed.news_spans("AAPL") == [(D("2024-01-01"), D("2024-02-01"))]
        assert feed.news_covered("AAPL", D("2024-01-10"), D("2024-01-11"))


class TestCredentialsStayOutOfTheUrl:
    """
    The text of a network error names the URL that was asked for, and the feed
    logs that text and hands it to the dashboard and to Telegram as it is.  A
    credential must therefore never be part of a URL.
    """

    def test_every_provider_sends_its_credential_in_a_header(self):
        day = pd.Timestamp("2024-05-01", tz="UTC")
        http, _ = _http(Response(200, {"news": [], "next_page_token": None}),
                        Response(200, {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple"}}),
                        Response(200, {"filings": {"recent": BLOCK, "files": []}}),
                        Response(200, {"earningsCalendar": []}))
        AlpacaNewsProvider("id-s3cr3t", "key-s3cr3t", http).fetch("AAPL", day, day + pd.Timedelta(days=1))
        edgar = EdgarProvider("Jane Doe s3cr3t@example.com", http)
        edgar.tickers()
        edgar.fetch(320193)
        FinnhubProvider("finnhub-s3cr3t", http).fetch("AAPL", day.date(), day.date())
        calls = http._session.calls
        assert len(calls) == 4
        for call in calls:
            assert "s3cr3t" not in call["url"] and "s3cr3t" not in json.dumps(call["params"])
            assert "s3cr3t" in json.dumps(call["headers"])

    def test_a_network_error_keeps_the_key_out_of_the_status_and_the_log(self, tmp_path, caplog):
        feed = _feed(tmp_path, finnhub=FinnhubProvider("s3cr3t-k3y", _down_http()))
        with caplog.at_level(logging.INFO):
            assert feed.refresh_earnings(["AAPL"], "2024-01-01", "2024-02-01") is False
        error = feed.status()["finnhub"]["error"]
        assert "symbol=AAPL" in error and "s3cr3t-k3y" not in error
        assert "Finnhub refresh failed" in caplog.text and "s3cr3t-k3y" not in caplog.text


class TestRefusedSources:
    def test_a_rejected_key_is_not_tried_again_for_every_symbol(self, tmp_path):
        class Rejects:
            name, configured = "finnhub", True
            def __init__(self):
                self.calls = 0
            def fetch(self, symbol, start, end):
                self.calls += 1
                raise SourceUnavailable('https://finnhub.io/api/v1/calendar/earnings: HTTP 401 {"error":"Invalid API key"}')
        finnhub = Rejects()
        feed = _feed(tmp_path, finnhub=finnhub)
        assert feed.refresh_earnings(["AAPL", "MSFT", "AMZN"], "2024-01-01", "2024-02-01") is False
        assert finnhub.calls == 1
        assert "401" in feed.status()["finnhub"]["error"]

    def test_a_passing_failure_does_not_stop_the_other_symbols(self, tmp_path):
        alpaca = FakeAlpaca([_item(1, "2024-01-05 10:00", ("MSFT",))], fail_on={"AAPL"})     # HTTP 500
        feed = _feed(tmp_path, alpaca)
        feed.refresh_news(["AAPL", "MSFT"], D("2024-01-03"), D("2024-01-07"))
        assert [c[0] for c in alpaca.calls] == ["AAPL", "MSFT"]
