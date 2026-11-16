"""
data/news_feed.py
=================
News and scheduled events, behind one interface, for the entry filter in
core/news_filter.py.

One provider per source, each with its own rate limit:

    AlpacaNewsProvider    headlines per symbol, live and back to 2015
                          (/v1beta1/news, the keys the bot already has)
    EdgarProvider         8-K filings per company from SEC EDGAR: the
                          "material event" ones, and item 2.02 (results of
                          operations) as the history of earnings dates
    FinnhubProvider       the earnings calendar ahead (free plan, 60 calls/min)
    StaticCalendar        FOMC / CPI / payrolls from config/event_calendar.yaml

:class:`NewsFeed` is the only thing the rest of the code talks to.  It has two
halves that never mix:

* ``refresh()`` talks to the network, obeys the rate limits, backs off on 429
  and writes what it gets to a disk cache.  It never raises: a source that
  does not answer is recorded as down (``status()``) and nothing else happens.
* ``news()`` / ``company_events()`` / ``macro_events()`` and the coverage
  questions read the cache only.  The trading loop and the back-test call
  these and nothing else, so a dead news source can cost them neither time
  nor an exception — only the filter, which then stands aside and says so.

Timestamps and look-ahead
-------------------------
Every item carries ``available_at``: the later of its creation and its last
update.  The text in the cache is the LAST version of a headline, so the
filter may only count it from the moment that version existed.  For Alpaca
the two are within seconds of each other in every sample checked; where they
are not, the item simply becomes usable later.

Cache layout (``data/cache/news/``, git-ignored)
------------------------------------------------
    alpaca/<SYM>.jsonl      one headline per line
    alpaca/<SYM>.meta.json  {"spans": [[since, through], …]}: what was fetched
                            in full — several spans when a back-fill for a
                            study and the live loop's last few days are apart
    edgar/tickers.json      ticker → CIK
    edgar/<SYM>.json        {"cik", "fetched_at", "filings": [8-K …]}
    finnhub/<SYM>.json      {"fetched_at", "since", "through", "earnings": […]}
    sentiment/<model>/<SYM>.jsonl   scores per headline (data/news_sentiment.py)

Credentials come from the environment, never from a committed file:
``ALPACA_API_KEY`` / ``ALPACA_SECRET_KEY``, ``FINNHUB_API_KEY`` and
``SEC_EDGAR_USER_AGENT`` (SEC asks for a name and an e-mail address in every
request; there is no key).  A source whose credential is missing is simply
not configured — reported, never fatal.
"""

from __future__ import annotations

import collections
import datetime as dt
import email.utils
import json
import logging
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

logger = logging.getLogger(__name__)

ROOT          = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = ROOT / "data" / "cache" / "news"
DEFAULT_CALENDAR = ROOT / "config" / "event_calendar.yaml"

#: 8-K items that count as a material event for the filter (earnings, item
#: 2.02, are handled as their own kind).  Overridable in settings.
MATERIAL_8K_ITEMS = ("1.03", "2.04", "2.05", "2.06", "3.01", "4.01", "4.02")
EARNINGS_8K_ITEM  = "2.02"

#: The free Alpaca data plan cannot query the most recent quarter of an hour.
ALPACA_DELAY = pd.Timedelta(minutes=16)

#: Days of headlines fetched — and saved — at a time, so that a long
#: back-fill interrupted half-way resumes where it stopped.
NEWS_CHUNK_DAYS = 31


class SourceUnavailable(RuntimeError):
    """A source could not be reached, refused the request, or is not configured."""


# ─────────────────────────────────────────────────────────────────────────────
# Data types
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class NewsItem:
    """One headline.  ``available_at`` is when THIS text could first be read."""

    id:           str
    source:       str
    symbols:      Tuple[str, ...]
    headline:     str
    created_at:   pd.Timestamp
    available_at: pd.Timestamp
    url:          Optional[str] = None


@dataclass(frozen=True)
class CalendarEvent:
    """
    Something with a date that the filter may stand aside for.

    kind      : ``fomc`` | ``cpi`` | ``nfp`` | ``earnings`` | ``sec_8k``.
    symbol    : the company, or None for a market-wide event.
    time      : when it becomes public (UTC).
    timing    : how the market first trades on it — ``intraday`` (out while a
                session is open), ``open`` (out before that day's bell) or
                ``after`` (out after that day's close); ``auto`` reads it off
                ``time``.
    scheduled : True when it was on a calendar beforehand.  A filing is not:
                the filter may only react once it has been published.
    """

    kind:      str
    symbol:    Optional[str]
    time:      pd.Timestamp
    timing:    str  = "auto"
    scheduled: bool = True
    source:    str  = ""
    label:     str  = ""


@dataclass
class SourceStatus:
    """What the last attempt to use a source came to."""

    name:       str
    configured: bool = True
    ok:         Optional[bool] = None          # None = never tried
    checked_at: Optional[str] = None
    last_ok:    Optional[str] = None
    error:      str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def _utc(value: Any) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _refused(exc: Exception) -> bool:
    """True when a source turned the CALLER away (a bad or missing key): asking again for the next symbol is pointless."""
    text = str(exc)
    return "HTTP 401" in text or "HTTP 403" in text or "not set" in text


Span = Tuple[pd.Timestamp, pd.Timestamp]


def _merge_spans(spans: Sequence[Span]) -> List[Span]:
    """Sorted, with every two spans that touch or overlap made one."""
    out: List[Span] = []
    for a, b in sorted(s for s in spans if s[1] >= s[0]):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _missing(start: pd.Timestamp, end: pd.Timestamp, spans: Sequence[Span]) -> List[Span]:
    """The parts of ``[start, end]`` that none of ``spans`` covers, oldest first."""
    out: List[Span] = []
    cursor = start
    for a, b in _merge_spans(spans):
        if b <= cursor:
            continue
        if a >= end:
            break
        if a > cursor:
            out.append((cursor, a))
        cursor = max(cursor, b)
    if cursor < end:
        out.append((cursor, end))
    return out


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


# ─────────────────────────────────────────────────────────────────────────────
# Rate limiting and HTTP
# ─────────────────────────────────────────────────────────────────────────────

class RateLimiter:
    """
    At most ``calls`` calls in any ``period`` seconds (a sliding window).

    ``acquire()`` blocks until one more call fits and returns how long it
    waited.  Thread-safe; ``clock`` and ``sleep`` are injectable for tests.
    """

    def __init__(
        self,
        calls:  int,
        period: float,
        clock:  Callable[[], float] = time.monotonic,
        sleep:  Callable[[float], None] = time.sleep,
    ) -> None:
        self.calls, self.period = max(1, int(calls)), float(period)
        self._clock, self._sleep = clock, sleep
        self._stamps: collections.deque = collections.deque()
        self._lock = threading.Lock()

    def acquire(self) -> float:
        waited = 0.0
        with self._lock:
            while True:
                now = self._clock()
                while self._stamps and now - self._stamps[0] >= self.period:
                    self._stamps.popleft()
                if len(self._stamps) < self.calls:
                    self._stamps.append(now)
                    return waited
                pause = max(self.period - (now - self._stamps[0]), 0.0)
                self._sleep(pause)
                waited += pause


class HttpClient:
    """
    GET with a rate limit and back-off.

    * 429 and 5xx: wait and try again — for as long as the server says
      (``Retry-After``, or Alpaca's ``X-RateLimit-Reset``), otherwise 1 s,
      2 s, 4 s … capped at ``backoff_cap``.
    * Network errors and time-outs: the same schedule.
    * Any other 4xx (a bad key, a malformed request): no retry.

    After ``max_retries`` further attempts it raises :class:`SourceUnavailable`.

    A credential belongs in ``headers``, never in ``url`` or ``params``: the
    text of a network error names the whole URL, query string included, and
    callers log that text and show it (dashboard, Telegram) as it is.
    """

    def __init__(
        self,
        limiter:     RateLimiter,
        session:     Any = None,
        max_retries: int = 4,
        timeout:     float = 15.0,
        backoff:     float = 1.0,
        backoff_cap: float = 60.0,
        sleep:       Callable[[float], None] = time.sleep,
        clock:       Callable[[], float] = time.time,
    ) -> None:
        self.limiter, self._session = limiter, session
        self.max_retries, self.timeout = int(max_retries), float(timeout)
        self.backoff, self.backoff_cap = float(backoff), float(backoff_cap)
        self._sleep, self._clock = sleep, clock

    def _requests(self):
        if self._session is None:
            import requests
            self._session = requests.Session()
        return self._session

    def _server_wait(self, headers: Mapping[str, str]) -> Optional[float]:
        """Seconds the server asked us to wait, if it said."""
        raw = headers.get("Retry-After")
        if raw:
            try:
                return max(0.0, float(raw))
            except ValueError:
                try:
                    when = email.utils.parsedate_to_datetime(raw)
                    return max(0.0, when.timestamp() - self._clock())
                except (TypeError, ValueError):
                    pass
        reset = headers.get("X-RateLimit-Reset") or headers.get("X-Ratelimit-Reset")
        if reset:
            try:
                return max(0.0, float(reset) - self._clock())
            except ValueError:
                pass
        return None

    def get_json(self, url: str, params: Optional[dict] = None,
                 headers: Optional[dict] = None) -> Any:
        last = ""
        for attempt in range(self.max_retries + 1):
            self.limiter.acquire()
            try:
                resp = self._requests().get(url, params=params, headers=headers,
                                            timeout=self.timeout)
            except Exception as exc:                      # connection reset, DNS, time-out
                last, wait = f"{type(exc).__name__}: {exc}", None
            else:
                code = int(resp.status_code)
                if code == 200:
                    try:
                        return resp.json()
                    except ValueError as exc:
                        raise SourceUnavailable(f"{url}: not JSON ({exc})") from exc
                last = f"HTTP {code}"
                if code != 429 and not 500 <= code < 600:
                    raise SourceUnavailable(f"{url}: {last} {str(getattr(resp, 'text', ''))[:120]}")
                wait = self._server_wait(getattr(resp, "headers", {}) or {})
            if attempt >= self.max_retries:
                break
            pause = min(self.backoff * (2 ** attempt), self.backoff_cap) if wait is None \
                else min(wait, self.backoff_cap)
            logger.info("%s — %s, retry %d/%d in %.1fs", url, last, attempt + 1,
                        self.max_retries, pause)
            self._sleep(pause)
        raise SourceUnavailable(f"{url}: {last} after {self.max_retries + 1} attempts")


# ─────────────────────────────────────────────────────────────────────────────
# Providers
# ─────────────────────────────────────────────────────────────────────────────

class AlpacaNewsProvider:
    """Headlines from Alpaca's news API (Benzinga).  200 requests a minute on the free plan."""

    name = "alpaca_news"
    URL  = "https://data.alpaca.markets/v1beta1/news"

    def __init__(self, key: str, secret: str, http: Optional[HttpClient] = None) -> None:
        self._key, self._secret = key or "", secret or ""
        self.http = http or HttpClient(RateLimiter(180, 60.0))

    @property
    def configured(self) -> bool:
        return bool(self._key and self._secret)

    def fetch(self, symbol: str, start: pd.Timestamp, end: pd.Timestamp,
              max_pages: int = 5000) -> List[NewsItem]:
        """Every headline tagged ``symbol`` between ``start`` and ``end``, oldest first."""
        if not self.configured:
            raise SourceUnavailable("Alpaca keys not set (ALPACA_API_KEY / ALPACA_SECRET_KEY)")
        headers = {"APCA-API-KEY-ID": self._key, "APCA-API-SECRET-KEY": self._secret}
        params  = {"symbols": symbol, "start": _utc(start).strftime("%Y-%m-%dT%H:%M:%SZ"),
                   "end": _utc(end).strftime("%Y-%m-%dT%H:%M:%SZ"), "limit": 50, "sort": "asc",
                   "include_content": "false"}
        items: List[NewsItem] = []
        for _ in range(max_pages):
            data = self.http.get_json(self.URL, params=params, headers=headers)
            for raw in data.get("news") or []:
                item = self.parse(raw)
                if item is not None:
                    items.append(item)
            token = data.get("next_page_token")
            if not token:
                return items
            params = {**params, "page_token": token}
        raise SourceUnavailable(f"Alpaca news for {symbol}: more than {max_pages} pages")

    @staticmethod
    def parse(raw: Mapping[str, Any]) -> Optional[NewsItem]:
        try:
            created = _utc(raw["created_at"])
            updated = _utc(raw.get("updated_at") or raw["created_at"])
            return NewsItem(
                id           = str(raw["id"]),
                source       = "alpaca",
                symbols      = tuple(str(s).upper() for s in (raw.get("symbols") or [])),
                headline     = str(raw.get("headline") or "").strip(),
                created_at   = created,
                available_at = max(created, updated),
                url          = raw.get("url"),
            )
        except (KeyError, TypeError, ValueError):
            return None


class EdgarProvider:
    """
    8-K filings from SEC EDGAR (data.sec.gov).  No key; SEC asks for a
    ``User-Agent`` naming who is calling, and allows 10 requests a second
    (this stays at 8).
    """

    name     = "sec_edgar"
    TICKERS  = "https://www.sec.gov/files/company_tickers.json"
    FILINGS  = "https://data.sec.gov/submissions/"

    def __init__(self, user_agent: str, http: Optional[HttpClient] = None) -> None:
        self._agent = (user_agent or "").strip()
        self.http   = http or HttpClient(RateLimiter(8, 1.0))

    @property
    def configured(self) -> bool:
        return bool(self._agent)

    def _headers(self) -> dict:
        if not self.configured:
            raise SourceUnavailable("SEC_EDGAR_USER_AGENT not set (SEC asks for a name and an e-mail)")
        return {"User-Agent": self._agent, "Accept-Encoding": "gzip, deflate"}

    def tickers(self) -> Dict[str, int]:
        """Ticker → CIK for every company SEC lists (funds mostly are not there)."""
        data = self.http.get_json(self.TICKERS, headers=self._headers())
        return {str(row["ticker"]).upper(): int(row["cik_str"]) for row in data.values()}

    def fetch(self, cik: int) -> List[dict]:
        """Every 8-K (and 8-K/A) of the company: ``{form, accepted, items}``, oldest first."""
        headers = self._headers()
        data    = self.http.get_json(f"{self.FILINGS}CIK{int(cik):010d}.json", headers=headers)
        filings = data.get("filings") or {}
        blocks  = [filings.get("recent") or {}]
        for extra in filings.get("files") or []:
            blocks.append(self.http.get_json(self.FILINGS + str(extra["name"]), headers=headers))
        out: List[dict] = []
        for block in blocks:
            out.extend(self.parse(block))
        return sorted(out, key=lambda f: f["accepted"])

    @staticmethod
    def parse(block: Mapping[str, Sequence]) -> List[dict]:
        """8-K rows of one ``filings`` block (column arrays, as SEC sends them)."""
        forms = list(block.get("form") or [])
        out: List[dict] = []
        for i, form in enumerate(forms):
            if not str(form).startswith("8-K"):
                continue
            try:
                accepted = _utc(block["acceptanceDateTime"][i])
            except (KeyError, IndexError, TypeError, ValueError):
                continue
            raw_items = str((block.get("items") or [""] * len(forms))[i] or "")
            out.append({
                "form":     str(form),
                "accepted": accepted.isoformat(),
                "items":    [x.strip() for x in raw_items.split(",") if x.strip()],
            })
        return out


class FinnhubProvider:
    """The earnings calendar from Finnhub's free plan (60 calls a minute; this stays at 55)."""

    name = "finnhub"
    URL  = "https://finnhub.io/api/v1/calendar/earnings"

    def __init__(self, api_key: str, http: Optional[HttpClient] = None) -> None:
        self._key = (api_key or "").strip()
        self.http = http or HttpClient(RateLimiter(55, 60.0))

    @property
    def configured(self) -> bool:
        return bool(self._key)

    def fetch(self, symbol: str, start: dt.date, end: dt.date) -> List[dict]:
        """Earnings dates of ``symbol``: ``{date, hour}`` with hour bmo / amc / dmh / ''."""
        if not self.configured:
            raise SourceUnavailable("FINNHUB_API_KEY not set")
        # The key goes in a header, never in the URL (see HttpClient): as
        # ``?token=`` a network error would carry it into the log, the
        # dashboard and the Telegram alert.
        data = self.http.get_json(
            self.URL,
            params={"from": str(start), "to": str(end), "symbol": symbol},
            headers={"X-Finnhub-Token": self._key},
        )
        return self.parse(data, symbol)

    @staticmethod
    def parse(data: Mapping[str, Any], symbol: str) -> List[dict]:
        out = []
        for row in (data or {}).get("earningsCalendar") or []:
            if str(row.get("symbol", "")).upper() != symbol.upper() or not row.get("date"):
                continue
            out.append({"date": str(row["date"])[:10], "hour": str(row.get("hour") or "").lower()})
        return sorted(out, key=lambda r: r["date"])


class StaticCalendar:
    """FOMC / CPI / payroll dates from a hand-kept YAML file (config/event_calendar.yaml)."""

    name = "calendar_file"

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path else DEFAULT_CALENDAR
        self.valid_through: Optional[pd.Timestamp] = None
        self.events: List[CalendarEvent] = []
        self.error = ""

    def load(self) -> "StaticCalendar":
        """Read the file.  A missing or broken file leaves the calendar empty, with ``error`` set."""
        import yaml
        self.events, self.valid_through, self.error = [], None, ""
        try:
            with open(self.path, encoding="utf-8") as fh:
                raw = yaml.safe_load(fh) or {}
            through = raw.get("valid_through")
            events: List[CalendarEvent] = []
            for kind, spec in (raw.get("events") or {}).items():
                hour, minute = (int(x) for x in str(spec.get("time", "09:30")).split(":"))
                timing = str(spec.get("timing", "auto"))
                label  = str(spec.get("label", kind.upper()))
                for day in spec.get("dates") or []:
                    local = pd.Timestamp(day) + pd.Timedelta(hours=hour, minutes=minute)
                    events.append(CalendarEvent(
                        kind=str(kind), symbol=None,
                        time=local.tz_localize("America/New_York").tz_convert("UTC"),
                        timing=timing, scheduled=True, source=self.name, label=label))
            self.events = sorted(events, key=lambda e: e.time)
            self.valid_through = pd.Timestamp(through) if through else None
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            logger.warning("Event calendar %s unreadable: %s", self.path, self.error)
        return self

    def covers(self, day: Any) -> bool:
        """True when ``day`` is inside the span the file vouches for."""
        return (not self.error and self.valid_through is not None
                and pd.Timestamp(day).normalize() <= self.valid_through)


# ─────────────────────────────────────────────────────────────────────────────
# The one interface
# ─────────────────────────────────────────────────────────────────────────────

_NEWS_COLUMNS = ["id", "available_at", "created_at", "headline", "n_symbols"]


class NewsFeed:
    """
    One interface over every source, backed by a disk cache.

    Parameters
    ----------
    cache_dir : where the cache lives (default ``data/cache/news``).
    calendar  : a loaded :class:`StaticCalendar` (default: the shipped file).
    alpaca, edgar, finnhub : providers; None = that source is not configured.
    material_items : 8-K items that count as a material event.
    funds     : symbols with no earnings and no filings to wait for (ETFs).
    """

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        calendar:  Optional[StaticCalendar] = None,
        alpaca:    Optional[AlpacaNewsProvider] = None,
        edgar:     Optional[EdgarProvider] = None,
        finnhub:   Optional[FinnhubProvider] = None,
        material_items: Sequence[str] = MATERIAL_8K_ITEMS,
        funds:     Iterable[str] = (),
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else DEFAULT_CACHE
        self.calendar  = calendar if calendar is not None else StaticCalendar().load()
        self.alpaca, self.edgar, self.finnhub = alpaca, edgar, finnhub
        self.material_items = tuple(str(i) for i in material_items)
        self.funds = {str(s).upper() for s in funds}
        self._lock = threading.RLock()
        self._news:     Dict[str, pd.DataFrame] = {}
        self._company:  Dict[str, List[CalendarEvent]] = {}
        self._tickers:  Optional[Dict[str, int]] = None
        self._status:   Dict[str, SourceStatus] = {
            "calendar_file": SourceStatus("calendar_file", ok=not self.calendar.error,
                                          error=self.calendar.error),
            "alpaca_news":   SourceStatus("alpaca_news", configured=bool(alpaca and alpaca.configured)),
            "sec_edgar":     SourceStatus("sec_edgar",   configured=bool(edgar and edgar.configured)),
            "finnhub":       SourceStatus("finnhub",     configured=bool(finnhub and finnhub.configured)),
        }

    # ── construction ─────────────────────────────────────────────────────────

    @classmethod
    def from_config(cls, config: Mapping[str, Any], env: Optional[Mapping[str, str]] = None,
                    offline: bool = False) -> "NewsFeed":
        """
        Build from ``config["news"]`` and the environment.  ``offline`` makes
        a feed that can only read its cache (the back-test).
        """
        news = (config or {}).get("news") or {}
        env  = os.environ if env is None else env
        cache = Path(news.get("cache_dir") or DEFAULT_CACHE)
        if not cache.is_absolute():
            cache = ROOT / cache
        cal_path = Path(news.get("calendar_file") or DEFAULT_CALENDAR)
        if not cal_path.is_absolute():
            cal_path = ROOT / cal_path
        cal_cfg = news.get("calendar") or {}
        items   = (cal_cfg.get("sec_8k") or {}).get("items") or MATERIAL_8K_ITEMS
        funds   = cal_cfg.get("funds") or ()
        if offline:
            return cls(cache, StaticCalendar(cal_path).load(), material_items=items, funds=funds)
        return cls(
            cache, StaticCalendar(cal_path).load(),
            alpaca  = AlpacaNewsProvider(env.get("ALPACA_API_KEY", ""), env.get("ALPACA_SECRET_KEY", "")),
            edgar   = EdgarProvider(env.get("SEC_EDGAR_USER_AGENT", "")),
            finnhub = FinnhubProvider(env.get("FINNHUB_API_KEY", "")),
            material_items=items, funds=funds,
        )

    # ── status ───────────────────────────────────────────────────────────────

    def status(self) -> Dict[str, dict]:
        """Every source's last outcome, as plain dicts (for the dashboards)."""
        with self._lock:
            return {name: st.as_dict() for name, st in self._status.items()}

    def _mark(self, name: str, error: Optional[str]) -> None:
        now = _now().isoformat(timespec="seconds")
        with self._lock:
            st = self._status[name]
            st.checked_at = now
            if error is None:
                st.ok, st.last_ok, st.error = True, now, ""
            else:
                st.ok, st.error = False, str(error)[:300]

    # ── cache paths and small I/O helpers ────────────────────────────────────

    def _path(self, *parts: str) -> Path:
        return self.cache_dir.joinpath(*parts)

    @staticmethod
    def _read_json(path: Path) -> Optional[dict]:
        try:
            with open(path, encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return None

    @staticmethod
    def _write_json(path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh)
        tmp.replace(path)

    # ── news: reading ────────────────────────────────────────────────────────

    def _load_news(self, symbol: str) -> pd.DataFrame:
        with self._lock:
            if symbol in self._news:
                return self._news[symbol]
        rows = []
        try:
            with open(self._path("alpaca", f"{symbol}.jsonl"), encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        try:
                            rows.append(json.loads(line))
                        except ValueError:
                            continue
        except OSError:
            pass
        if rows:
            df = pd.DataFrame(rows).drop_duplicates("id", keep="last")
            df["id"] = df["id"].astype(str)
            for col in ("available_at", "created_at"):
                # ISO8601, not an inferred format: some stamps carry fractions of a second
                df[col] = pd.to_datetime(df[col], utc=True, format="ISO8601")
            df = df[_NEWS_COLUMNS].sort_values("available_at", kind="stable").reset_index(drop=True)
        else:
            df = pd.DataFrame({c: pd.Series(dtype="object") for c in _NEWS_COLUMNS})
            for col in ("available_at", "created_at"):
                df[col] = pd.to_datetime(df[col], utc=True)
        with self._lock:
            self._news[symbol] = df
        return df

    def news(self, symbol: str, start: Any, end: Any) -> pd.DataFrame:
        """
        Headlines tagged ``symbol`` that could be read in ``[start, end)``:
        columns ``id``, ``available_at``, ``created_at``, ``headline``,
        ``n_symbols`` (how many tickers the article is tagged with).  From the
        cache only.
        """
        df = self._load_news(str(symbol).upper())
        if df.empty:
            return df
        lo = df["available_at"].searchsorted(_utc(start), side="left")
        hi = df["available_at"].searchsorted(_utc(end), side="left")
        return df.iloc[lo:hi]

    def news_spans(self, symbol: str) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
        """
        The spans of ``symbol``'s headlines the cache holds in full, oldest
        first and never touching: a back-fill of 2018-2023 for a study and
        the last few days the live loop keeps are two spans, with nothing
        claimed for the years between.
        """
        meta = self._read_json(self._path("alpaca", f"{str(symbol).upper()}.meta.json")) or {}
        raw  = meta.get("spans")
        if raw is None and meta.get("since") and meta.get("through"):
            raw = [[meta["since"], meta["through"]]]             # the first layout: one span
        return _merge_spans([(_utc(a), _utc(b)) for a, b in raw or []])

    def news_coverage(self, symbol: str) -> Optional[Tuple[pd.Timestamp, pd.Timestamp]]:
        """The most recent span of ``symbol``'s headlines held in full, or None."""
        spans = self.news_spans(symbol)
        return spans[-1] if spans else None

    def news_covered(self, symbol: str, start: Any, end: Any) -> bool:
        """True when every headline of ``[start, end)`` is known to be in the cache."""
        start, end = _utc(start), _utc(end)
        return any(a <= start and end <= b for a, b in self.news_spans(symbol))

    # ── news: refreshing ─────────────────────────────────────────────────────

    def refresh_news(self, symbols: Iterable[str], start: Any, end: Any) -> bool:
        """
        Bring the headline cache of every symbol to cover ``[start, end]``
        (never the last quarter of an hour, which the free plan refuses).
        Only what no cached span covers is fetched, a month at a time, and
        the coverage is written after each piece — an interrupted back-fill
        claims exactly what it got.  Returns True when all succeeded.
        """
        if self.alpaca is None or not self.alpaca.configured:
            self._mark("alpaca_news", "not configured")
            return False
        start, end = _utc(start), min(_utc(end), _now() - ALPACA_DELAY)
        step = pd.Timedelta(days=NEWS_CHUNK_DAYS)
        ok = True
        for symbol in (str(s).upper() for s in symbols):
            try:
                spans = self.news_spans(symbol)
                for a, b in _missing(start, end, spans):
                    while a < b:
                        hi    = min(a + step, b)
                        items = self.alpaca.fetch(symbol, a, hi)
                        self._append_news(symbol, items)
                        spans = _merge_spans(spans + [(a, hi)])
                        self._write_json(self._path("alpaca", f"{symbol}.meta.json"), {
                            "spans": [[x.isoformat(), y.isoformat()] for x, y in spans]})
                        logger.info("news: %s %s → %s: %d headline(s)", symbol, a.date(),
                                    hi.date(), len(items))
                        a = hi
            except Exception as exc:        # never let one symbol, or one source, take the rest down
                ok = False
                self._mark("alpaca_news", f"{symbol}: {exc}")
                logger.warning("news: Alpaca refresh failed for %s: %s", symbol, exc)
                if _refused(exc):
                    break
        if ok:
            self._mark("alpaca_news", None)
        return ok

    def _append_news(self, symbol: str, items: Sequence[NewsItem]) -> None:
        if not items:
            return
        path = self._path("alpaca", f"{symbol}.jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            for it in items:
                fh.write(json.dumps({
                    "id": it.id, "available_at": it.available_at.isoformat(),
                    "created_at": it.created_at.isoformat(), "headline": it.headline,
                    "n_symbols": len(it.symbols),
                }, ensure_ascii=False) + "\n")
        with self._lock:
            self._news.pop(symbol, None)

    # ── company events (earnings, filings) ───────────────────────────────────

    def is_fund(self, symbol: str) -> bool:
        """True for a symbol with no earnings date and no filings to wait for."""
        return str(symbol).upper() in self.funds

    def _edgar_cache(self, symbol: str) -> Optional[dict]:
        return self._read_json(self._path("edgar", f"{symbol}.json"))

    def _finnhub_cache(self, symbol: str) -> Optional[dict]:
        return self._read_json(self._path("finnhub", f"{symbol}.json"))

    def company_events(self, symbol: str) -> List[CalendarEvent]:
        """
        Earnings and material filings of ``symbol`` held in the cache.

        Earnings come from two places: every 8-K with item 2.02 SEC has (the
        history, exact to the second) and Finnhub's calendar (the dates
        ahead).  A Finnhub date that an 8-K already covers — the same day or
        the one after, since results out after the close are filed that
        evening — is dropped in favour of the filing's exact time.
        """
        symbol = str(symbol).upper()
        with self._lock:
            if symbol in self._company:
                return self._company[symbol]
        events: List[CalendarEvent] = []
        filed_days: set = set()
        edgar = self._edgar_cache(symbol) or {}
        for f in edgar.get("filings") or []:
            when  = _utc(f["accepted"])
            items = set(f.get("items") or [])
            if EARNINGS_8K_ITEM in items and not str(f.get("form", "")).endswith("/A"):
                events.append(CalendarEvent("earnings", symbol, when, "auto", True,
                                            "sec_edgar", f"{symbol} earnings"))
                filed_days.add(when.tz_convert("America/New_York").date())
            hit = sorted(items & set(self.material_items))
            if hit:
                events.append(CalendarEvent("sec_8k", symbol, when, "auto", False, "sec_edgar",
                                            f"{symbol} 8-K {', '.join(hit)}"))
        for row in (self._finnhub_cache(symbol) or {}).get("earnings") or []:
            day = dt.date.fromisoformat(row["date"])
            if day in filed_days or (day + dt.timedelta(days=1)) in filed_days:
                continue
            timing = {"bmo": "open", "amc": "after", "dmh": "intraday"}.get(row.get("hour", ""), "unknown")
            events.append(CalendarEvent(
                "earnings", symbol,
                pd.Timestamp(day).tz_localize("America/New_York").tz_convert("UTC"),
                timing, True, "finnhub", f"{symbol} earnings"))
        events.sort(key=lambda e: e.time)
        with self._lock:
            self._company[symbol] = events
        return events

    def macro_events(self) -> List[CalendarEvent]:
        """FOMC / CPI / payroll releases from the calendar file."""
        return self.calendar.events

    def filings_through(self, symbol: str) -> Optional[pd.Timestamp]:
        """When SEC was last read for ``symbol`` (every filing accepted before it is in the cache)."""
        cache = self._edgar_cache(str(symbol).upper())
        return _utc(cache["fetched_at"]) if cache and cache.get("fetched_at") else None

    def earnings_calendar_span(
        self, symbol: str,
    ) -> Optional[Tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
        """
        ``(since, through, fetched_at)`` of the cached earnings calendar of
        ``symbol`` — the days it covers (naive dates) and when it was read
        (UTC) — or None when there is none.
        """
        cache = self._finnhub_cache(str(symbol).upper())
        if not cache or not cache.get("through") or not cache.get("since"):
            return None
        return (pd.Timestamp(cache["since"]).normalize(), pd.Timestamp(cache["through"]).normalize(),
                _utc(cache.get("fetched_at") or cache["since"]))

    def refresh_filings(self, symbols: Iterable[str]) -> bool:
        """Read every company's 8-Ks from SEC into the cache.  Funds are skipped."""
        if self.edgar is None or not self.edgar.configured:
            self._mark("sec_edgar", "not configured (SEC_EDGAR_USER_AGENT)")
            return False
        ok = True
        try:
            if self._tickers is None:
                cached = self._read_json(self._path("edgar", "tickers.json"))
                if cached and (_now() - _utc(cached["fetched_at"])) < pd.Timedelta(days=30):
                    self._tickers = {k: int(v) for k, v in cached["tickers"].items()}
                else:
                    self._tickers = self.edgar.tickers()
                    self._write_json(self._path("edgar", "tickers.json"),
                                     {"fetched_at": _now().isoformat(), "tickers": self._tickers})
        except Exception as exc:
            self._mark("sec_edgar", f"ticker list: {exc}")
            logger.warning("news: SEC ticker list failed: %s", exc)
            return False
        for symbol in (str(s).upper() for s in symbols):
            if self.is_fund(symbol):
                continue
            try:
                cik      = self._tickers.get(symbol)
                asked_at = _now()
                filings  = self.edgar.fetch(cik) if cik is not None else []
                self._write_json(self._path("edgar", f"{symbol}.json"),
                                 {"cik": cik, "fetched_at": asked_at.isoformat(), "filings": filings})
                with self._lock:
                    self._company.pop(symbol, None)
                logger.info("news: SEC %s (CIK %s): %d 8-K filing(s)", symbol, cik, len(filings))
            except Exception as exc:
                ok = False
                self._mark("sec_edgar", f"{symbol}: {exc}")
                logger.warning("news: SEC refresh failed for %s: %s", symbol, exc)
                if _refused(exc):
                    break
        if ok:
            self._mark("sec_edgar", None)
        return ok

    def refresh_earnings(self, symbols: Iterable[str], start: Any, end: Any) -> bool:
        """Read Finnhub's earnings calendar for ``[start, end]`` into the cache.  Funds are skipped."""
        if self.finnhub is None or not self.finnhub.configured:
            self._mark("finnhub", "not configured (FINNHUB_API_KEY)")
            return False
        a, b = pd.Timestamp(start).date(), pd.Timestamp(end).date()
        ok = True
        for symbol in (str(s).upper() for s in symbols):
            if self.is_fund(symbol):
                continue
            try:
                rows = self.finnhub.fetch(symbol, a, b)
                self._write_json(self._path("finnhub", f"{symbol}.json"),
                                 {"fetched_at": _now().isoformat(), "since": str(a),
                                  "through": str(b), "earnings": rows})
                with self._lock:
                    self._company.pop(symbol, None)
            except Exception as exc:
                ok = False
                self._mark("finnhub", f"{symbol}: {exc}")
                logger.warning("news: Finnhub refresh failed for %s: %s", symbol, exc)
                if _refused(exc):
                    break
        if ok:
            self._mark("finnhub", None)
        return ok

    # ── everything at once ───────────────────────────────────────────────────

    def refresh(self, symbols: Sequence[str], start: Any, end: Any,
                earnings_ahead_days: int = 45,
                sources: Sequence[str] = ("alpaca_news", "sec_edgar", "finnhub")) -> Dict[str, dict]:
        """
        Refresh every configured source for ``symbols``; return ``status()``.

        Never raises.  The calendar file is re-read too, so an edit to it is
        picked up without a restart.
        """
        try:
            self.calendar.load()
            with self._lock:
                st = self._status["calendar_file"]
                st.checked_at = _now().isoformat(timespec="seconds")
                st.ok, st.error = (not self.calendar.error), self.calendar.error
                if st.ok:
                    st.last_ok = st.checked_at
            if "alpaca_news" in sources:
                self.refresh_news(symbols, start, end)
            if "sec_edgar" in sources:
                self.refresh_filings(symbols)
            if "finnhub" in sources:
                today = _now().tz_convert("America/New_York").tz_localize(None).normalize()
                self.refresh_earnings(symbols, today - pd.Timedelta(days=7),
                                      today + pd.Timedelta(days=earnings_ahead_days))
        except Exception as exc:                          # belt and braces: this runs in a thread
            logger.error("news: refresh failed: %s", exc)
        return self.status()
