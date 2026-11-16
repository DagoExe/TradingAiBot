"""
core/news_filter.py
===================
The entry filter: scheduled events and news sentiment as a reason NOT to buy.

One rule, one place.  ``EntryFilter.assess()`` decides; the live session
planner (main.py) and the per-symbol back-test (backtest/backtester.py) both
call ``annotate()``, which writes the decision into each signal's metadata;
``RiskManager.validate_signal`` applies it.  There is no second copy of any
of the three.

What it can do — and nothing else
---------------------------------
* ``block``  — no new entry and no add in that symbol for the session.
* ``scale``  — the entry or add is taken at ``scale_mult`` of its size.

It never opens a position, never raises a size and never sells: a position
already held keeps its stop, its trailing ratchet and its circuit breakers
exactly as they are, and an order that reduces a position goes through the
risk manager untouched.  With ``enforce: false`` (shadow mode) it does not
even do the two things above: it only logs what it would have done.

When the decision is taken, and on what
---------------------------------------
The bot decides on the close of a daily bar (the *decision day*) and trades
in the next session (the *execution day*).  The filter reads only what was
public before the decision:

* a headline counts when its ``available_at`` falls in the ``lookback_hours``
  before the decision day's close (16:00 New York);
* a filing counts when SEC accepted it before that close;
* scheduled events (FOMC, CPI, payrolls, earnings) are on a calendar ahead
  of time, so they count by their date — see "Sessions" below.

News that comes out after the close and before the next open is therefore
NOT used, although the live bot could read it: that is the price of deciding
exactly as the back-test can.

Sessions
--------
A scheduled event has a *reaction session*: the first session that trades on
it.  ``before: n`` blocks the entries that would be made in the ``n``
sessions leading into the reaction, ``after: m`` the ones made in the ``m``
sessions from it:

    FOMC 14:00 on Wednesday (out during the session)
        before 1 → no entry at Wednesday's open
        after 1  → no entry at Thursday's open
    CPI 08:30 on Wednesday, earnings before the bell (already out at the open)
        before 1 → no entry at Tuesday's open
        after 1  → no entry at Wednesday's open
    earnings after Wednesday's close (Thursday opens on them)
        before 1 → no entry at Wednesday's open
        after 1  → no entry at Thursday's open

A filing is not scheduled: ``sec_8k.after: m`` blocks the entries decided on
the first ``m`` closes after SEC accepted it.

When a source is down
---------------------
Every rule needs to know its data is complete for the day it is judging: the
calendar file must reach that far, SEC and the headline cache must have been
read after the decision's cut-off, every headline must have a score.  A rule
that cannot be sure does nothing and names the source in
``FilterDecision.unavailable`` — the bot then trades as if the filter were
off and says so.  The filter never blocks on data it cannot vouch for.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from data import trading_calendar as cal
from data.news_feed import CalendarEvent, NewsFeed
from data.news_sentiment import SentimentStore

logger = logging.getLogger(__name__)

MACRO_KINDS   = ("fomc", "cpi", "nfp")
ACTIONS       = ("block", "scale")
METADATA_KEY  = "news_filter"

#: An earnings calendar read longer ago than this before a decision is not
#: trusted for it: companies confirm their dates only a few weeks ahead.
EARNINGS_CALENDAR_MAX_AGE = pd.Timedelta(days=3)


# ─────────────────────────────────────────────────────────────────────────────
# Settings
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Window:
    """Sessions to stand aside for: ``before`` leading into an event, ``after`` from it."""

    before: int = 0
    after:  int = 0

    @property
    def active(self) -> bool:
        return self.before > 0 or self.after > 0


@dataclass(frozen=True)
class FilterSettings:
    """``news:`` in settings.yaml, validated.  Every default is "off"."""

    enabled:           bool  = False
    enforce:           bool  = False
    action:            str   = "block"
    scale_mult:        float = 0.5
    calendar_enabled:  bool  = False
    windows:           Mapping[str, Window] = field(default_factory=dict)
    sec_8k_after:      int   = 0
    sentiment_enabled: bool  = False
    model:             str   = "finbert"
    lookback_hours:    float = 24.0
    min_items:         int   = 3
    max_symbols:       int   = 3
    threshold:         float = -0.30

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "FilterSettings":
        news = (config or {}).get("news") or {}
        action = str(news.get("action", "block")).lower()
        if action not in ACTIONS:
            raise ValueError(f"news.action must be one of {ACTIONS}, got {action!r}")
        cal_cfg = news.get("calendar") or {}
        windows = {}
        for kind in MACRO_KINDS + ("earnings",):
            raw = cal_cfg.get(kind) or {}
            windows[kind] = Window(max(0, int(raw.get("before", 0) or 0)),
                                   max(0, int(raw.get("after", 0) or 0)))
        sent = news.get("sentiment") or {}
        return cls(
            enabled           = bool(news.get("enabled", False)),
            enforce           = bool(news.get("enforce", False)),
            action            = action,
            scale_mult        = min(1.0, max(0.0, float(news.get("scale_mult", 0.5)))),
            calendar_enabled  = bool(cal_cfg.get("enabled", False)),
            windows           = windows,
            sec_8k_after      = max(0, int((cal_cfg.get("sec_8k") or {}).get("after", 0) or 0)),
            sentiment_enabled = bool(sent.get("enabled", False)),
            model             = str(sent.get("model", "finbert")),
            lookback_hours    = float(sent.get("lookback_hours", 24.0)),
            min_items         = max(1, int(sent.get("min_items", 3))),
            max_symbols       = max(1, int(sent.get("max_symbols", 3))),
            threshold         = float(sent.get("threshold", -0.30)),
        )


@dataclass
class FilterDecision:
    """What the filter says about one symbol for one execution session."""

    symbol:      str
    action:      str = "allow"            # allow | block | scale
    size_mult:   float = 1.0
    reasons:     List[str] = field(default_factory=list)
    unavailable: List[str] = field(default_factory=list)

    @property
    def hit(self) -> bool:
        return self.action != "allow"


def entry_blocked(signal: Any) -> bool:
    """True when the filter (enforced) forbids a new entry or an add on ``signal``."""
    meta = (getattr(signal, "metadata", None) or {}).get(METADATA_KEY) or {}
    return str(meta.get("action", "allow")) == "block"


# ─────────────────────────────────────────────────────────────────────────────
# The filter
# ─────────────────────────────────────────────────────────────────────────────

class EntryFilter:
    """
    Parameters
    ----------
    settings : FilterSettings
    feed     : NewsFeed — read from its cache only; this class never touches the network.
    scores   : SentimentStore (default: the one beside the feed's cache).
    """

    def __init__(self, settings: FilterSettings, feed: NewsFeed,
                 scores: Optional[SentimentStore] = None) -> None:
        self.settings = settings
        self.feed     = feed
        self.scores   = scores or SentimentStore(feed.cache_dir, settings.model)
        self._macro:   Optional[Dict[str, Tuple[np.ndarray, List[CalendarEvent]]]] = None
        self._company: Dict[str, tuple] = {}

    @classmethod
    def from_config(cls, config: Mapping[str, Any], feed: Optional[NewsFeed] = None,
                    offline: bool = True) -> Optional["EntryFilter"]:
        """The configured filter, or None when ``news.enabled`` is false."""
        settings = FilterSettings.from_config(config)
        if not settings.enabled:
            return None
        return cls(settings, feed or NewsFeed.from_config(config, offline=offline))

    def sources_needed(self, symbols: Iterable[str]) -> set:
        """
        The sources (names as in ``NewsFeed.status()``, plus ``news_sentiment``)
        the rules switched on need for ``symbols`` — what is worth an alert
        when it is down, as opposed to a source nobody is using.
        """
        s, need = self.settings, set()
        companies = [x for x in symbols if not self.feed.is_fund(x)]
        if s.calendar_enabled:
            if any(s.windows[k].active for k in MACRO_KINDS if k in s.windows):
                need.add("calendar_file")
            earnings = s.windows.get("earnings", Window())
            if companies and (earnings.active or s.sec_8k_after > 0):
                need.add("sec_edgar")
            if companies and earnings.before > 0:
                need.add("finnhub")
        if s.sentiment_enabled:
            need |= {"alpaca_news", "news_sentiment"}
        return need

    # ── scheduled events on the session grid ─────────────────────────────────

    @staticmethod
    def _reactions(event: CalendarEvent) -> List[Tuple[int, int]]:
        """
        ``(session index, 1 if the event comes out during that session else 0)``
        for an event; two candidates when its time of day is not known.
        """
        if event.timing == "auto":
            options = [cal.reaction_session(event.time)]
        else:
            day   = event.time.tz_convert(cal.NY).tz_localize(None).normalize()
            names = ("open", "after") if event.timing == "unknown" else (event.timing,)
            options = [cal.reaction_session(day, name) for name in names]
        return [(cal.session_index(day), 1 if timing == "intraday" else 0) for day, timing in options]

    def _grid(self, events: Sequence[CalendarEvent]) -> Tuple[np.ndarray, np.ndarray, List[CalendarEvent]]:
        idx, intr, src = [], [], []
        for ev in events:
            for i, during in self._reactions(ev):
                idx.append(i)
                intr.append(during)
                src.append(ev)
        return np.asarray(idx, dtype=int), np.asarray(intr, dtype=int), src

    def _macro_grid(self) -> Dict[str, tuple]:
        if self._macro is None:
            by_kind: Dict[str, List[CalendarEvent]] = {k: [] for k in MACRO_KINDS}
            for ev in self.feed.macro_events():
                if ev.kind in by_kind:
                    by_kind[ev.kind].append(ev)
            self._macro = {k: self._grid(v) for k, v in by_kind.items()}
        return self._macro

    def _company_grid(self, symbol: str) -> tuple:
        events = self.feed.company_events(symbol)
        cached = self._company.get(symbol)
        if cached is None or cached[0] is not events:        # the feed swaps the list on refresh
            earnings = [e for e in events if e.kind == "earnings"]
            filings  = [e for e in events if e.kind == "sec_8k"]
            cached   = (events, self._grid(earnings), filings)
            self._company[symbol] = cached
        return cached

    @staticmethod
    def _in_window(grid: tuple, exec_index: int, window: Window) -> List[str]:
        """What to say about each event of ``grid`` whose window covers an entry made at ``exec_index``."""
        idx, intr, src = grid
        if not len(idx) or not window.active:
            return []
        # sessions from the entry to the reaction; an event out DURING a
        # session is still ahead of an entry made at that session's open
        offset = idx - exec_index + intr
        hits   = np.nonzero((offset > -window.after) & (offset <= window.before))[0]
        return [_describe(src[i], int(idx[i] - exec_index), bool(intr[i])) for i in hits]

    # ── the decision ─────────────────────────────────────────────────────────

    def assess(self, symbol: str, decision_day: Any, exec_day: Any = None) -> FilterDecision:
        """
        May ``symbol`` be bought in the session ``exec_day`` (default: the one
        after ``decision_day``), given what was public at ``decision_day``'s close?
        """
        s      = self.settings
        symbol = str(symbol).upper()
        out    = FilterDecision(symbol)
        if not s.enabled:
            return out
        decision_day = cal.day_of(decision_day)
        exec_day     = cal.next_session(decision_day) if exec_day is None else cal.on_or_after(exec_day)
        exec_index   = cal.session_index(exec_day)
        cutoff       = cal.session_close(decision_day)

        if s.calendar_enabled:
            self._macro_rules(out, exec_index)
            if not self.feed.is_fund(symbol):
                self._company_rules(out, symbol, decision_day, exec_index, cutoff)
        if s.sentiment_enabled:
            self._sentiment_rule(out, symbol, cutoff)

        if out.reasons:
            out.action    = s.action
            out.size_mult = s.scale_mult if s.action == "scale" else 0.0
        return out

    def _macro_rules(self, out: FilterDecision, exec_index: int) -> None:
        active = {k: w for k, w in self.settings.windows.items() if k in MACRO_KINDS and w.active}
        if not active:
            return
        reach = cal.session_at(exec_index + max(w.before for w in active.values()))
        if not self.feed.calendar.covers(reach):
            out.unavailable.append("calendar_file")
            return
        grids = self._macro_grid()
        for kind, window in active.items():
            out.reasons.extend(self._in_window(grids[kind], exec_index, window))

    def _company_rules(self, out: FilterDecision, symbol: str, decision_day: pd.Timestamp,
                       exec_index: int, cutoff: pd.Timestamp) -> None:
        s = self.settings
        _, earnings, filings = self._company_grid(symbol)
        read = self.feed.filings_through(symbol)

        window = s.windows.get("earnings", Window())
        if window.active:
            first = cal.session_at(exec_index - window.after)
            last  = cal.session_at(exec_index + window.before)
            span  = self.feed.earnings_calendar_span(symbol)
            # The dates are known either because SEC was read after the whole
            # window was over (history: every release in it is on file), or
            # because a calendar read recently reaches the window's end and
            # what is already past is on it or on file at SEC.
            history  = read is not None and read >= cal.session_close(last)
            calendar = (span is not None and span[1] >= last
                        and span[2] >= cutoff - EARNINGS_CALENDAR_MAX_AGE
                        and (span[0] <= first or (read is not None and read >= cutoff)))
            if history or calendar:
                out.reasons.extend(self._in_window(earnings, exec_index, window))
            else:
                out.unavailable.append("earnings_calendar")

        if s.sec_8k_after > 0:
            if read is None or read < cutoff:
                out.unavailable.append("sec_edgar")
            else:
                d_index = cal.session_index(decision_day)
                for ev in filings:
                    if ev.time >= cutoff:
                        continue                        # not public at the decision
                    day   = cal.day_of(ev.time)
                    first = day if cal.is_session(day) and ev.time < cal.session_close(day) \
                        else cal.next_session(day)
                    if 0 <= d_index - cal.session_index(first) < s.sec_8k_after:
                        out.reasons.append(f"{ev.label} filed {ev.time.tz_convert(cal.NY):%Y-%m-%d %H:%M}")

    def sentiment(self, symbol: str, cutoff: pd.Timestamp) -> Tuple[Optional[float], int, bool]:
        """
        ``(mean score, headlines counted, complete)`` for the ``lookback_hours``
        before ``cutoff``.  ``complete`` is False when the headline cache does
        not cover the span or a headline in it has no score: the rule must
        then stand aside.  The mean is None with no headline to count.
        """
        s     = self.settings
        start = cutoff - pd.Timedelta(hours=s.lookback_hours)
        if not self.feed.news_covered(symbol, start, cutoff):
            return None, 0, False
        rows = self.feed.news(symbol, start, cutoff)
        rows = rows[rows["n_symbols"] <= s.max_symbols] if len(rows) else rows
        if not len(rows):
            return None, 0, True
        have   = self.scores.scores(symbol)
        values = [have.get(i) for i in rows["id"]]
        if any(v is None for v in values):
            return None, len(values), False
        return float(np.mean(values)), len(values), True

    def _sentiment_rule(self, out: FilterDecision, symbol: str, cutoff: pd.Timestamp) -> None:
        mean, n, complete = self.sentiment(symbol, cutoff)
        if not complete:
            out.unavailable.append("news_sentiment")
            return
        s = self.settings
        if mean is not None and n >= s.min_items and mean <= s.threshold:
            out.reasons.append(f"sentiment {mean:+.2f} over {n} headlines in {s.lookback_hours:.0f}h")

    # ── applying it to a session's signals ───────────────────────────────────

    def annotate(self, signals: Iterable[Any], decision_day: Any, exec_day: Any = None,
                 held: Iterable[str] = ()) -> List[dict]:
        """
        Judge every signal and write the verdict into ``signal.metadata``
        (read by ``RiskManager.validate_signal``).  In shadow mode
        (``enforce: false``) the metadata says "allow" and only the returned
        log rows say what would have happened.

        Returns one row per symbol the filter had something to say about:
        a hit, or a source it could not use.
        """
        s        = self.settings
        held     = {str(h).upper() for h in held}
        decision = cal.day_of(decision_day)
        session  = cal.next_session(decision) if exec_day is None else cal.on_or_after(exec_day)
        rows: List[dict] = []
        for sig in signals:
            try:
                verdict = self.assess(sig.symbol, decision, session)
            except Exception as exc:                 # a filter error must never stop a signal
                logger.error("news filter failed for %s: %s — signal left alone", sig.symbol, exc)
                verdict = FilterDecision(str(sig.symbol).upper(), unavailable=["filter_error"])
            reason = "; ".join(verdict.reasons)
            meta   = getattr(sig, "metadata", None)
            if not isinstance(meta, dict):
                meta = {}
                try:
                    sig.metadata = meta
                except Exception:
                    pass
            meta[METADATA_KEY] = {
                "action": verdict.action if s.enforce else "allow",
                "mult":   verdict.size_mult if s.enforce else 1.0,
                "reason": reason,
                "would":  verdict.action,
            }
            if verdict.hit or verdict.unavailable:
                rows.append({
                    "decision":     str(decision.date()),
                    "exec_session": str(session.date()),
                    "symbol":       verdict.symbol,
                    "action":       verdict.action,
                    "enforced":     bool(s.enforce and verdict.hit),
                    "held":         verdict.symbol in held,
                    "reasons":      reason,
                    "unavailable":  ",".join(verdict.unavailable),
                })
        return rows

    # ── what is coming (for the dashboards) ──────────────────────────────────

    def upcoming(self, day: Any, sessions: int = 5, symbols: Iterable[str] = ()) -> List[dict]:
        """
        Scheduled events whose reaction falls in the ``sessions`` sessions
        from ``day``, with the sessions in which they would stop an entry.
        """
        s     = self.settings
        start = cal.session_index(day)
        found: List[dict] = []

        def collect(grid: tuple, window: Window) -> None:
            idx, intr, src = grid
            for i in np.nonzero((idx >= start) & (idx < start + sessions))[0]:
                ev = src[i]
                # an entry at session e is stopped when −after < idx − e + intr ≤ before
                lo = int(idx[i] + intr[i] - window.before)
                hi = int(idx[i] + intr[i] + window.after - 1)
                found.append({
                    "kind": ev.kind, "symbol": ev.symbol, "label": ev.label,
                    "session": str(cal.session_at(int(idx[i])).date()),
                    "timing": "intraday" if intr[i] else "open",
                    "time": ev.time.isoformat(),
                    "blocks": [str(cal.session_at(e).date()) for e in range(lo, hi + 1)]
                              if window.active and s.calendar_enabled else [],
                })

        for kind, grid in self._macro_grid().items():
            collect(grid, s.windows.get(kind, Window()))
        for symbol in symbols:
            if not self.feed.is_fund(symbol):
                collect(self._company_grid(str(symbol).upper())[1], s.windows.get("earnings", Window()))
        seen, out = set(), []
        for row in sorted(found, key=lambda r: (r["session"], r["kind"], r["symbol"] or "")):
            key = (row["session"], row["kind"], row["symbol"])
            if key not in seen:
                seen.add(key)
                out.append(row)
        return out


def _describe(event: CalendarEvent, ahead: int, during: bool) -> str:
    """
    ``"FOMC later this session"``, ``"AAPL earnings in 1 session"``, ``"CPI
    before this open"``, ``"CPI 1 session ago"``.  ``ahead`` counts sessions
    from the entry's session to the one that reacts; ``during`` says the
    event comes out while that session is open.
    """
    if ahead > 0:
        when = f"in {ahead} session{'s' if ahead != 1 else ''}"
    elif ahead == 0:
        when = "later this session" if during else "before this open"
    else:
        when = f"{-ahead} session{'s' if ahead != -1 else ''} ago"
    return f"{event.label} {when}"
