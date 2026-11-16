"""
data/trading_calendar.py
========================
The NYSE's regular sessions, from the exchange's holiday rules — no network,
no extra dependency.

The event filter (core/news_filter.py) counts in SESSIONS, not days: "the
session before the CPI release" is a Friday when the release is on a Monday,
and the Wednesday when Thanksgiving sits in between.  The back-test could
read the sessions off its bars, but the live loop has to know tomorrow's
before it has a bar for it, and both must count the same way — so both ask
this module.  tests/test_trading_calendar.py checks it against every daily
bar in the local cache.

What it knows
-------------
* Weekends, and the nine (ten since 2022) holidays of NYSE Rule 7.2: New
  Year's Day, Martin Luther King Jr. Day, Washington's Birthday, Good Friday,
  Memorial Day, Juneteenth (from 2022), Independence Day, Labor Day,
  Thanksgiving and Christmas.  A holiday on a Sunday is kept on the Monday; one
  on a Saturday on the Friday — except New Year's Day, which is not moved back
  into the old year.
* The one-off closures in :data:`SPECIAL_CLOSURES` (days of mourning, the
  2012 storm).  A new one has to be added there by hand.

What it does not know
---------------------
* Early closes (13:00 on the day after Thanksgiving, Christmas Eve, July 3):
  :func:`session_close` always answers 16:00 New York.  The filter uses the
  close only as the cut-off for what a decision may have read; on a half day
  that lets in three hours of news published after the bell, all of it out
  long before the next session's orders.
"""

from __future__ import annotations

import datetime as dt
from functools import lru_cache
from typing import Iterable, Union

import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)

DateLike = Union[str, dt.date, dt.datetime, pd.Timestamp]

NY = "America/New_York"

#: One-off closures of the whole session that no rule produces.
SPECIAL_CLOSURES = (
    "2001-09-11", "2001-09-12", "2001-09-13", "2001-09-14",   # attacks of September 11
    "2004-06-11",                                             # mourning, President Reagan
    "2007-01-02",                                             # mourning, President Ford
    "2012-10-29", "2012-10-30",                               # hurricane Sandy
    "2018-12-05",                                             # mourning, President G. H. W. Bush
    "2025-01-09",                                             # mourning, President Carter
)

_FIRST, _LAST = "2000-01-01", "2040-12-31"


class _NYSEHolidays(AbstractHolidayCalendar):
    rules = [
        Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-06-19",
                observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


def day_of(value: DateLike) -> pd.Timestamp:
    """``value`` as a naive midnight date.  A timestamp with a zone gives its New York date."""
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(NY).tz_localize(None)
    return ts.normalize()


_day = day_of


@lru_cache(maxsize=1)
def _all_sessions() -> pd.DatetimeIndex:
    days     = pd.bdate_range(_FIRST, _LAST)
    holidays = _NYSEHolidays().holidays(_FIRST, _LAST)
    closed   = holidays.union(pd.DatetimeIndex(SPECIAL_CLOSURES))
    return days.difference(closed)


def sessions(start: DateLike, end: DateLike) -> pd.DatetimeIndex:
    """Every session from ``start`` to ``end``, both included, as naive dates."""
    all_ = _all_sessions()
    return all_[(all_ >= _day(start)) & (all_ <= _day(end))]


def is_session(day: DateLike) -> bool:
    """True when the exchange holds a regular session on ``day``."""
    return _day(day) in _all_sessions()


def session_index(day: DateLike) -> int:
    """
    Position of the first session on or after ``day`` in the calendar.

    The difference of two of these is a distance in sessions; on its own the
    number means nothing.
    """
    return int(_all_sessions().searchsorted(_day(day), side="left"))


def session_at(index: int) -> pd.Timestamp:
    """The session at calendar position ``index`` (see :func:`session_index`)."""
    return _all_sessions()[index]


def on_or_after(day: DateLike) -> pd.Timestamp:
    """``day`` itself when it is a session, otherwise the next one."""
    return session_at(session_index(day))


def next_session(day: DateLike, n: int = 1) -> pd.Timestamp:
    """The ``n``-th session strictly after ``day``."""
    return session_at(int(_all_sessions().searchsorted(_day(day), side="right")) + n - 1)


def previous_session(day: DateLike, n: int = 1) -> pd.Timestamp:
    """The ``n``-th session strictly before ``day``."""
    return session_at(session_index(day) - n)


def session_open(day: DateLike) -> pd.Timestamp:
    """09:30 New York on ``day``, as a UTC timestamp."""
    return (_day(day) + pd.Timedelta(hours=9, minutes=30)).tz_localize(NY).tz_convert("UTC")


def session_close(day: DateLike) -> pd.Timestamp:
    """16:00 New York on ``day``, as a UTC timestamp (early closes are not modelled)."""
    return (_day(day) + pd.Timedelta(hours=16)).tz_localize(NY).tz_convert("UTC")


def reaction_session(when: pd.Timestamp, timing: str = "auto") -> tuple[pd.Timestamp, str]:
    """
    The first session that trades on something made public at ``when`` (a
    timestamp with a zone), and how: ``("…", "intraday")`` when it comes out
    while that session is open, ``("…", "open")`` when it is already out at
    the bell — before 09:30 that morning, or after the previous close.

    ``timing`` forces the answer for sources that only give a date and a
    label: ``open`` (out before that day's bell), ``after`` (out after that
    day's close: the NEXT session opens on it) or ``intraday``.  A value
    without a zone is read as New York wall-clock time, so a bare date is
    that calendar day.
    """
    ts  = pd.Timestamp(when)
    if ts.tzinfo is None:
        day = ts.normalize()
        ts  = ts.tz_localize(NY)
    else:
        day = _day(ts)
    if timing == "open":
        return on_or_after(day), "open"
    if timing == "after":
        return next_session(day), "open"
    if timing == "intraday":
        return on_or_after(day), ("intraday" if is_session(day) else "open")
    if not is_session(day) or ts < session_open(day):
        return on_or_after(day), "open"
    if ts >= session_close(day):
        return next_session(day), "open"
    return day, "intraday"


def as_dates(values: Iterable[DateLike]) -> list[pd.Timestamp]:
    """Normalise an iterable of dates (convenience for callers and tests)."""
    return [_day(v) for v in values]
