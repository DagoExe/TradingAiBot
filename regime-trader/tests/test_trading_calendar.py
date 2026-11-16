"""The NYSE session calendar the event filter counts with (data/trading_calendar.py)."""
from __future__ import annotations

import glob
import pickle
from pathlib import Path

import pandas as pd
import pytest

from data import trading_calendar as cal

ROOT = Path(__file__).resolve().parent.parent


def test_weekends_and_the_rule_holidays_are_closed():
    closed = ["2024-01-01", "2024-01-15", "2024-02-19", "2024-03-29", "2024-05-27", "2024-06-19",
              "2024-07-04", "2024-09-02", "2024-11-28", "2024-12-25", "2024-06-01", "2024-06-02"]
    assert not any(cal.is_session(d) for d in closed)
    assert all(cal.is_session(d) for d in ["2024-01-02", "2024-07-03", "2024-11-29", "2024-12-24"])
    assert len(cal.sessions("2024-01-01", "2024-12-31")) == 252


def test_observance_rules():
    assert not cal.is_session("2021-07-05")          # July 4 on a Sunday: kept on the Monday
    assert not cal.is_session("2020-07-03")          # July 4 on a Saturday: kept on the Friday
    assert not cal.is_session("2021-12-24")          # Christmas on a Saturday
    assert cal.is_session("2021-12-31")              # New Year on a Saturday is NOT moved back
    assert not cal.is_session("2023-01-02")          # New Year on a Sunday: the Monday
    assert cal.is_session("2021-06-18") and cal.is_session("2021-06-21")   # no Juneteenth before 2022
    assert not cal.is_session("2022-06-20")          # first Juneteenth, a Sunday: the Monday
    assert not cal.is_session("2018-12-05") and not cal.is_session("2025-01-09")   # days of mourning


def test_stepping_between_sessions():
    fri, mon = pd.Timestamp("2024-05-24"), pd.Timestamp("2024-05-28")     # Memorial Day in between
    assert cal.next_session(fri) == mon and cal.previous_session(mon) == fri
    assert cal.next_session("2024-05-25") == mon and cal.on_or_after("2024-05-25") == mon
    assert cal.on_or_after(fri) == fri
    assert cal.next_session(fri, 3) == pd.Timestamp("2024-05-30")
    assert cal.session_index(mon) - cal.session_index(fri) == 1
    assert cal.session_at(cal.session_index("2024-05-26")) == mon


def test_open_and_close_follow_new_york_time():
    assert cal.session_close("2024-01-10") == pd.Timestamp("2024-01-10 21:00", tz="UTC")   # winter
    assert cal.session_close("2024-07-10") == pd.Timestamp("2024-07-10 20:00", tz="UTC")   # summer
    assert cal.session_open("2024-07-10") == pd.Timestamp("2024-07-10 13:30", tz="UTC")
    # a daily bar stamped 04:00 UTC belongs to that New York date
    assert cal.session_close(pd.Timestamp("2024-07-10 04:00", tz="UTC")) == cal.session_close("2024-07-10")


@pytest.mark.parametrize("when, expected", [
    ("2024-06-12 08:30", ("2024-06-12", "open")),        # CPI: out before the bell
    ("2024-06-12 14:00", ("2024-06-12", "intraday")),    # FOMC: out while the session is open
    ("2024-06-12 16:05", ("2024-06-13", "open")),        # earnings after the close
    ("2024-06-14 17:00", ("2024-06-17", "open")),        # Friday evening: Monday opens on it
    ("2024-06-15 11:00", ("2024-06-17", "open")),        # a Saturday
    ("2024-07-04 10:00", ("2024-07-05", "open")),        # a holiday
])
def test_reaction_session(when, expected):
    ts = pd.Timestamp(when, tz="America/New_York")
    session, timing = cal.reaction_session(ts)
    assert (str(session.date()), timing) == expected


def test_reaction_session_from_a_date_and_a_label():
    day = pd.Timestamp("2024-06-12")                 # a bare date is that New York day
    assert cal.reaction_session(day, "open") == (pd.Timestamp("2024-06-12"), "open")
    assert cal.reaction_session(day, "after") == (pd.Timestamp("2024-06-13"), "open")
    assert cal.reaction_session(day, "intraday") == (pd.Timestamp("2024-06-12"), "intraday")
    assert cal.reaction_session(pd.Timestamp("2024-06-15"), "intraday") == (pd.Timestamp("2024-06-17"), "open")
    # with a zone it is an instant: midnight UTC is still the evening before in New York
    assert cal.reaction_session(pd.Timestamp("2024-06-12", tz="UTC"))[0] == pd.Timestamp("2024-06-12")


def test_matches_every_daily_bar_in_the_local_cache():
    """The sessions the rules give ARE the days SPY traded, for every cached span."""
    files = sorted(glob.glob(str(ROOT / "data" / "cache" / "bars_*.pkl")))
    if not files:
        pytest.skip("no cached bars on this machine")
    checked = 0
    for path in files:
        with open(path, "rb") as fh:
            bars = pickle.load(fh)
        if not isinstance(bars.index, pd.MultiIndex) or "SPY" not in bars.index.get_level_values("symbol"):
            continue
        stamps = bars.xs("SPY", level="symbol").index
        days   = pd.DatetimeIndex(sorted({cal._day(ts) for ts in stamps}))
        want   = cal.sessions(days[0], days[-1])
        assert list(days) == list(want), (
            Path(path).name, sorted(set(days) ^ set(want))[:10])
        checked += 1
    assert checked > 0
