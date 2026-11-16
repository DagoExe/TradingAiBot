"""
tools/evaluate.py --blocked: what became of the entries the news filter
refuses, read off the run in which it only watched.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import evaluate as ev


def _fill(day, symbol, side, qty, price, kind="order", fee=0.0):
    return {"timestamp": f"{day} 05:00:00+00:00", "symbol": symbol, "side": side, "qty": qty,
            "price": price, "notional": qty * price, "slippage": 0.0, "fee": fee, "kind": kind,
            "opens": side == "buy"}


FILLS = pd.DataFrame([
    _fill("2024-03-04", "AAPL", "buy", 10, 100.0),                 # trip 1: stopped at a loss
    _fill("2024-03-06", "AAPL", "sell", 10, 97.0, "stop", fee=0.01),
    _fill("2024-03-07", "AAPL", "buy", 10, 98.0),                  # trip 2: add, trim, stopped in profit
    _fill("2024-03-08", "AAPL", "buy", 5, 100.0),
    _fill("2024-03-11", "AAPL", "sell", 5, 104.0),
    _fill("2024-03-12", "AAPL", "sell", 10, 105.0, "stop"),
    _fill("2024-03-05", "MSFT", "buy", 4, 400.0),                  # liquidated by the breaker
    _fill("2024-03-13", "MSFT", "sell", 4, 380.0, "breaker"),
    _fill("2024-03-14", "MSFT", "buy", 4, 390.0),                  # still open at the end
])


def test_round_trips_from_the_fills():
    trips = ev.round_trips(FILLS)
    got = [(r.symbol, r.entry, r.exit, r.exit_kind) for r in trips.iloc[:3].itertuples()]
    assert got == [("AAPL", "2024-03-04", "2024-03-06", "stop"),
                   ("AAPL", "2024-03-07", "2024-03-12", "stop"),
                   ("MSFT", "2024-03-05", "2024-03-13", "breaker")]
    last = trips.iloc[3]
    assert (last["symbol"], last["entry"], last["exit_kind"]) == ("MSFT", "2024-03-14", "open")
    assert pd.isna(last["exit"])
    assert trips["pnl"].iloc[0] == pytest.approx((970.0 - 0.01) / 1000.0 - 1.0)       # the fee is a cost
    assert trips["pnl"].iloc[1] == pytest.approx((5 * 104.0 + 10 * 105.0) / (980.0 + 500.0) - 1.0)
    assert trips["pnl"].iloc[2] == pytest.approx(-0.05)
    assert pd.isna(trips["pnl"].iloc[3])


def test_timestamps_without_a_zone_are_dates_already():
    fills = FILLS.assign(timestamp=FILLS["timestamp"].str.slice(0, 10))
    assert list(ev.round_trips(fills)["entry"])[:2] == ["2024-03-04", "2024-03-07"]


def test_no_fills_no_trips():
    assert len(ev.round_trips(pd.DataFrame())) == 0
    assert len(ev.blocked_trades(pd.DataFrame(), pd.DataFrame())) == 0


LOG = pd.DataFrame([
    # the filter would have refused AAPL's first entry: it ended in a loss
    {"decision": "2024-03-01", "exec_session": "2024-03-04", "symbol": "AAPL", "action": "block",
     "enforced": False, "held": False, "reasons": "sentiment -0.45 over 4 headlines in 24h", "unavailable": ""},
    # … and MSFT's, for two reasons at once
    {"decision": "2024-03-04", "exec_session": "2024-03-05", "symbol": "MSFT", "action": "block",
     "enforced": False, "held": False, "reasons": "CPI in 1 session; MSFT earnings in 1 session", "unavailable": ""},
    # a verdict on a day the bot bought nothing: no trade behind it
    {"decision": "2024-03-05", "exec_session": "2024-03-06", "symbol": "NVDA", "action": "block",
     "enforced": False, "held": False, "reasons": "FOMC later this session", "unavailable": ""},
    # an add refused on a held position: not an entry
    {"decision": "2024-03-07", "exec_session": "2024-03-08", "symbol": "AAPL", "action": "block",
     "enforced": False, "held": True, "reasons": "NFP in 1 session", "unavailable": ""},
    # a source that was down: a row, but no verdict
    {"decision": "2024-03-06", "exec_session": "2024-03-07", "symbol": "AAPL", "action": "allow",
     "enforced": False, "held": False, "reasons": "", "unavailable": "news_sentiment"},
])


def test_only_refusals_with_an_entry_behind_them_are_counted():
    hit = ev.blocked_trades(FILLS, LOG)
    assert [(r.symbol, r.entry) for r in hit.itertuples()] == [("AAPL", "2024-03-04"), ("MSFT", "2024-03-05")]
    assert list(hit["sentiment"]) == [True, False]
    assert list(hit["CPI"]) == [False, True] and list(hit["earnings"]) == [False, True]
    assert not hit["FOMC"].any() and not hit["NFP"].any()
    stats = ev._trip_stats(hit)
    assert stats["n"] == 2 and stats["closed"] == 2 and stats["win"] == 0.0
    assert stats["mean"] == pytest.approx((-0.03001 - 0.05) / 2, abs=1e-6)
    every = ev._trip_stats(ev.round_trips(FILLS))
    assert every["n"] == 4 and every["closed"] == 3 and every["win"] == pytest.approx(1 / 3)


def test_the_report_prints(capsys):
    fills = FILLS.assign(variant="shadow", window="S18", mode="full")
    log   = LOG.assign(variant="shadow", window="S18", mode="full")
    ev.print_blocked(fills, log, "shadow")
    out = capsys.readouterr().out
    assert "refused by the filter" in out and "… for sentiment" in out and "… for earnings" in out
    assert "verdicts: 4 (3 on a symbol not held, of which 2 had an entry behind them; 1 on a held symbol" in out


def test_a_position_held_at_the_end_of_a_fold_ends_there():
    """The walk-forward starts each fold flat; the log says so, and the costs leave that line out."""
    fills = pd.DataFrame([
        _fill("2024-03-04", "AAPL", "buy", 10, 100.0),
        _fill("2024-03-08", "AAPL", "sell", 10, 103.0, "fold"),        # last close of the fold
        _fill("2024-03-12", "AAPL", "buy", 10, 104.0),                 # bought again in the next
        _fill("2024-03-13", "AAPL", "sell", 10, 101.0, "stop"),
    ])
    trips = ev.round_trips(fills)
    assert [(r.entry, r.exit, r.exit_kind) for r in trips.itertuples()] == [
        ("2024-03-04", "2024-03-08", "fold"), ("2024-03-12", "2024-03-13", "stop")]
    assert trips["pnl"].iloc[0] == pytest.approx(0.03)
    nav = pd.Series(1000.0, index=pd.bdate_range("2024-03-01", periods=253))
    with_fold = ev.cost_metrics(fills.assign(timestamp=pd.to_datetime(fills["timestamp"])), nav)
    without   = ev.cost_metrics(fills[fills["kind"] != "fold"].assign(
        timestamp=lambda d: pd.to_datetime(d["timestamp"])), nav)
    assert with_fold == without and with_fold["sells_yr"] == pytest.approx(1.0)
