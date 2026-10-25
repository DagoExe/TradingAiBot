"""Feed selection for historical bar requests (SIP for old ranges, configured feed otherwise)."""
from __future__ import annotations

import pandas as pd
import pytest

from broker.alpaca_client import _historical_data_feed

pytest.importorskip("alpaca.data.enums")
from alpaca.data.enums import DataFeed  # noqa: E402


@pytest.fixture(autouse=True)
def _iex_env(monkeypatch):
    monkeypatch.setenv("ALPACA_DATA_FEED", "iex")


def _ago(**kw) -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC") - pd.Timedelta(**kw)


def test_old_range_uses_sip_even_when_env_says_iex():
    assert _historical_data_feed(pd.Timestamp("2024-01-01", tz="UTC")) == DataFeed.SIP


def test_range_ending_just_over_threshold_uses_sip():
    assert _historical_data_feed(_ago(minutes=25)) == DataFeed.SIP


def test_range_reaching_now_keeps_configured_feed():
    assert _historical_data_feed(_ago(minutes=1)) == DataFeed.IEX
    assert _historical_data_feed(pd.Timestamp.now(tz="UTC")) == DataFeed.IEX


def test_open_ended_range_keeps_configured_feed():
    assert _historical_data_feed(None) == DataFeed.IEX


def test_open_ended_range_honours_sip_env(monkeypatch):
    monkeypatch.setenv("ALPACA_DATA_FEED", "sip")
    assert _historical_data_feed(None) == DataFeed.SIP
