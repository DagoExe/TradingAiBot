"""
tests/test_broker_resilience.py
===============================
How the bot behaves when Alpaca itself is the thing that is broken.

Measured 2026-09-11: ``GET /v2/clock`` answered HTTP 500 for several minutes.
``_with_retry`` only ever retried rate limits and network errors, so the
server error propagated; ``_check_market_hours`` — a startup courtesy that
decides whether to wait for the open — let it escape; and the process died on
every start, crash-looping under ``restart: unless-stopped`` with five
positions open. A broker having a bad minute must not take the bot down.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

import main
from broker.alpaca_client import AlpacaClient, _is_server_error


class _Response:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code


class _HttpError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"{status_code} Server Error")
        self.response = _Response(status_code)


class _ApiError(Exception):
    """Shaped like alpaca-py's APIError: no code in the message itself."""

    def __init__(self, status_code: int | None, message: str = "Internal Server Error"):
        super().__init__('{"message":"%s"}' % message)
        self._status_code = status_code

    @property
    def status_code(self):
        return self._status_code


# ---------------------------------------------------------------------------
# Recognising a server-side failure
# ---------------------------------------------------------------------------

class TestIsServerError:

    def test_status_code_attribute(self):
        assert _is_server_error(_ApiError(500)) is True
        assert _is_server_error(_ApiError(503)) is True

    def test_wrapped_http_error(self):
        """alpaca-py keeps the HTTP error but its own message has no code."""
        exc = _ApiError(None)
        exc.__cause__ = _HttpError(502)
        assert _is_server_error(exc) is True

    def test_message_text_alone_is_enough(self):
        assert _is_server_error(Exception("Internal Server Error")) is True
        assert _is_server_error(Exception("503 Server Error: Service Unavailable")) is True

    def test_client_errors_are_not_retried(self):
        """A 4xx is our fault and repeating it just repeats the mistake."""
        assert _is_server_error(_ApiError(422, "insufficient qty")) is False
        assert _is_server_error(_ApiError(403, "forbidden")) is False
        assert _is_server_error(Exception("client_order_id must be unique")) is False


# ---------------------------------------------------------------------------
# Retrying through an outage
# ---------------------------------------------------------------------------

class TestWithRetry:

    @pytest.fixture
    def client(self) -> AlpacaClient:
        return object.__new__(AlpacaClient)

    def test_server_error_is_retried_until_it_succeeds(self, client):
        call = MagicMock(side_effect=[_ApiError(500), _ApiError(500), "clock"])

        with patch("broker.alpaca_client.time.sleep"):
            assert client._with_retry(call) == "clock"

        assert call.call_count == 3

    def test_server_error_eventually_gives_up(self, client):
        call = MagicMock(side_effect=_ApiError(500))

        with patch("broker.alpaca_client.time.sleep"), pytest.raises(Exception):
            client._with_retry(call)

        assert call.call_count > 1, "a 5xx must be retried before giving up"

    def test_client_error_is_raised_immediately(self, client):
        call = MagicMock(side_effect=_ApiError(422, "insufficient qty"))

        with patch("broker.alpaca_client.time.sleep"), pytest.raises(Exception):
            client._with_retry(call)

        assert call.call_count == 1


# ---------------------------------------------------------------------------
# The startup check that must never be fatal
# ---------------------------------------------------------------------------

class TestMarketHoursCheckSurvivesAnOutage:

    def _trader(self, clock_side_effect):
        trader = object.__new__(main.LiveTrader)
        trader.alpaca_client = MagicMock()
        trader.alpaca_client.get_clock.side_effect = clock_side_effect
        trader._shutdown = MagicMock()
        return trader

    def test_unreachable_clock_does_not_stop_startup(self):
        """The bot has to come up: its positions are open either way."""
        trader = self._trader(_ApiError(500))

        trader._check_market_hours()      # must not raise

    def test_a_working_clock_is_still_used(self):
        trader = self._trader(None)
        trader.alpaca_client.get_clock.side_effect = None
        trader.alpaca_client.get_clock.return_value = {
            "is_open": True, "next_open": None, "next_close": None,
        }

        trader._check_market_hours()

        trader.alpaca_client.get_clock.assert_called_once()


# ---------------------------------------------------------------------------
# The fill stream: started, observable, restartable
# ---------------------------------------------------------------------------

class TestStreamStartup:
    """Subscribing registers a handler; something has to run the socket.

    Nothing did: start_streams() was called only from MarketData.start_stream(),
    which runs on intraday timeframes, so with timeframe=1Day the trade stream
    was subscribed and never started and no fill was ever delivered.
    """

    @pytest.fixture
    def client(self) -> AlpacaClient:
        c = object.__new__(AlpacaClient)
        c._data_stream    = None
        c._trade_stream   = None
        c._stream_threads = {}
        return c

    def test_starting_runs_each_subscribed_stream(self, client):
        client._trade_stream = MagicMock()

        with patch("broker.alpaca_client.threading.Thread") as thread:
            thread.return_value.is_alive.return_value = True
            client.start_streams()

        assert thread.call_count == 1
        assert client.stream_status() == {"trade-stream": True}

    def test_starting_twice_does_not_double_run_a_stream(self, client):
        """Anyone may call it; only one socket per stream may exist."""
        client._trade_stream = MagicMock()

        with patch("broker.alpaca_client.threading.Thread") as thread:
            thread.return_value.is_alive.return_value = True
            client.start_streams()
            client.start_streams()

        assert thread.call_count == 1

    def test_a_dead_thread_is_started_again(self, client):
        client._trade_stream = MagicMock()

        with patch("broker.alpaca_client.threading.Thread") as thread:
            thread.return_value.is_alive.return_value = False
            client.start_streams()
            client.start_streams()

        assert thread.call_count == 2
        assert client.stream_status() == {"trade-stream": False}

    def test_nothing_subscribed_starts_nothing(self, client):
        with patch("broker.alpaca_client.threading.Thread") as thread:
            client.start_streams()

        thread.assert_not_called()
        assert client.stream_status() == {}


class TestFillStreamWatchdog:

    def _trader(self, alive: bool):
        trader = object.__new__(main.LiveTrader)
        trader.dry_run            = False
        trader._fill_stream_alive = True
        trader.alpaca_client      = MagicMock()
        trader.alpaca_client.stream_status.return_value = {"trade-stream": alive}
        return trader

    def test_a_live_stream_is_left_alone(self):
        trader = self._trader(alive=True)

        trader._check_fill_stream()

        trader.alpaca_client.start_streams.assert_not_called()

    def test_a_dead_stream_is_restarted(self):
        trader = self._trader(alive=False)

        trader._check_fill_stream()

        trader.alpaca_client.start_streams.assert_called_once()


class TestHttpTimeout:
    """
    2026-10-22: a REST call in flight when the network dropped never returned
    — alpaca-py sets no timeout — and the single-threaded main loop stopped
    with it.  Every SDK request must carry a bounded timeout.
    """

    def test_default_timeout_is_added(self):
        from broker.alpaca_client import _HTTP_TIMEOUT, _apply_http_timeout

        session = MagicMock()
        original = session.request
        sdk = MagicMock(_session=session)

        _apply_http_timeout(sdk)
        sdk._session.request("GET", "https://paper-api.alpaca.markets/v2/account")

        assert original.call_args.kwargs["timeout"] == _HTTP_TIMEOUT

    def test_explicit_timeout_is_kept(self):
        from broker.alpaca_client import _apply_http_timeout

        session = MagicMock()
        original = session.request
        sdk = MagicMock(_session=session)

        _apply_http_timeout(sdk)
        sdk._session.request("GET", "https://x", timeout=5)

        assert original.call_args.kwargs["timeout"] == 5

    def test_client_without_session_is_left_alone(self):
        from broker.alpaca_client import _apply_http_timeout

        class _NoSession:
            pass

        _apply_http_timeout(_NoSession())    # must not raise

    def test_requests_timeout_is_retried_as_a_network_error(self):
        """A timed-out call must reach _with_retry's network branch."""
        import requests

        assert isinstance(requests.exceptions.ReadTimeout(), OSError)
