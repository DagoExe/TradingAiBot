"""
broker/alpaca_client.py
=======================
Authenticated Alpaca REST + WebSocket client wrapper.

Security contract
-----------------
* Credentials are ALWAYS loaded from environment variables or .env file.
* NEVER hardcode API keys.  .env is in .gitignore and must NEVER be committed.
* Paper trading is the DEFAULT (paper=True).  Live trading requires an
  explicit interactive confirmation that cannot be bypassed programmatically.

Endpoints
---------
  Paper : https://paper-api.alpaca.markets  (DEFAULT)
  Live  : https://api.alpaca.markets

Dependencies
------------
  pip install alpaca-py  (package name: alpaca-py, import name: alpaca)

Retry / reconnect policy
------------------------
  All REST calls go through _with_retry() which applies exponential back-off
  (1 s → 2 s → 4 s … capped at 60 s) on HTTP 429 and transient network errors.
  WebSocket streams auto-reconnect with the same back-off schedule.

Usage
-----
    from broker.alpaca_client import AlpacaClient
    client = AlpacaClient()          # reads from .env
    account = client.get_account()
    client.health_check()
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ─── Optional alpaca-py import ────────────────────────────────────────────────
# Importing this module never raises ImportError — the RuntimeError is deferred
# until the first method call that requires the SDK.

_ALPACA_AVAILABLE = False
try:
    from alpaca.trading.client import TradingClient
    from alpaca.trading.stream import TradingStream
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.live import StockDataStream
    from alpaca.trading.requests import (
        GetOrdersRequest,
        GetPortfolioHistoryRequest,
    )
    from alpaca.trading.enums import QueryOrderStatus
    from alpaca.data.requests import (
        StockBarsRequest,
        StockLatestBarRequest,
        StockLatestQuoteRequest,
        StockSnapshotRequest,
    )
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
    _ALPACA_AVAILABLE = True
except ImportError:  # pragma: no cover
    # Type stubs so the rest of the module can reference the names
    TradingClient = None           # type: ignore[assignment,misc]
    TradingStream = None           # type: ignore[assignment,misc]
    StockHistoricalDataClient = None  # type: ignore[assignment,misc]
    StockDataStream = None         # type: ignore[assignment,misc]
    TimeFrame = None               # type: ignore[assignment,misc]
    TimeFrameUnit = None           # type: ignore[assignment,misc]


# ─── Constants ────────────────────────────────────────────────────────────────

_PAPER_URL      = "https://paper-api.alpaca.markets"
_LIVE_URL       = "https://api.alpaca.markets"
_DATA_URL       = "https://data.alpaca.markets"

_BACKOFF_BASE   = 1.0    # initial retry delay in seconds
_BACKOFF_FACTOR = 2.0    # multiplier per retry
_BACKOFF_MAX    = 60.0   # cap on retry delay
_MAX_RETRIES    = 5      # attempts before re-raising

# (connect, read) seconds for every REST call.  alpaca-py passes no timeout
# to requests, which means "wait forever": on 2026-10-22 a request in flight
# when the network dropped at 12:49 UTC never returned, and since the main
# loop is a single thread, position sync, stop sweep, bar processing and the
# dashboard all stopped with it — 25 minutes of silence going into the open.
# A timeout raises requests' Timeout, an OSError, so _with_retry treats it
# like any other network error.
_HTTP_TIMEOUT   = (10.0, 30.0)


def _apply_http_timeout(sdk_client: Any) -> None:
    """
    Give an alpaca-py REST client's requests.Session a default timeout.

    The SDK keeps its session in the private ``_session`` attribute; if a
    future version renames it, this logs and leaves the client as it was
    rather than breaking the connection.
    """
    session = getattr(sdk_client, "_session", None)
    if session is None or not hasattr(session, "request"):
        logger.warning(
            "%s has no requests session to bound — REST calls run without "
            "a timeout", type(sdk_client).__name__,
        )
        return
    original = session.request

    def request(method, url, **kwargs):
        kwargs.setdefault("timeout", _HTTP_TIMEOUT)
        return original(method, url, **kwargs)

    session.request = request


def _rest_data_feed():
    """
    DataFeed for historical / latest-data REST requests.

    Free Alpaca accounts cannot query recent SIP data (the API rejects with
    "subscription does not permit querying recent SIP data"); IEX is available
    on every plan.  Set ALPACA_DATA_FEED=sip if the account has a paid
    market-data subscription.
    """
    from alpaca.data.enums import DataFeed
    name = os.environ.get("ALPACA_DATA_FEED", "iex").strip().lower()
    return DataFeed.SIP if name == "sip" else DataFeed.IEX


# SIP data older than this is available on every plan, free included.
_SIP_HISTORY_DELAY = pd.Timedelta(minutes=20)


def _historical_data_feed(end: Optional[pd.Timestamp]):
    """
    DataFeed for a historical bar request ending at ``end``.

    The free-plan IEX feed has an incomplete history (e.g. SPY starts in
    2018-11 with a 634-day hole, QQQ in 2020-07), which silently starves the
    back-test.  SIP is permitted for data older than 15 minutes on every
    plan, so a range that ends well in the past uses SIP regardless of
    ALPACA_DATA_FEED; anything reaching up to "now" keeps the configured feed.
    """
    from alpaca.data.enums import DataFeed
    if end is not None and end <= pd.Timestamp.now(tz="UTC") - _SIP_HISTORY_DELAY:
        return DataFeed.SIP
    return _rest_data_feed()


# ─────────────────────────────────────────────────────────────────────────────
# Configuration dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class AlpacaConfig:
    """
    Connection settings resolved from environment variables.

    Attributes
    ----------
    api_key    : Alpaca API key ID.
    secret_key : Alpaca API secret key.
    paper      : True  → paper endpoint (default, safe).
                 False → live endpoint (requires interactive confirmation).
    base_url   : Auto-derived REST endpoint URL.
    data_url   : Alpaca market-data base URL.
    """

    api_key:    str
    secret_key: str
    paper:      bool = True
    base_url:   str  = field(init=False)
    data_url:   str  = field(init=False, default=_DATA_URL)

    def __post_init__(self) -> None:
        self.base_url = _PAPER_URL if self.paper else _LIVE_URL


# ─────────────────────────────────────────────────────────────────────────────
# AlpacaClient
# ─────────────────────────────────────────────────────────────────────────────

class AlpacaClient:
    """
    Thin, opinionated wrapper around alpaca-py.

    All SDK objects are created lazily on first use (_ensure_connected).
    Every REST call passes through _with_retry for automatic back-off.
    WebSocket streams run in daemon threads and reconnect on failure.

    Parameters
    ----------
    config                 : AlpacaConfig | None
        If None, credentials are read from ALPACA_API_KEY / ALPACA_SECRET_KEY
        environment variables (loaded by python-dotenv in main.py).
    skip_live_confirmation : bool
        Set True only in automated tests; NEVER in production.
    """

    def __init__(
        self,
        config: Optional[AlpacaConfig] = None,
        skip_live_confirmation: bool = False,
    ) -> None:
        _require_alpaca_py()

        self._config = config or self._load_from_env()

        # Live-trading safety gate
        if not self._config.paper and not skip_live_confirmation:
            self._confirm_live_trading()

        self._rest_client:  Optional[Any] = None   # TradingClient
        self._data_client:  Optional[Any] = None   # StockHistoricalDataClient
        self._data_stream:  Optional[Any] = None   # StockDataStream
        self._trade_stream: Optional[Any] = None   # TradingStream
        # name → thread actually running that stream, so start_streams() can
        # be called by anyone without starting a second copy of one.
        self._stream_threads: Dict[str, threading.Thread] = {}
        self._connected     = False

        logger.info(
            "AlpacaClient ready  paper=%s  url=%s",
            self._config.paper, self._config.base_url,
        )

    # ── Account / portfolio ───────────────────────────────────────────────────

    def get_account(self) -> Dict[str, Any]:
        """
        Fetch account details: equity, buying power, status, PDT flag, etc.

        Returns
        -------
        dict
        """
        self._ensure_connected()
        account = self._with_retry(self._rest_client.get_account)
        return self._account_to_dict(account)

    def get_positions(self) -> List[Dict[str, Any]]:
        """
        Return all open positions as plain dicts.

        Returns
        -------
        list[dict]
            Each dict has keys: symbol, qty, qty_available, side,
            avg_entry_price, current_price, market_value, unrealized_pl,
            unrealized_plpc.
        """
        self._ensure_connected()
        positions = self._with_retry(self._rest_client.get_all_positions)
        return [self._position_to_dict(p) for p in positions]

    def get_position(self, symbol: str) -> Optional[Dict[str, Any]]:
        """
        Return one open position as a plain dict, or None when flat.

        The authoritative share count for a sell: ``qty_available`` excludes
        shares Alpaca is holding against open orders, and selling more than
        that is rejected outright.

        Parameters
        ----------
        symbol : str

        Returns
        -------
        dict | None   None when there is no open position for the symbol.
        """
        self._ensure_connected()
        try:
            pos = self._with_retry(self._rest_client.get_open_position, symbol)
        except Exception as exc:
            # alpaca-py raises (404) rather than returning None when flat
            logger.debug("get_position: no open position for %s (%s)", symbol, exc)
            return None
        return self._position_to_dict(pos) if pos is not None else None

    _ORDER_STATUS = {
        "all":    QueryOrderStatus.ALL,
        "open":   QueryOrderStatus.OPEN,
        "closed": QueryOrderStatus.CLOSED,
    }

    def get_order_history(
        self,
        status:  str = "all",
        limit:   int = 100,
        after:   Optional[str] = None,
        symbols: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Return recent order history.

        Parameters
        ----------
        status  : str   "all" | "open" | "closed"
        limit   : int
        after   : str | None   ISO-8601 datetime lower bound.
        symbols : list[str] | None   Restrict to these symbols.

        Returns
        -------
        list[dict]
        """
        self._ensure_connected()
        request = GetOrdersRequest(
            # `status` used to be ignored here (always QueryOrderStatus.ALL),
            # so a caller asking for "open" silently got everything instead.
            status  = self._ORDER_STATUS.get(status, QueryOrderStatus.ALL),
            limit   = limit,
            after   = pd.Timestamp(after) if after else None,
            symbols = list(symbols) if symbols else None,
        )
        orders = self._with_retry(self._rest_client.get_orders, request)
        return [self._order_to_dict(o) for o in orders]

    def is_market_open(self) -> bool:
        """Return True if the US equity market is currently open."""
        self._ensure_connected()
        clock = self._with_retry(self._rest_client.get_clock)
        return bool(clock.is_open)

    def get_clock(self) -> Dict[str, Any]:
        """
        Return market clock information.

        Returns
        -------
        dict  with keys: is_open, timestamp, next_open, next_close.
        """
        self._ensure_connected()
        clock = self._with_retry(self._rest_client.get_clock)
        return {
            "is_open":    bool(clock.is_open),
            "timestamp":  pd.Timestamp(clock.timestamp),
            "next_open":  pd.Timestamp(clock.next_open),
            "next_close": pd.Timestamp(clock.next_close),
        }

    def get_available_margin(self) -> Dict[str, float]:
        """
        Return buying power and margin breakdown.

        Keys
        ----
        equity                 Total NAV.
        buying_power           Total available buying power.
        regt_buying_power      RegT (overnight) buying power — up to 2× for Reg T.
        daytrading_buying_power  Intraday BP — up to 4× if PDT account ($25k+).
        maintenance_margin     Minimum margin requirement.
        margin_used            equity − buying_power (≥ 0 when leveraged).
        effective_leverage     buying_power / equity.

        Returns
        -------
        dict[str, float]
        """
        self._ensure_connected()
        account = self._with_retry(self._rest_client.get_account)
        equity  = float(account.equity         or 0)
        bp      = float(account.buying_power   or 0)
        regt    = float(account.regt_buying_power or 0)
        dt_bp   = float(account.daytrading_buying_power or 0)
        maint   = float(account.maintenance_margin or 0)
        return {
            "equity":                   equity,
            "buying_power":             bp,
            "regt_buying_power":        regt,
            "daytrading_buying_power":  dt_bp,
            "maintenance_margin":       maint,
            "margin_used":              max(0.0, equity - bp),
            "effective_leverage":       bp / max(equity, 1.0),
        }

    def get_portfolio_history(
        self,
        period:    str = "1M",
        timeframe: str = "1D",
    ) -> pd.DataFrame:
        """
        Retrieve the equity curve from Alpaca.

        Parameters
        ----------
        period    : str   "1D", "1W", "1M", "3M", "6M", "1A"
        timeframe : str   "1Min", "5Min", "15Min", "1H", "1D"

        Returns
        -------
        pd.DataFrame  indexed by timestamp with columns:
            equity, profit_loss, profit_loss_pct, base_value.
        """
        self._ensure_connected()
        request = GetPortfolioHistoryRequest(period=period, timeframe=timeframe)
        hist    = self._with_retry(self._rest_client.get_portfolio_history, request)
        timestamps = [pd.Timestamp(ts, unit="s", tz="UTC") for ts in hist.timestamp]
        return pd.DataFrame({
            "timestamp":       timestamps,
            "equity":          [float(v) for v in hist.equity],
            "profit_loss":     [float(v) for v in hist.profit_loss],
            "profit_loss_pct": [float(v) for v in hist.profit_loss_pct],
            "base_value":      float(hist.base_value),
        }).set_index("timestamp")

    # ── Market data — REST ────────────────────────────────────────────────────

    def get_bars(
        self,
        symbols:    List[str],
        timeframe:  str,
        start:      str,
        end:        Optional[str] = None,
        limit:      Optional[int] = None,
        adjustment: str  = "all",
    ) -> pd.DataFrame:
        """
        Fetch historical OHLCV bars for one or more symbols.

        Parameters
        ----------
        symbols    : list[str]
        timeframe  : str   e.g. "1Day", "1Hour", "5Min"
        start      : str   ISO-8601 date/datetime (UTC assumed if no tz).
        end        : str | None   Defaults to most-recent available bar.
        limit      : int | None   Cap on the TOTAL bars across all symbols (Alpaca
                     applies it to the whole response, not per symbol, and
                     returns symbols alphabetically — a cap silently drops the
                     last symbols).  None (default) pages through everything.
        adjustment : str   "raw" | "split" | "dividend" | "all"

        Returns
        -------
        pd.DataFrame
            Multi-index (symbol, timestamp); columns: open, high, low,
            close, volume, trade_count, vwap.
        """
        self._ensure_connected()
        tf = self._parse_timeframe(timeframe)
        start_ts = pd.Timestamp(start, tz="UTC")
        end_ts   = pd.Timestamp(end, tz="UTC") if end else None
        request = StockBarsRequest(
            symbol_or_symbols = symbols,
            timeframe         = tf,
            start             = start_ts,
            end               = end_ts,
            limit             = limit,
            adjustment        = adjustment,
            feed              = _historical_data_feed(end_ts),
        )
        response = self._with_retry(self._data_client.get_stock_bars, request)
        return self._bars_to_df(response, symbols)

    def get_latest_bars(self, symbols: List[str]) -> pd.DataFrame:
        """
        Return the most recent complete bar for each symbol.

        Returns
        -------
        pd.DataFrame  indexed by symbol; OHLCV columns.
        """
        self._ensure_connected()
        request = StockLatestBarRequest(symbol_or_symbols=symbols, feed=_rest_data_feed())
        bars    = self._with_retry(self._data_client.get_stock_latest_bar, request)
        records = []
        for sym, bar in bars.items():
            records.append({
                "symbol":      sym,
                "timestamp":   pd.Timestamp(bar.timestamp),
                "open":        float(bar.open),
                "high":        float(bar.high),
                "low":         float(bar.low),
                "close":       float(bar.close),
                "volume":      float(bar.volume),
                "vwap":        float(bar.vwap)        if bar.vwap        else None,
                "trade_count": int(bar.trade_count)   if bar.trade_count else 0,
            })
        if not records:
            return pd.DataFrame()
        df = pd.DataFrame(records)
        return df.set_index("symbol")

    def get_latest_quotes(self, symbols: List[str]) -> pd.DataFrame:
        """
        Return the latest NBBO quote for each symbol.

        Returns
        -------
        pd.DataFrame  indexed by symbol; columns: bid_price, ask_price,
            bid_size, ask_size, spread_pct, timestamp.
        """
        self._ensure_connected()
        request = StockLatestQuoteRequest(symbol_or_symbols=symbols, feed=_rest_data_feed())
        quotes  = self._with_retry(self._data_client.get_stock_latest_quote, request)
        records = []
        for sym, q in quotes.items():
            ask = float(q.ask_price)
            bid = float(q.bid_price)
            mid = (ask + bid) / 2.0
            records.append({
                "symbol":     sym,
                "timestamp":  pd.Timestamp(q.timestamp),
                "bid_price":  bid,
                "ask_price":  ask,
                "bid_size":   float(q.bid_size),
                "ask_size":   float(q.ask_size),
                "spread_pct": (ask - bid) / mid if mid > 0 else 0.0,
            })
        if not records:
            return pd.DataFrame()
        df = pd.DataFrame(records)
        return df.set_index("symbol")

    def get_snapshot(self, symbols: List[str]) -> Dict[str, Dict]:
        """
        Return a combined snapshot (latest bar + quote) for each symbol.

        Returns
        -------
        dict[symbol → dict]  with sub-keys: latest_trade_price,
            latest_quote, minute_bar.
        """
        self._ensure_connected()
        request   = StockSnapshotRequest(symbol_or_symbols=symbols, feed=_rest_data_feed())
        snapshots = self._with_retry(self._data_client.get_stock_snapshot, request)
        result: Dict[str, Dict] = {}
        for sym, snap in snapshots.items():
            result[sym] = {
                "latest_trade_price": (
                    float(snap.latest_trade.price) if snap.latest_trade else None
                ),
                "latest_quote": {
                    "bid":        float(snap.latest_quote.bid_price),
                    "ask":        float(snap.latest_quote.ask_price),
                    "spread_pct": (
                        float(snap.latest_quote.ask_price - snap.latest_quote.bid_price)
                        / max(float(snap.latest_quote.ask_price), 1e-8)
                    ),
                } if snap.latest_quote else None,
                "minute_bar": {
                    "open":   float(snap.minute_bar.open),
                    "high":   float(snap.minute_bar.high),
                    "low":    float(snap.minute_bar.low),
                    "close":  float(snap.minute_bar.close),
                    "volume": float(snap.minute_bar.volume),
                } if snap.minute_bar else None,
            }
        return result

    # ── Order operations ──────────────────────────────────────────────────────

    def submit_order(self, order_request: Any) -> Dict[str, Any]:
        """Submit any alpaca-py order request object and return an order dict."""
        self._ensure_connected()
        order = self._with_retry(self._rest_client.submit_order, order_request)
        return self._order_to_dict(order)

    def get_order(self, order_id: str) -> Dict[str, Any]:
        """Return the current state of an order by ID."""
        self._ensure_connected()
        order = self._with_retry(self._rest_client.get_order_by_id, order_id)
        return self._order_to_dict(order)

    def cancel_order(self, order_id: str) -> bool:
        """
        Request cancellation of an open order.

        Returns
        -------
        bool  True if the cancellation was accepted.
        """
        self._ensure_connected()
        try:
            self._with_retry(self._rest_client.cancel_order_by_id, order_id)
            logger.info("Order %s cancellation accepted", order_id)
            return True
        except Exception as exc:
            logger.warning("Failed to cancel order %s: %s", order_id, exc)
            return False

    def close_position(self, symbol: str) -> Dict[str, Any]:
        """Market-close an entire position for a symbol."""
        self._ensure_connected()
        order = self._with_retry(self._rest_client.close_position, symbol)
        logger.info("Close-position order submitted for %s", symbol)
        return self._order_to_dict(order)

    def close_all_positions(self, cancel_orders: bool = True) -> List[Dict[str, Any]]:
        """
        Close all open positions at market.

        Parameters
        ----------
        cancel_orders : bool  Cancel all open orders before closing positions.

        Returns
        -------
        list[dict]  Liquidation order records.
        """
        self._ensure_connected()
        orders = self._with_retry(
            self._rest_client.close_all_positions,
            cancel_orders=cancel_orders,
        )
        logger.warning(
            "close_all_positions called — %d liquidation orders submitted",
            len(orders) if orders else 0,
        )
        records: List[Dict[str, Any]] = []
        refused: List[str] = []
        for entry in orders or []:
            order = self._close_response_order(entry)
            if order is None:
                refused.append(
                    f"{getattr(entry, 'symbol', '?')} "
                    f"(status={getattr(entry, 'status', '?')})"
                )
                continue
            records.append(self._order_to_dict(order))
        if refused:
            logger.error(
                "close_all_positions: broker refused to close %d position(s): %s",
                len(refused), ", ".join(refused),
            )
        return records

    @staticmethod
    def _close_response_order(entry: Any) -> Any:
        """
        Pull the submitted Order out of one close_all_positions() entry.

        alpaca-py returns ClosePositionResponse here, not Order: each carries
        the per-symbol HTTP status and wraps the actual order in ``.body``.
        Handing one to _order_to_dict raised ``'ClosePositionResponse' object
        has no attribute 'id'``, which the caller caught and turned into an
        empty result — so on 2026-09-14 both forced liquidations logged a
        broker failure and reported zero orders while the orders had in fact
        been submitted and filled, leaving the executor's book out of step
        with the broker at the exact moment it mattered most.

        Returns the Order, or None when that symbol's close was refused.
        """
        if hasattr(entry, "id"):
            return entry                       # already an Order
        body = getattr(entry, "body", None)
        return body if body is not None and hasattr(body, "id") else None

    # ── WebSocket streaming ───────────────────────────────────────────────────

    def subscribe_bars(
        self,
        symbols: List[str],
        handler: Callable[[Dict], None],
    ) -> None:
        """
        Open a WebSocket subscription for real-time minute bars.

        The handler is called for each incoming bar with a normalised dict:
        symbol, timestamp, open, high, low, close, volume.
        """
        self._ensure_data_stream()

        async def _on_bar(bar):
            try:
                handler({
                    "symbol":    bar.symbol,
                    "timestamp": pd.Timestamp(bar.timestamp),
                    "open":      float(bar.open),
                    "high":      float(bar.high),
                    "low":       float(bar.low),
                    "close":     float(bar.close),
                    "volume":    float(bar.volume),
                })
            except Exception as exc:
                logger.error("bar handler error: %s", exc)

        self._data_stream.subscribe_bars(_on_bar, *symbols)
        logger.info("Subscribed to bars for %s", symbols)

    def subscribe_quotes(
        self,
        symbols: List[str],
        handler: Callable[[Dict], None],
    ) -> None:
        """
        Subscribe to real-time NBBO quote updates.

        Handler receives: symbol, timestamp, bid_price, ask_price,
        bid_size, ask_size, spread_pct.
        """
        self._ensure_data_stream()

        async def _on_quote(quote):
            try:
                ask = float(quote.ask_price)
                bid = float(quote.bid_price)
                mid = (ask + bid) / 2.0
                handler({
                    "symbol":     quote.symbol,
                    "timestamp":  pd.Timestamp(quote.timestamp),
                    "bid_price":  bid,
                    "ask_price":  ask,
                    "bid_size":   float(quote.bid_size),
                    "ask_size":   float(quote.ask_size),
                    "spread_pct": (ask - bid) / mid if mid > 0 else 0.0,
                })
            except Exception as exc:
                logger.error("quote handler error: %s", exc)

        self._data_stream.subscribe_quotes(_on_quote, *symbols)
        logger.info("Subscribed to quotes for %s", symbols)

    def subscribe_trade_updates(
        self,
        handler: Callable[[Dict], None],
    ) -> None:
        """
        Subscribe to order fill / status updates via TradingStream.

        Handler receives: event, order_id, symbol, side, qty, filled_qty,
        filled_avg_price, status, client_order_id, timestamp.
        """
        if self._trade_stream is None:
            self._trade_stream = TradingStream(
                api_key    = self._config.api_key,
                secret_key = self._config.secret_key,
                paper      = self._config.paper,
            )

        async def _on_trade_update(data):
            try:
                o = data.order if data.order else None
                handler({
                    "event":            str(data.event),
                    "order_id":         str(o.id)           if o else None,
                    "client_order_id":  str(o.client_order_id) if o else None,
                    "symbol":           o.symbol             if o else None,
                    "side":             str(o.side.value).lower() if o else None,
                    "qty":              float(o.qty or 0)    if o else 0.0,
                    "filled_qty":       float(o.filled_qty or 0) if o else 0.0,
                    "filled_avg_price": float(o.filled_avg_price or 0) if o else 0.0,
                    "status":           str(o.status.value) if o else None,
                    "timestamp":        pd.Timestamp.now(tz="UTC"),
                })
            except Exception as exc:
                logger.error("trade_update handler error: %s", exc)

        self._trade_stream.subscribe_trade_updates(_on_trade_update)
        logger.info("Subscribed to trade updates")

    def start_streams(self) -> None:
        """
        Start all subscribed streams in background daemon threads.

        Data stream and trade stream each run in their own thread with
        automatic exponential-backoff reconnection on failure.

        Idempotent: a stream whose thread is already running is left alone, so
        callers do not have to know who else might have started it.  They
        previously did have to know, and got it wrong — this was called only
        from MarketData.start_stream(), which runs only on intraday
        timeframes, so with timeframe=1Day the trade stream was subscribed and
        never run.  Fills therefore never arrived at all: the "silent
        WebSocket" behind the 2026-09-09 blind re-entries and the 27
        unreported fills of 2026-09-11.
        """
        for name, stream in (
            ("data-stream",  self._data_stream),
            ("trade-stream", self._trade_stream),
        ):
            if stream is None:
                continue
            running = self._stream_threads.get(name)
            if running is not None and running.is_alive():
                logger.debug("%s already running — not starting a second", name)
                continue
            thread = threading.Thread(
                target = self._run_with_reconnect,
                args   = (stream.run, name),
                daemon = True,
                name   = f"alpaca-{name}",
            )
            thread.start()
            self._stream_threads[name] = thread
            logger.info("%s thread started", name.replace("-", " ").capitalize())

    def stream_status(self) -> Dict[str, bool]:
        """Which stream threads are alive right now — one per subscribed stream."""
        return {
            name: bool(thread is not None and thread.is_alive())
            for name, thread in self._stream_threads.items()
        }

    def unsubscribe_all(self) -> None:
        """Gracefully close all active WebSocket subscriptions."""
        for name, stream in [("data", self._data_stream), ("trade", self._trade_stream)]:
            if stream is not None:
                try:
                    stream.stop()
                    logger.info("%s stream stopped", name)
                except Exception as exc:
                    logger.warning("Error stopping %s stream: %s", name, exc)
        self._data_stream  = None
        self._trade_stream = None
        self._stream_threads.clear()

    def health_check(self) -> bool:
        """
        Verify connectivity and account access.

        Returns
        -------
        bool  True if the account is reachable and in ACTIVE status.
        """
        try:
            account = self.get_account()
            status  = account.get("status", "")
            ok      = (status == "ACTIVE")
            if ok:
                logger.info(
                    "Health check OK — equity=%.2f  status=%s  paper=%s",
                    account.get("equity", 0), status, self._config.paper,
                )
            else:
                logger.warning("Health check WARN — account status=%s", status)
            return ok
        except Exception as exc:
            logger.error("Health check FAILED: %s", exc)
            return False

    # ── Private — lazy connection ─────────────────────────────────────────────

    def _ensure_connected(self) -> None:
        """Lazily initialise REST and data clients on first use."""
        if self._rest_client is None:
            self._rest_client = TradingClient(
                api_key    = self._config.api_key,
                secret_key = self._config.secret_key,
                paper      = self._config.paper,
            )
            _apply_http_timeout(self._rest_client)
        if self._data_client is None:
            self._data_client = StockHistoricalDataClient(
                api_key    = self._config.api_key,
                secret_key = self._config.secret_key,
            )
            _apply_http_timeout(self._data_client)
        self._connected = True

    def _ensure_data_stream(self) -> None:
        """Lazily initialise the StockDataStream."""
        if self._data_stream is None:
            from alpaca.data.enums import DataFeed
            # Use IEX feed — available on all accounts including free/paper.
            # SIP requires a paid market-data subscription and causes
            # AttributeError on newer alpaca-py versions when passed as a string.
            self._data_stream = StockDataStream(
                api_key    = self._config.api_key,
                secret_key = self._config.secret_key,
                feed       = DataFeed.IEX,
            )

    # ── Private — retry + reconnect ───────────────────────────────────────────

    def _with_retry(self, func: Callable, *args: Any, **kwargs: Any) -> Any:
        """
        Execute func(*args, **kwargs) with exponential back-off.

        Retries on:
        * HTTP 429 (rate limit)
        * HTTP 5xx (the broker's own side failing)
        * Transient network errors (ConnectionError, TimeoutError, OSError)

        All other exceptions are re-raised immediately.
        """
        delay    = _BACKOFF_BASE
        last_exc: Optional[Exception] = None

        for attempt in range(_MAX_RETRIES + 1):
            try:
                return func(*args, **kwargs)
            except Exception as exc:
                last_exc = exc
                exc_str  = str(exc).lower()
                is_rate   = "429" in str(exc) or "rate limit" in exc_str or "too many" in exc_str
                is_net    = isinstance(exc, (ConnectionError, TimeoutError, OSError))
                is_server = _is_server_error(exc)

                if (is_rate or is_net or is_server) and attempt < _MAX_RETRIES:
                    logger.warning(
                        "Alpaca API error (attempt %d/%d, retry in %.1fs): %s",
                        attempt + 1, _MAX_RETRIES, delay, exc,
                    )
                    time.sleep(delay)
                    delay = min(delay * _BACKOFF_FACTOR, _BACKOFF_MAX)
                else:
                    raise

        raise last_exc  # type: ignore[misc]

    def _run_with_reconnect(self, run_fn: Callable, stream_name: str) -> None:
        """Thread target: run a stream function, reconnect on failure.

        Special handling for "connection limit exceeded": Alpaca free/paper
        accounts allow only one concurrent WebSocket connection per feed.
        Previous sessions leave ghost connections that take ~90 s to expire
        server-side.  When this error is detected we wait 90 s and recreate
        the stream object before retrying, instead of hammering the server.
        """
        delay = _BACKOFF_BASE
        for attempt in range(_MAX_RETRIES + 1):
            try:
                run_fn()
                return   # clean exit
            except Exception as exc:
                exc_str = str(exc).lower()
                is_conn_limit = "connection limit" in exc_str

                if attempt >= _MAX_RETRIES:
                    logger.critical(
                        "%s crashed after %d reconnect attempts: %s",
                        stream_name, _MAX_RETRIES, exc,
                    )
                    return

                if is_conn_limit:
                    # Alpaca needs ~90 s to release the previous ghost connection.
                    wait = 90.0
                    logger.warning(
                        "%s: connection limit exceeded — waiting %.0fs for "
                        "Alpaca to release old connection (attempt %d/%d).",
                        stream_name, wait, attempt + 1, _MAX_RETRIES,
                    )
                    time.sleep(wait)
                    # Recreate the stream so we get a fresh object.
                    if "data" in stream_name:
                        self._data_stream = None
                        self._ensure_data_stream()
                        run_fn = self._data_stream.run
                    elif "trade" in stream_name:
                        self._trade_stream = None
                        # trade stream re-setup requires re-subscribing; just log
                        logger.warning("Trade stream not recreated — restart bot if fills are missed.")
                else:
                    logger.error(
                        "%s crashed (attempt %d/%d, retry in %.1fs): %s",
                        stream_name, attempt + 1, _MAX_RETRIES, delay, exc,
                    )
                    time.sleep(delay)
                    delay = min(delay * _BACKOFF_FACTOR, _BACKOFF_MAX)

    # ── Private — serialisers ─────────────────────────────────────────────────

    @staticmethod
    def _account_to_dict(account: Any) -> Dict[str, Any]:
        return {
            "id":                       str(account.id),
            "status":                   str(account.status.value),
            "equity":                   float(account.equity              or 0),
            "cash":                     float(account.cash                or 0),
            "buying_power":             float(account.buying_power        or 0),
            "regt_buying_power":        float(account.regt_buying_power   or 0),
            "daytrading_buying_power":  float(account.daytrading_buying_power or 0),
            "maintenance_margin":       float(account.maintenance_margin  or 0),
            "portfolio_value":          float(account.portfolio_value     or 0),
            "pattern_day_trader":       bool(account.pattern_day_trader),
            "trading_blocked":          bool(account.trading_blocked),
            "account_blocked":          bool(account.account_blocked),
        }

    @staticmethod
    def _position_to_dict(pos: Any) -> Dict[str, Any]:
        return {
            "symbol":          str(pos.symbol),
            "qty":             float(pos.qty),
            # Shares NOT held against an open order — the most a sell can ask
            # for.  Older API responses omit it; fall back to the full qty.
            "qty_available":   float(getattr(pos, "qty_available", None) or pos.qty),
            "side":            str(pos.side.value),
            "avg_entry_price": float(pos.avg_entry_price),
            "current_price":   float(pos.current_price  or 0),
            "market_value":    float(pos.market_value    or 0),
            "unrealized_pl":   float(pos.unrealized_pl   or 0),
            "unrealized_plpc": float(pos.unrealized_plpc or 0),
            "cost_basis":      float(pos.cost_basis      or 0),
        }

    @staticmethod
    def _order_to_dict(order: Any) -> Dict[str, Any]:
        return {
            "id":               str(order.id),
            "client_order_id":  str(order.client_order_id or ""),
            "symbol":           str(order.symbol),
            "side":             str(order.side.value),
            "qty":              float(order.qty            or 0),
            "filled_qty":       float(order.filled_qty     or 0),
            "filled_avg_price": float(order.filled_avg_price or 0),
            "order_type":       str(order.order_type.value),
            "time_in_force":    str(order.time_in_force.value),
            "status":           str(order.status.value),
            "submitted_at":     pd.Timestamp(order.submitted_at) if order.submitted_at else None,
            "filled_at":        pd.Timestamp(order.filled_at)    if order.filled_at    else None,
            "limit_price":      float(order.limit_price)  if order.limit_price  else None,
            "stop_price":       float(order.stop_price)   if order.stop_price   else None,
            "legs":             [str(leg.id) for leg in (order.legs or [])],
        }

    @staticmethod
    def _bars_to_df(response: Any, symbols: List[str]) -> pd.DataFrame:
        """Convert alpaca-py bars response to multi-index (symbol, timestamp) DataFrame."""
        # alpaca-py returns a BarSet-like object; iterate its .data dict
        bar_dict: Dict[str, Any] = {}
        if hasattr(response, "data"):
            bar_dict = response.data
        elif isinstance(response, dict):
            bar_dict = response

        records = []
        for sym in symbols:
            for bar in bar_dict.get(sym, []):
                records.append({
                    "symbol":      sym,
                    "timestamp":   pd.Timestamp(bar.timestamp),
                    "open":        float(bar.open),
                    "high":        float(bar.high),
                    "low":         float(bar.low),
                    "close":       float(bar.close),
                    "volume":      float(bar.volume),
                    "trade_count": int(bar.trade_count)  if bar.trade_count  else 0,
                    "vwap":        float(bar.vwap)        if bar.vwap         else None,
                })

        if not records:
            return pd.DataFrame(
                columns = ["open", "high", "low", "close", "volume", "trade_count", "vwap"],
                index   = pd.MultiIndex.from_tuples([], names=["symbol", "timestamp"]),
            )

        df = pd.DataFrame(records)
        df = df.set_index(["symbol", "timestamp"]).sort_index()
        return df

    @staticmethod
    def _parse_timeframe(timeframe: str) -> Any:
        """Convert a timeframe string to an alpaca-py TimeFrame object."""
        if not _ALPACA_AVAILABLE:
            return None
        _map = {
            "1Min":  TimeFrame.Minute,
            "5Min":  TimeFrame(5,  TimeFrameUnit.Minute),
            "15Min": TimeFrame(15, TimeFrameUnit.Minute),
            "30Min": TimeFrame(30, TimeFrameUnit.Minute),
            "1Hour": TimeFrame.Hour,
            "1Day":  TimeFrame.Day,
            # common aliases
            "minute": TimeFrame.Minute,
            "hour":   TimeFrame.Hour,
            "day":    TimeFrame.Day,
        }
        tf = _map.get(timeframe)
        if tf is None:
            logger.warning("Unknown timeframe '%s' — defaulting to 1Day", timeframe)
            tf = TimeFrame.Day
        return tf

    # ── Private — safety and credential loading ───────────────────────────────

    @staticmethod
    def _load_from_env() -> AlpacaConfig:
        """
        Build AlpacaConfig from environment variables.

        Required: ALPACA_API_KEY, ALPACA_SECRET_KEY
        Optional: ALPACA_PAPER (default "true")

        Raises
        ------
        EnvironmentError  if required variables are absent.
        """
        api_key    = os.environ.get("ALPACA_API_KEY",    "")
        secret_key = os.environ.get("ALPACA_SECRET_KEY", "")
        paper_str  = os.environ.get("ALPACA_PAPER",      "true").lower()
        paper      = paper_str not in ("false", "0", "no")

        if not api_key or not secret_key:
            raise EnvironmentError(
                "Missing Alpaca credentials.\n"
                "Set ALPACA_API_KEY and ALPACA_SECRET_KEY in your .env file.\n"
                "Copy .env.example to .env and fill in your credentials.\n"
                "SECURITY: .env is in .gitignore — NEVER commit it."
            )

        logger.info(
            "Alpaca credentials loaded from environment (paper=%s)", paper
        )
        return AlpacaConfig(api_key=api_key, secret_key=secret_key, paper=paper)

    @staticmethod
    def _confirm_live_trading() -> None:
        """
        Interactive confirmation gate for live (real-money) trading.

        The exact string "YES I UNDERSTAND THE RISKS" must be entered.
        Any other input raises RuntimeError, preventing accidental live starts.
        """
        msg = (
            "\n"
            "╔══════════════════════════════════════════════════════════╗\n"
            "║  ⚠️  LIVE TRADING MODE — REAL MONEY AT RISK  ⚠️           ║\n"
            "║  paper_trading is set to FALSE in settings.yaml.         ║\n"
            "║  Orders will be sent to the LIVE Alpaca endpoint.        ║\n"
            "╚══════════════════════════════════════════════════════════╝\n"
        )
        logger.warning("LIVE TRADING MODE — paper_trading=false")
        print(msg, file=sys.stderr)
        try:
            answer = input(
                "⚠️  LIVE TRADING MODE. "
                "Type 'YES I UNDERSTAND THE RISKS' to confirm: "
            )
        except (EOFError, KeyboardInterrupt):
            answer = ""

        if answer.strip() != "YES I UNDERSTAND THE RISKS":
            raise RuntimeError(
                "Live trading not confirmed.\n"
                "Set paper_trading: true in config/settings.yaml for paper trading,\n"
                "or type the exact confirmation string to proceed with live trading."
            )
        logger.warning("Live trading confirmed by operator.")


# ─────────────────────────────────────────────────────────────────────────────
# Module-level helpers
# ─────────────────────────────────────────────────────────────────────────────

def _is_server_error(exc: Exception) -> bool:
    """True when *exc* is the broker's own side failing (HTTP 5xx).

    Worth retrying and, until 2026-09-11, wasn't: Alpaca answered
    ``GET /v2/clock`` with a 500 for several minutes and the bot treated it
    as fatal, crash-looping while positions were open.

    alpaca-py's APIError exposes ``status_code``, but only when it kept the
    underlying HTTP error — its own message carries no code at all
    (``{"message":"Internal Server Error"}``) — so the wrapped exception and
    the text are both checked.
    """
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and 500 <= status < 600:
        return True

    cause = getattr(exc, "__cause__", None) or getattr(exc, "_http_error", None)
    cause_status = getattr(getattr(cause, "response", None), "status_code", None)
    if isinstance(cause_status, int) and 500 <= cause_status < 600:
        return True

    text = f"{exc} {cause or ''}".lower()
    return any(
        marker in text
        for marker in ("500 server error", "502 server error", "503 server error",
                       "504 server error", "internal server error", "bad gateway",
                       "service unavailable", "gateway timeout")
    )


def _require_alpaca_py() -> None:
    """Raise a clear RuntimeError if alpaca-py is not installed."""
    if not _ALPACA_AVAILABLE:
        raise RuntimeError(
            "alpaca-py is not installed.\n"
            "Install it with:  pip install alpaca-py\n"
            "Then add it to requirements.txt."
        )


def build_client_from_settings(settings: dict, **kwargs) -> AlpacaClient:
    """
    Convenience factory: build an AlpacaClient from the full settings dict.

    Reads ``settings["broker"]["paper_trading"]`` to determine the paper flag.
    Credentials still come from environment variables.

    Parameters
    ----------
    settings : dict   Full settings.yaml dict.
    **kwargs          Forwarded to AlpacaClient.__init__.

    Returns
    -------
    AlpacaClient
    """
    paper = settings.get("broker", {}).get("paper_trading", True)
    cfg   = AlpacaConfig(
        api_key    = os.environ.get("ALPACA_API_KEY",    ""),
        secret_key = os.environ.get("ALPACA_SECRET_KEY", ""),
        paper      = paper,
    )
    if not cfg.api_key or not cfg.secret_key:
        raise EnvironmentError(
            "ALPACA_API_KEY and ALPACA_SECRET_KEY must be set in .env"
        )
    return AlpacaClient(config=cfg, **kwargs)
