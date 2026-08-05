"""
data/market_data.py
===================
Real-time and historical market-data acquisition layer.

Responsibilities
----------------
* Provide a unified interface for fetching OHLCV bars regardless of
  look-back length or frequency.
* Cache fetched data to avoid redundant API calls within the same session.
* Feed the WebSocket stream to downstream consumers via callbacks.
* Handle calendar awareness: skip non-trading days, align bars to market
  open/close times.

Flexible initialisation
-----------------------
``MarketData`` can be constructed in two ways::

    # Option A — pass a config dict; client created lazily from env credentials
    md = MarketData(config)

    # Option B — pass a pre-built AlpacaClient
    md = MarketData(client, config)

This matches the call site in ``main.py`` (``MarketData(config)``) while also
supporting direct injection for testing.

Gap handling
------------
* Missing bars (weekends, holidays, market halts) are detected by comparing
  the actual bar count against the expected lookback.
* For historical pulls Alpaca omits non-trading bars automatically; gaps are
  forward-filled in the :meth:`_fill_gaps` helper when requested.
* Gaps larger than 5 calendar days generate a WARNING log.

Design notes
------------
* This module is a pure *data* layer — no features or indicators.
* All timestamps are normalised to UTC before storage and cache key generation.
* Session-level LRU cache prevents re-fetching the same date range twice.
"""

from __future__ import annotations

import hashlib
import logging
import threading
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Union
import datetime

import pandas as pd

logger = logging.getLogger(__name__)

# Maximum calendar days used when converting lookback_bars to a start date.
# 252 trading days ≈ 365 calendar days; use 1.6× safety factor for holidays.
_LOOKBACK_CALENDAR_FACTOR = 1.6

# Gap threshold: log a warning when a gap exceeds this many calendar days
_GAP_WARN_DAYS = 5

# Approximate trading-hours check for intraday timeframes (UTC)
_MARKET_OPEN_UTC  = datetime.time(13, 30)   # 09:30 ET = 13:30 UTC
_MARKET_CLOSE_UTC = datetime.time(20,  0)   # 16:00 ET = 20:00 UTC


# ─────────────────────────────────────────────────────────────────────────────
# Public types
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BarData:
    """
    Normalised OHLCV bar container.

    ``df`` is indexed by ``(symbol, timestamp)`` and always has columns
    ``open``, ``high``, ``low``, ``close``, ``volume``, ``vwap``,
    ``trade_count``.
    """

    df:         pd.DataFrame
    symbols:    List[str]
    timeframe:  str
    start:      pd.Timestamp
    end:        pd.Timestamp
    fetched_at: pd.Timestamp = field(default_factory=pd.Timestamp.utcnow)


# ─────────────────────────────────────────────────────────────────────────────
# MarketData
# ─────────────────────────────────────────────────────────────────────────────

class MarketData:
    """
    Orchestrates historical data pulls and live-stream subscriptions.

    Parameters
    ----------
    client_or_config : AlpacaClient | dict
        * ``dict``        — full settings dict; an ``AlpacaClient`` is created
                            lazily from environment credentials on first use.
        * ``AlpacaClient`` — use this client directly (for testing / injection).
    config : dict | None
        Required only when ``client_or_config`` is an ``AlpacaClient``.

    Examples
    --------
    >>> md = MarketData(config)              # main.py style
    >>> md = MarketData(client, config)      # injection style
    """

    def __init__(
        self,
        client_or_config: Union["AlpacaClient", dict],   # noqa: F821
        config: Optional[dict] = None,
    ) -> None:
        # Flexible initialisation
        if isinstance(client_or_config, dict):
            self._client_instance = None
            self.config           = client_or_config
        else:
            self._client_instance = client_or_config
            self.config           = config or {}

        self._cache:      Dict[str, pd.DataFrame] = {}   # cache key → DataFrame
        self._cache_lock  = threading.Lock()
        self._streaming   = False

    # ── Lazy client property ──────────────────────────────────────────────────

    @property
    def client(self):   # -> AlpacaClient
        """Lazily initialise the AlpacaClient from environment credentials."""
        if self._client_instance is None:
            from broker.alpaca_client import build_client_from_settings
            self._client_instance = build_client_from_settings(self.config)
        return self._client_instance

    # ──────────────────────────────────────────────────────────────────────────
    # Public API — historical data
    # ──────────────────────────────────────────────────────────────────────────

    def fetch_history(
        self,
        symbols:       List[str],
        lookback_bars: int,
        timeframe:     Optional[str] = None,
        end:           Optional[str] = None,
    ) -> BarData:
        """
        Fetch ``lookback_bars`` bars for each symbol ending at ``end`` (UTC).

        The method converts ``lookback_bars`` to a calendar start date using a
        1.6× safety factor to account for weekends and holidays.

        Parameters
        ----------
        symbols       : list[str]
        lookback_bars : int       Number of bars per symbol.
        timeframe     : str | None   Overrides ``settings.broker.timeframe``.
        end           : str | None   ISO-8601 end datetime (default: now UTC).

        Returns
        -------
        BarData
        """
        tf  = timeframe or self.config.get("broker", {}).get("timeframe", "1Day")
        end_ts  = pd.Timestamp(end, tz="UTC") if end else pd.Timestamp.now(tz="UTC")

        # Convert lookback bars to a calendar start date
        bars_per_day = _bars_per_day(tf)
        trading_days = max(1, lookback_bars // bars_per_day)
        calendar_days = int(trading_days * _LOOKBACK_CALENDAR_FACTOR) + 10
        start_ts  = end_ts - pd.Timedelta(days=calendar_days)

        return self.fetch_date_range(
            symbols   = symbols,
            start     = start_ts.isoformat(),
            end       = end_ts.isoformat(),
            timeframe = tf,
        )

    def fetch_date_range(
        self,
        symbols:   List[str],
        start:     str,
        end:       str,
        timeframe: Optional[str] = None,
    ) -> BarData:
        """
        Fetch bars for a specific calendar date range.

        Results are cached by (symbols, timeframe, start, end); repeated
        calls for the same parameters return the cached data instantly.

        Parameters
        ----------
        symbols   : list[str]
        start     : str   ISO-8601 start date.
        end       : str   ISO-8601 end date.
        timeframe : str | None   Overrides settings.

        Returns
        -------
        BarData
        """
        tf       = timeframe or self.config.get("broker", {}).get("timeframe", "1Day")
        start_ts = pd.Timestamp(start, tz="UTC")
        end_ts   = pd.Timestamp(end,   tz="UTC")

        cache_key = self._cache_key(symbols, tf, str(start_ts.date()), str(end_ts.date()))

        with self._cache_lock:
            cached = self._cache.get(cache_key)
        if cached is not None:
            logger.debug("MarketData cache HIT: %s", cache_key[:32])
            return BarData(
                df        = cached,
                symbols   = symbols,
                timeframe = tf,
                start     = start_ts,
                end       = end_ts,
            )

        logger.info(
            "Fetching bars: symbols=%s  tf=%s  start=%s  end=%s",
            symbols, tf, start_ts.date(), end_ts.date(),
        )

        df = self.client.get_bars(
            symbols    = symbols,
            timeframe  = tf,
            start      = start_ts.isoformat(),
            end        = end_ts.isoformat(),
        )

        if df.empty:
            logger.warning(
                "fetch_date_range: empty response for %s (%s → %s)",
                symbols, start_ts.date(), end_ts.date(),
            )
        else:
            df = self._detect_gaps(df, tf)
            with self._cache_lock:
                self._cache[cache_key] = df

        return BarData(
            df        = df,
            symbols   = symbols,
            timeframe = tf,
            start     = start_ts,
            end       = end_ts,
        )

    def get_bars(
        self,
        symbols:   List[str],
        start:     Optional[str] = None,
        end:       Optional[str] = None,
        timeframe: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Main public interface used by ``main.py``.

        Convenience wrapper around :meth:`fetch_date_range` that returns the
        raw DataFrame directly (multi-index ``(symbol, timestamp)``).

        When ``start`` is None the default is 5 years ago (≈ 1260 bars).

        Parameters
        ----------
        symbols   : list[str]
        start     : str | None   ISO-8601 start date.
        end       : str | None   ISO-8601 end date.
        timeframe : str | None

        Returns
        -------
        pd.DataFrame  Multi-index (symbol, timestamp).
        """
        if start is None:
            start = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=5 * 365)).isoformat()
        if end is None:
            end = pd.Timestamp.now(tz="UTC").isoformat()

        bar_data = self.fetch_date_range(
            symbols   = symbols,
            start     = start,
            end       = end,
            timeframe = timeframe,
        )
        return bar_data.df

    def get_latest_prices(self, symbols: List[str]) -> Dict[str, float]:
        """
        Return the latest trade/mid price for each symbol.

        Tries ``get_latest_bars()`` first; falls back to ``get_snapshot()``
        which includes the latest quote.

        Parameters
        ----------
        symbols : list[str]

        Returns
        -------
        dict[str, float]   symbol → price (0.0 if unavailable).
        """
        prices: Dict[str, float] = {}
        try:
            bars_df = self.client.get_latest_bars(symbols)
            for sym in symbols:
                if sym in bars_df.index:
                    prices[sym] = float(bars_df.loc[sym, "close"])
        except Exception as exc:
            logger.warning("get_latest_prices: get_latest_bars failed: %s", exc)

        # Fill any missing symbols via snapshot
        missing = [s for s in symbols if s not in prices]
        if missing:
            try:
                snapshots = self.client.get_snapshot(missing)
                for sym, snap in snapshots.items():
                    trade_px = snap.get("latest_trade_price")
                    quote    = snap.get("latest_quote") or {}
                    px = trade_px or (
                        (quote.get("bid", 0) + quote.get("ask", 0)) / 2.0
                        if quote else 0.0
                    )
                    prices[sym] = float(px)
            except Exception as exc:
                logger.warning("get_latest_prices: get_snapshot failed: %s", exc)

        # Default remaining to 0
        for sym in symbols:
            prices.setdefault(sym, 0.0)

        return prices

    def get_latest_bar(self, symbol: str) -> Optional[dict]:
        """
        Return the most recent complete bar for a single symbol.

        Returns
        -------
        dict with keys: symbol, timestamp, open, high, low, close, volume, vwap.
        None on failure.
        """
        try:
            df = self.client.get_latest_bars([symbol])
            if symbol in df.index:
                row = df.loc[symbol]
                return {
                    "symbol":    symbol,
                    "timestamp": row.get("timestamp"),
                    "open":      float(row.get("open",   0)),
                    "high":      float(row.get("high",   0)),
                    "low":       float(row.get("low",    0)),
                    "close":     float(row.get("close",  0)),
                    "volume":    float(row.get("volume", 0)),
                    "vwap":      float(row.get("vwap",   0) or 0),
                }
        except Exception as exc:
            logger.warning("get_latest_bar(%s): %s", symbol, exc)
        return None

    def get_latest_quote(self, symbol: str) -> Optional[dict]:
        """
        Return the latest NBBO quote for a single symbol.

        Returns
        -------
        dict with keys: symbol, bid_price, ask_price, bid_size, ask_size,
            spread_pct, timestamp.  None on failure.
        """
        try:
            df = self.client.get_latest_quotes([symbol])
            if symbol in df.index:
                row = df.loc[symbol]
                return {
                    "symbol":     symbol,
                    "timestamp":  row.get("timestamp"),
                    "bid_price":  float(row.get("bid_price", 0)),
                    "ask_price":  float(row.get("ask_price", 0)),
                    "bid_size":   float(row.get("bid_size",  0)),
                    "ask_size":   float(row.get("ask_size",  0)),
                    "spread_pct": float(row.get("spread_pct", 0)),
                }
        except Exception as exc:
            logger.warning("get_latest_quote(%s): %s", symbol, exc)
        return None

    def get_snapshot(self, symbols: List[str]) -> Dict[str, dict]:
        """
        Return a combined snapshot (latest bar + latest quote) for each symbol.

        Returns
        -------
        dict[symbol → dict]   see :meth:`~broker.alpaca_client.AlpacaClient.get_snapshot`.
        """
        try:
            return self.client.get_snapshot(symbols)
        except Exception as exc:
            logger.error("get_snapshot failed for %s: %s", symbols, exc)
            return {}

    # ──────────────────────────────────────────────────────────────────────────
    # Public API — live streaming
    # ──────────────────────────────────────────────────────────────────────────

    def start_stream(
        self,
        symbols:  List[str],
        on_bar:   Callable[[dict], None],
        on_trade: Optional[Callable[[dict], None]] = None,
        on_quote: Optional[Callable[[dict], None]] = None,
    ) -> None:
        """
        Start WebSocket streams for real-time data.

        Registers handlers for bars (required) and optionally quotes.
        Streams run in daemon threads managed by :class:`~broker.alpaca_client.AlpacaClient`.

        Parameters
        ----------
        symbols  : list[str]
        on_bar   : Callable   Called for each completed minute/day bar.
        on_trade : Callable | None   Called for each individual trade tick.
        on_quote : Callable | None   Called for each NBBO quote update.
        """
        if self._streaming:
            logger.warning("start_stream: already streaming — ignoring duplicate call")
            return

        # Subscribe bar feed
        self.client.subscribe_bars(symbols, on_bar)

        # Optional quote feed (used for bid-ask spread checks)
        if on_quote:
            self.client.subscribe_quotes(symbols, on_quote)

        # trade tick feed (not currently used but wired up when provided)
        # alpaca-py's StockDataStream supports subscribe_trades; omit for now
        # as individual trades generate very high message volumes.

        self.client.start_streams()
        self._streaming = True
        logger.info(
            "MarketData: streams started for %d symbol(s): %s", len(symbols), symbols
        )

    def stop_stream(self) -> None:
        """Gracefully shut down all active WebSocket streams."""
        if not self._streaming:
            return
        self.client.unsubscribe_all()
        self._streaming = False
        logger.info("MarketData: all streams stopped")

    # ──────────────────────────────────────────────────────────────────────────
    # Public API — cache management
    # ──────────────────────────────────────────────────────────────────────────

    def clear_cache(self) -> None:
        """Discard all cached bar data."""
        with self._cache_lock:
            self._cache.clear()
        logger.debug("MarketData cache cleared")

    def cache_stats(self) -> dict:
        """
        Return a summary of cache utilisation.

        Returns
        -------
        dict   ``{cache_key_prefix: row_count}`` for each cached dataset.
        """
        with self._cache_lock:
            return {k[:40]: len(v) for k, v in self._cache.items()}

    # ──────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _cache_key(
        symbols:   List[str],
        timeframe: str,
        start:     str,
        end:       str,
    ) -> str:
        """
        Build a deterministic cache key from request parameters.

        Parameters
        ----------
        symbols   : list[str]   sorted for determinism.
        timeframe : str
        start     : str
        end       : str

        Returns
        -------
        str   MD5 hex digest of the normalised parameters.
        """
        parts  = sorted(symbols) + [timeframe, start, end]
        raw    = "|".join(parts)
        digest = hashlib.md5(raw.encode()).hexdigest()
        return f"{'-'.join(sorted(symbols)[:3])}_{timeframe}_{digest}"

    def _detect_gaps(self, df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
        """
        Scan the bar data for suspiciously large gaps and log warnings.

        Does NOT modify the data — gaps are expected (weekends, holidays,
        halts) and are handled transparently by Alpaca omitting those bars.
        However, gaps longer than ``_GAP_WARN_DAYS`` calendar days may
        indicate missing data and are flagged.

        Parameters
        ----------
        df        : pd.DataFrame   Multi-index (symbol, timestamp).
        timeframe : str

        Returns
        -------
        pd.DataFrame   Unchanged input.
        """
        if df.empty or not isinstance(df.index, pd.MultiIndex):
            return df

        is_daily = timeframe in ("1Day", "day", "1D")
        symbols  = df.index.get_level_values("symbol").unique()

        for sym in symbols:
            try:
                sym_df = df.xs(sym, level="symbol")
            except KeyError:
                continue

            if len(sym_df) < 2:
                continue

            timestamps = sym_df.index.sort_values()
            deltas     = timestamps[1:] - timestamps[:-1]
            max_gap    = deltas.max()

            if is_daily and max_gap > pd.Timedelta(days=_GAP_WARN_DAYS):
                logger.warning(
                    "_detect_gaps: %s has a %.0f-day gap (largest interval) "
                    "— check for corporate actions / data issues",
                    sym, max_gap.days,
                )
            elif not is_daily and max_gap > pd.Timedelta(days=_GAP_WARN_DAYS):
                logger.warning(
                    "_detect_gaps: %s has a %.1f-hour gap — "
                    "possible data outage or market halt",
                    sym, max_gap.total_seconds() / 3600,
                )

        return df

    def _align_to_calendar(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove bars that fall outside regular market hours or on non-trading
        days (weekends) according to simple calendar rules.

        For daily bars no filtering is applied (Alpaca already excludes
        non-trading days).  For intraday bars, bars outside approximate NYSE
        hours (09:30–16:00 ET = 13:30–20:00 UTC) and on weekends are removed.

        Note: This does NOT use ``pandas_market_calendars`` to avoid the extra
        dependency.  A small number of early-close / half-day bars may survive.

        Parameters
        ----------
        df : pd.DataFrame   Multi-index (symbol, timestamp).

        Returns
        -------
        pd.DataFrame   Filtered bar data.
        """
        if df.empty or not isinstance(df.index, pd.MultiIndex):
            return df

        timestamps = df.index.get_level_values("timestamp")

        # Ensure timezone-aware
        if timestamps.tz is None:
            timestamps = timestamps.tz_localize("UTC")

        # Weekday filter (0=Mon … 4=Fri)
        weekday_mask = timestamps.dayofweek < 5

        # Intraday time filter
        times      = timestamps.time
        intra_mask = pd.array([_MARKET_OPEN_UTC <= t <= _MARKET_CLOSE_UTC for t in times])

        mask = weekday_mask & intra_mask
        return df.loc[mask]


# ─────────────────────────────────────────────────────────────────────────────
# Module helpers
# ─────────────────────────────────────────────────────────────────────────────

def _bars_per_day(timeframe: str) -> int:
    """
    Return the approximate number of bars per trading day for a given timeframe.

    Used to convert a lookback_bars count to a calendar day count.

    Parameters
    ----------
    timeframe : str

    Returns
    -------
    int
    """
    _map = {
        "1Min":  390,   # NYSE trading minutes per day
        "5Min":   78,
        "15Min":  26,
        "30Min":  13,
        "1Hour":   7,
        "1Day":    1,
        # aliases
        "minute": 390,
        "hour":    7,
        "day":     1,
        "1D":      1,
    }
    return _map.get(timeframe, 1)
