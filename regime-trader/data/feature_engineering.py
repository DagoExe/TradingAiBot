"""
data/feature_engineering.py
============================
Technical indicator computation and model-ready feature construction.

All computations are strictly CAUSAL — every value at bar ``t`` depends only
on bars ``0 … t``.  No ``shift(-n)``, no centred rolling windows, no future
data of any kind.

Feature groups
--------------
Returns
    log_ret_1, log_ret_5, log_ret_20

Volatility
    realized_vol_20  — 20-bar rolling std of log returns (annualised)
    vol_ratio        — 5-bar vol / 20-bar vol (vol acceleration)

Volume
    vol_norm         — z-score vs 50-bar mean/std
    vol_trend        — OLS slope of 10-bar SMA of volume (normalised)

Trend
    adx_14           — Wilder ADX (14-period)
    sma50_slope      — OLS slope of 50-bar SMA normalised by price level

Mean-reversion
    rsi_14_zscore    — Wilder RSI(14) rolling z-score
    dist_sma200      — (close − SMA200) / close

Momentum
    roc_10, roc_20   — Rate-of-change over 10 / 20 bars

Range
    atr_norm_14      — ATR(14) / close

All 14 raw features are then standardised with a 252-bar rolling z-score.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Feature catalogue
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_NAMES: list[str] = [
    "log_ret_1",       # 1-bar log return
    "log_ret_5",       # 5-bar log return
    "log_ret_20",      # 20-bar log return
    "realized_vol_20", # 20-bar realised vol (annualised)
    "vol_ratio",       # 5-bar / 20-bar vol ratio
    "vol_norm",        # volume z-score vs 50-bar
    "vol_trend",       # slope of 10-bar volume SMA (normalised)
    "adx_14",          # Wilder ADX 14
    "sma50_slope",     # OLS slope of 50-bar SMA / price
    "rsi_14_zscore",   # RSI(14) rolling z-score
    "dist_sma200",     # distance from 200-bar SMA as % of price
    "roc_10",          # 10-bar rate of change
    "roc_20",          # 20-bar rate of change
    "atr_norm_14",     # normalised ATR(14)
]

# Minimum bars required before ALL features are non-NaN
MIN_BARS_REQUIRED: int = 300   # dominated by SMA-200 + z-score window


# ─────────────────────────────────────────────────────────────────────────────
# Data containers
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FeatureSet:
    """Container for a fully-constructed, standardised feature matrix."""

    df: pd.DataFrame              # rows = timestamps, cols = FEATURE_NAMES
    symbol: str
    feature_names: list[str]
    first_valid_index: int        # first row where ALL features are non-NaN
    raw_df: pd.DataFrame = field(  # un-standardised values (for diagnostics)
        default_factory=pd.DataFrame, repr=False
    )


# ─────────────────────────────────────────────────────────────────────────────
# Feature engineer
# ─────────────────────────────────────────────────────────────────────────────

class FeatureEngineer:
    """
    Computes a deterministic, look-ahead-free feature matrix from OHLCV bars.

    Parameters
    ----------
    config : dict
        Full settings dict (``hmm`` section used for defaults).

    Examples
    --------
    >>> fe = FeatureEngineer(config)
    >>> fs = fe.build_features(ohlcv_df, symbol="SPY")
    >>> X = fs.df.dropna().values   # ready for HMM
    """

    # Features actually fed to the HMM (subset of FEATURE_NAMES)
    HMM_FEATURES: list[str] = [
        "log_ret_1",
        "log_ret_5",
        "realized_vol_20",
        "vol_ratio",
        "vol_norm",
        "adx_14",
        "rsi_14_zscore",
        "dist_sma200",
        "roc_10",
        "atr_norm_14",
    ]

    def __init__(self, config: dict) -> None:
        self.config = config
        self._zscore_window: int = (
            config.get("hmm", {}).get("zscore_window", 252)
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Public API — full pipeline
    # ─────────────────────────────────────────────────────────────────────────

    def build_features(
        self,
        bars: pd.DataFrame,
        symbol: str = "",
        feature_set: Optional[list[str]] = None,
    ) -> FeatureSet:
        """
        Compute and standardise the complete feature matrix.

        Parameters
        ----------
        bars        : pd.DataFrame
            OHLCV data with columns ``open``, ``high``, ``low``, ``close``,
            ``volume``, indexed by timestamp (ascending).
        symbol      : str
        feature_set : list[str], optional
            Subset of ``FEATURE_NAMES`` to compute.  Defaults to all 14.

        Returns
        -------
        FeatureSet
            Standardised feature matrix.  Rows with any NaN are kept;
            callers should filter with ``df.dropna()``.
        """
        cols = feature_set or FEATURE_NAMES
        bars = bars.sort_index()

        o = bars["open"]
        h = bars["high"]
        lo = bars["low"]
        c = bars["close"]
        v = bars["volume"]

        raw: dict[str, pd.Series] = {}

        # Returns
        lr1 = self.log_returns(c, period=1)
        lr5 = self.log_returns(c, period=5)
        lr20 = self.log_returns(c, period=20)

        if "log_ret_1" in cols:
            raw["log_ret_1"] = lr1
        if "log_ret_5" in cols:
            raw["log_ret_5"] = lr5
        if "log_ret_20" in cols:
            raw["log_ret_20"] = lr20

        # Volatility
        rv20 = self.realized_vol(lr1, window=20)
        if "realized_vol_20" in cols:
            raw["realized_vol_20"] = rv20
        if "vol_ratio" in cols:
            raw["vol_ratio"] = self.vol_ratio(lr1, fast=5, slow=20)

        # Volume
        if "vol_norm" in cols:
            raw["vol_norm"] = self.normalized_volume(v, window=50)
        if "vol_trend" in cols:
            raw["vol_trend"] = self.volume_trend(v, sma_window=10, slope_window=10)

        # Trend
        if "adx_14" in cols:
            raw["adx_14"] = self.adx(h, lo, c, period=14)
        if "sma50_slope" in cols:
            raw["sma50_slope"] = self.sma_slope(c, sma_window=50, slope_window=10)

        # Mean reversion
        if "rsi_14_zscore" in cols:
            raw["rsi_14_zscore"] = self.rsi_zscore(c, rsi_period=14,
                                                    zscore_window=self._zscore_window)
        if "dist_sma200" in cols:
            raw["dist_sma200"] = self.dist_from_sma(c, window=200)

        # Momentum
        if "roc_10" in cols:
            raw["roc_10"] = self.roc(c, period=10)
        if "roc_20" in cols:
            raw["roc_20"] = self.roc(c, period=20)

        # Range
        if "atr_norm_14" in cols:
            raw["atr_norm_14"] = self.normalized_atr(h, lo, c, period=14)

        raw_df = pd.DataFrame(raw, index=bars.index)[cols]

        # Standardise each column with rolling z-score
        std_df = self.standardize_features(raw_df, window=self._zscore_window)

        first_valid = int(std_df.dropna().index.get_loc(std_df.dropna().index[0])) \
            if not std_df.dropna().empty else len(std_df)

        logger.debug(
            "build_features: symbol=%s bars=%d valid=%d features=%d",
            symbol, len(bars), len(std_df.dropna()), len(cols),
        )

        return FeatureSet(
            df=std_df,
            symbol=symbol,
            feature_names=cols,
            first_valid_index=first_valid,
            raw_df=raw_df,
        )

    def build_hmm_features(self, bars: pd.DataFrame) -> pd.DataFrame:
        """
        Compute only the subset of features consumed by the HMM engine,
        returning a DataFrame with NaN rows dropped.

        Parameters
        ----------
        bars : pd.DataFrame   OHLCV bar data.

        Returns
        -------
        pd.DataFrame   Columns = ``HMM_FEATURES``; NaN rows removed.
        """
        fs = self.build_features(bars, feature_set=self.HMM_FEATURES)
        clean = fs.df.dropna()
        logger.debug("build_hmm_features: %d usable bars (from %d)", len(clean), len(bars))
        return clean

    # ─────────────────────────────────────────────────────────────────────────
    # Standardisation
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def standardize_features(df: pd.DataFrame, window: int = 252) -> pd.DataFrame:
        """
        Apply a rolling z-score to every column of ``df``.

        z_t = (x_t − μ_{t-window:t}) / σ_{t-window:t}

        Uses ``min_periods = window // 4`` so the first valid z-score appears
        once at least ``window // 4`` observations are available, providing
        earlier signals during the warm-up period.

        Parameters
        ----------
        df     : pd.DataFrame
        window : int   Look-back window (bars).

        Returns
        -------
        pd.DataFrame   Same index/columns; values are z-scores.
        """
        min_p = max(window // 4, 20)
        roll = df.rolling(window=window, min_periods=min_p)
        mu = roll.mean()
        sigma = roll.std()
        return (df - mu) / (sigma + 1e-10)

    # ─────────────────────────────────────────────────────────────────────────
    # Individual feature computations (all static, strictly causal)
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def log_returns(close: pd.Series, period: int = 1) -> pd.Series:
        """
        Compute log returns: ``ln(close_t / close_{t-period})``.

        Parameters
        ----------
        close  : pd.Series
        period : int   Look-back period.

        Returns
        -------
        pd.Series
        """
        return np.log(close / close.shift(period))

    @staticmethod
    def realized_vol(
        returns: pd.Series,
        window: int = 20,
        annualise: bool = True,
    ) -> pd.Series:
        """
        Rolling standard deviation of log returns.

        Parameters
        ----------
        returns   : pd.Series   Log return series.
        window    : int         Rolling window in bars.
        annualise : bool        Multiply by √252 when True (daily data assumed).

        Returns
        -------
        pd.Series
        """
        rv = returns.rolling(window, min_periods=window // 2).std()
        return rv * np.sqrt(252) if annualise else rv

    @staticmethod
    def vol_ratio(
        returns: pd.Series,
        fast: int = 5,
        slow: int = 20,
    ) -> pd.Series:
        """
        Ratio of fast to slow realised volatility (vol acceleration proxy).

        A ratio > 1 indicates rising volatility; < 1 indicates compression.

        Parameters
        ----------
        returns : pd.Series
        fast    : int
        slow    : int

        Returns
        -------
        pd.Series
        """
        fast_vol = returns.rolling(fast, min_periods=fast // 2).std()
        slow_vol = returns.rolling(slow, min_periods=slow // 2).std()
        return fast_vol / (slow_vol + 1e-10)

    @staticmethod
    def normalized_volume(
        volume: pd.Series,
        window: int = 50,
    ) -> pd.Series:
        """
        Volume z-score relative to a rolling mean and std.

        Parameters
        ----------
        volume : pd.Series
        window : int

        Returns
        -------
        pd.Series
        """
        mu = volume.rolling(window, min_periods=window // 2).mean()
        sigma = volume.rolling(window, min_periods=window // 2).std()
        return (volume - mu) / (sigma + 1e-10)

    @staticmethod
    def volume_trend(
        volume: pd.Series,
        sma_window: int = 10,
        slope_window: int = 10,
    ) -> pd.Series:
        """
        OLS slope of the ``sma_window``-bar SMA of volume, normalised by the
        current SMA level so the result is scale-free.

        Parameters
        ----------
        volume       : pd.Series
        sma_window   : int
        slope_window : int   Number of SMA values used for the slope estimate.

        Returns
        -------
        pd.Series
        """
        vol_sma = volume.rolling(sma_window, min_periods=sma_window // 2).mean()

        x = np.arange(slope_window, dtype=float)
        x -= x.mean()
        x_var = float((x ** 2).sum())

        def _slope(window_vals: np.ndarray) -> float:
            if np.any(np.isnan(window_vals)):
                return np.nan
            y = window_vals - window_vals.mean()
            raw_slope = float((x * y).sum()) / x_var
            # Normalise by absolute mean to make it dimensionless
            denom = abs(window_vals.mean()) + 1e-10
            return raw_slope / denom

        return vol_sma.rolling(slope_window, min_periods=slope_window).apply(
            _slope, raw=True
        )

    @staticmethod
    def adx(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        period: int = 14,
    ) -> pd.Series:
        """
        Wilder's Average Directional Index (ADX).

        Uses Wilder's exponential smoothing (EWM with ``alpha=1/period``).

        Parameters
        ----------
        high   : pd.Series
        low    : pd.Series
        close  : pd.Series
        period : int

        Returns
        -------
        pd.Series   ADX values in [0, 100].
        """
        prev_high = high.shift(1)
        prev_low  = low.shift(1)
        prev_close = close.shift(1)

        # True Range
        tr = pd.concat([
            high - low,
            (high - prev_close).abs(),
            (low  - prev_close).abs(),
        ], axis=1).max(axis=1)

        # Raw directional movements
        up_move   = high - prev_high
        down_move = prev_low - low

        plus_dm  = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
        minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

        alpha = 1.0 / period

        # Wilder smoothing
        atr_w      = tr.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
        plus_dm_w  = plus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
        minus_dm_w = minus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean()

        plus_di  = 100.0 * plus_dm_w  / (atr_w + 1e-10)
        minus_di = 100.0 * minus_dm_w / (atr_w + 1e-10)

        dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
        adx_val = dx.ewm(alpha=alpha, adjust=False, min_periods=period).mean()

        return adx_val

    @staticmethod
    def sma(series: pd.Series, window: int) -> pd.Series:
        """Simple moving average."""
        return series.rolling(window, min_periods=window // 2).mean()

    @staticmethod
    def ema(series: pd.Series, span: int) -> pd.Series:
        """Exponential moving average."""
        return series.ewm(span=span, adjust=False).mean()

    @staticmethod
    def sma_slope(
        series: pd.Series,
        sma_window: int = 50,
        slope_window: int = 10,
    ) -> pd.Series:
        """
        OLS slope of the ``sma_window``-bar SMA normalised by the SMA level.

        A positive value means the SMA is rising; negative = falling.

        Parameters
        ----------
        series       : pd.Series   Close prices.
        sma_window   : int
        slope_window : int   Bars of SMA used for the slope regression.

        Returns
        -------
        pd.Series   Normalised slope (dimensionless).
        """
        sma_val = series.rolling(sma_window, min_periods=sma_window // 2).mean()

        x = np.arange(slope_window, dtype=float)
        x -= x.mean()
        x_var = float((x ** 2).sum())

        def _slope(y: np.ndarray) -> float:
            if np.any(np.isnan(y)):
                return np.nan
            y_c = y - y.mean()
            raw = float((x * y_c).sum()) / x_var
            return raw / (abs(y.mean()) + 1e-10)

        return sma_val.rolling(slope_window, min_periods=slope_window).apply(
            _slope, raw=True
        )

    @staticmethod
    def rsi(close: pd.Series, period: int = 14) -> pd.Series:
        """
        Wilder's Relative Strength Index in [0, 100].

        Uses EWM with ``alpha=1/period`` (Wilder smoothing).

        Parameters
        ----------
        close  : pd.Series
        period : int

        Returns
        -------
        pd.Series
        """
        delta = close.diff()
        gain  = delta.clip(lower=0.0)
        loss  = (-delta).clip(lower=0.0)

        alpha = 1.0 / period
        avg_gain = gain.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
        avg_loss = loss.ewm(alpha=alpha, adjust=False, min_periods=period).mean()

        rs = avg_gain / (avg_loss + 1e-10)
        return 100.0 - 100.0 / (1.0 + rs)

    def rsi_zscore(
        self,
        close: pd.Series,
        rsi_period: int = 14,
        zscore_window: int = 252,
    ) -> pd.Series:
        """
        Rolling z-score of RSI(``rsi_period``).

        Standardising the RSI removes the absolute [0,100] scale so the
        HMM emission model sees a zero-mean, unit-variance quantity.

        Parameters
        ----------
        close         : pd.Series
        rsi_period    : int
        zscore_window : int

        Returns
        -------
        pd.Series
        """
        rsi_raw = self.rsi(close, period=rsi_period)
        mu    = rsi_raw.rolling(zscore_window, min_periods=zscore_window // 4).mean()
        sigma = rsi_raw.rolling(zscore_window, min_periods=zscore_window // 4).std()
        return (rsi_raw - mu) / (sigma + 1e-10)

    @staticmethod
    def dist_from_sma(close: pd.Series, window: int = 200) -> pd.Series:
        """
        Fractional distance of price from its ``window``-bar SMA.

        dist = (close − SMA) / close

        Positive → price above SMA (uptrend); negative → below (downtrend).

        Parameters
        ----------
        close  : pd.Series
        window : int

        Returns
        -------
        pd.Series
        """
        sma_val = close.rolling(window, min_periods=window // 2).mean()
        return (close - sma_val) / (close + 1e-10)

    @staticmethod
    def roc(close: pd.Series, period: int = 10) -> pd.Series:
        """
        Rate-of-change: ``(close_t − close_{t-period}) / close_{t-period}``.

        Parameters
        ----------
        close  : pd.Series
        period : int

        Returns
        -------
        pd.Series
        """
        return (close - close.shift(period)) / (close.shift(period) + 1e-10)

    @staticmethod
    def normalized_atr(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        period: int = 14,
    ) -> pd.Series:
        """
        ATR(``period``) divided by the closing price — removes price-level
        dependency and makes the feature comparable across instruments.

        Parameters
        ----------
        high   : pd.Series
        low    : pd.Series
        close  : pd.Series
        period : int

        Returns
        -------
        pd.Series
        """
        prev_close = close.shift(1)
        tr = pd.concat([
            high - low,
            (high - prev_close).abs(),
            (low  - prev_close).abs(),
        ], axis=1).max(axis=1)

        alpha = 1.0 / period
        atr_val = tr.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
        return atr_val / (close + 1e-10)

    # ─────────────────────────────────────────────────────────────────────────
    # Look-ahead bias guard
    # ─────────────────────────────────────────────────────────────────────────

    def no_lookahead_check(
        self,
        features: pd.DataFrame,
        raw_bars: pd.DataFrame,
        sample_n: int = 30,
        rtol: float = 1e-5,
    ) -> bool:
        """
        Verify that no feature value at bar ``t`` incorporates information
        from bars ``t+1, t+2, …``.

        Strategy: for ``sample_n`` randomly sampled bar indices ``t``,
        recompute the full feature matrix on ``raw_bars.iloc[:t+1]`` and
        check that the value at the last row matches ``features.iloc[t]``.

        Parameters
        ----------
        features  : pd.DataFrame
            Pre-computed feature matrix (rows indexed by timestamp).
        raw_bars  : pd.DataFrame
            Original OHLCV data used to produce ``features``.
        sample_n  : int   Number of random indices to test.
        rtol      : float Relative tolerance for floating-point comparison.

        Returns
        -------
        bool   ``True`` if no look-ahead bias detected.

        Raises
        ------
        AssertionError
            On the first detected violation (feature name + bar index).
        """
        feature_cols = [c for c in features.columns if c in FEATURE_NAMES]
        n = len(features)
        min_idx = MIN_BARS_REQUIRED

        if n <= min_idx:
            logger.warning("no_lookahead_check: too few bars (%d) to test", n)
            return True

        rng = np.random.default_rng(seed=42)
        test_indices = sorted(
            rng.choice(range(min_idx, n), size=min(sample_n, n - min_idx), replace=False)
        )

        for idx in test_indices:
            ts = features.index[idx]
            partial_bars = raw_bars.loc[raw_bars.index <= ts]
            partial_fs = self.build_features(
                partial_bars,
                feature_set=feature_cols,
            )
            if partial_fs.df.dropna().empty:
                continue

            partial_last = partial_fs.df.iloc[-1]
            full_row     = features.iloc[idx]

            for col in feature_cols:
                if col not in partial_last.index:
                    continue
                pv = partial_last[col]
                fv = full_row[col]
                if np.isnan(pv) or np.isnan(fv):
                    continue
                if not np.isclose(pv, fv, rtol=rtol, atol=1e-8):
                    raise AssertionError(
                        f"LOOK-AHEAD BIAS detected at bar {idx} (ts={ts}), "
                        f"feature '{col}': partial={pv:.8f} vs full={fv:.8f}"
                    )

        logger.info("no_lookahead_check PASSED (%d indices tested)", len(test_indices))
        return True
