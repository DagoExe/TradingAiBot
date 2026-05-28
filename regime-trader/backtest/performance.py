"""
backtest/performance.py
=======================
Performance analytics for the allocation-based walk-forward backtester.

All metrics are computed on a DAILY NAV series.
Returns = nav_t / nav_{t-1} − 1.
Annualisation assumes 252 trading days per year.

Metrics
-------
Core
  total_return, cagr, annualised_vol
  sharpe, sortino, calmar
  max_drawdown, max_drawdown_duration_days
  win_rate, avg_win, avg_loss, profit_factor
  n_trades (rebalances), avg_holding_bars

Regime breakdown
  Regime | % Time In | Return Contribution | Avg Return | Vol | Sharpe

Confidence buckets
  <50 % | 50-60 % | 60-70 % | ≥70 %   →  Sharpe, win rate, avg return

Worst-case
  worst_day, worst_week, worst_month
  max_consecutive_losses, longest_underwater_days

Benchmarks (when run with --compare)
  Buy-and-hold, SMA-200, Random (100 seeds, mean ± std)

Output
------
  Rich formatted tables to terminal via print_summary()
  CSV exports: equity_curve.csv, trade_log.csv,
               regime_history.csv, benchmark_comparison.csv
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Rich is optional for pure computation; only required for print_summary()
try:
    from rich.console import Console
    from rich.table import Table
    from rich import box as rich_box
    _RICH_AVAILABLE = True
except ImportError:
    _RICH_AVAILABLE = False


# ─────────────────────────────────────────────────────────────────────────────
# Report dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PerformanceReport:
    """Full performance report produced by :class:`PerformanceAnalyzer`."""

    # ── Core return metrics ──────────────────────────────────────────────────
    total_return:        float = 0.0
    cagr:                float = 0.0
    annualised_vol:      float = 0.0

    # ── Risk-adjusted ─────────────────────────────────────────────────────────
    sharpe_ratio:        float = 0.0
    sortino_ratio:       float = 0.0
    calmar_ratio:        float = 0.0

    # ── Drawdown ──────────────────────────────────────────────────────────────
    max_drawdown:        float = 0.0   # fraction e.g. 0.15 = -15 %
    max_drawdown_duration_days: int = 0
    avg_drawdown:        float = 0.0

    # ── Trade statistics ──────────────────────────────────────────────────────
    n_trades:            int   = 0     # number of rebalance events
    win_rate:            float = 0.0   # fraction of positive-return days
    avg_win:             float = 0.0   # mean of positive daily returns
    avg_loss:            float = 0.0   # mean of negative daily returns (abs)
    profit_factor:       float = 0.0
    avg_holding_bars:    float = 0.0   # bars between rebalances

    # ── Worst-case ───────────────────────────────────────────────────────────
    worst_day:           float = 0.0
    worst_week:          float = 0.0
    worst_month:         float = 0.0
    max_consecutive_losses: int = 0
    longest_underwater_days: int = 0

    # ── Regime breakdown ─────────────────────────────────────────────────────
    regime_breakdown:    pd.DataFrame = field(default_factory=pd.DataFrame)

    # ── Confidence breakdown ─────────────────────────────────────────────────
    confidence_breakdown: pd.DataFrame = field(default_factory=pd.DataFrame)

    # ── Benchmark comparison ─────────────────────────────────────────────────
    benchmark_total_return: Optional[float] = None
    benchmark_sharpe:       Optional[float] = None
    information_ratio:      Optional[float] = None
    alpha:                  Optional[float] = None
    beta:                   Optional[float] = None

    # ── Metadata ─────────────────────────────────────────────────────────────
    start_date:          Optional[pd.Timestamp] = None
    end_date:            Optional[pd.Timestamp] = None
    risk_free_rate:      float = 0.045
    n_bars:              int   = 0


# ─────────────────────────────────────────────────────────────────────────────
# Analyzer
# ─────────────────────────────────────────────────────────────────────────────

class PerformanceAnalyzer:
    """
    Computes performance metrics from a daily NAV series.

    Parameters
    ----------
    config : dict   Full settings dict (uses ``backtest.risk_free_rate``).
    """

    CONFIDENCE_BUCKETS = [
        (0.00, 0.50, "<50 %"),
        (0.50, 0.60, "50-60 %"),
        (0.60, 0.70, "60-70 %"),
        (0.70, 1.01, "≥70 %"),
    ]

    def __init__(self, config: dict) -> None:
        self.config = config
        self._rfr   = config.get("backtest", {}).get("risk_free_rate", 0.045)

    # ─────────────────────────────────────────────────────────────────────────
    # Main entry point
    # ─────────────────────────────────────────────────────────────────────────

    def analyze(
        self,
        nav_series:    pd.Series,
        trade_log:     Optional[pd.DataFrame] = None,
        regime_series: Optional[pd.Series]    = None,
        benchmark:     Optional[pd.Series]    = None,
    ) -> PerformanceReport:
        """
        Generate a full :class:`PerformanceReport`.

        Parameters
        ----------
        nav_series    : pd.Series   Daily NAV (not returns), indexed by date.
        trade_log     : pd.DataFrame, optional
            Rebalance events with columns ``timestamp``, ``target_alloc``, etc.
        regime_series : pd.Series, optional
            Daily regime labels aligned with ``nav_series``.
        benchmark     : pd.Series, optional
            Benchmark NAV series for comparison metrics.

        Returns
        -------
        PerformanceReport
        """
        nav     = nav_series.dropna().sort_index()
        ret     = nav.pct_change().dropna()
        n_bars  = len(nav)

        if n_bars < 2:
            return PerformanceReport(n_bars=n_bars)

        # ── Core metrics ──────────────────────────────────────────────────────
        total_ret  = float(nav.iloc[-1] / nav.iloc[0] - 1)
        cagr_val   = self._cagr(nav)
        ann_vol    = float(ret.std() * np.sqrt(252))

        sharpe_val  = self.sharpe(ret, self._rfr)
        sortino_val = self.sortino(ret, self._rfr)
        max_dd, dd_dur = self.max_drawdown(nav)
        calmar_val  = self.calmar(nav, cagr_val)

        # ── Daily win/loss statistics ────────────────────────────────────────
        pos_ret = ret[ret > 0]
        neg_ret = ret[ret < 0]
        win_rate    = float(len(pos_ret) / len(ret)) if len(ret) > 0 else 0.0
        avg_win     = float(pos_ret.mean()) if len(pos_ret) > 0 else 0.0
        avg_loss    = float(neg_ret.abs().mean()) if len(neg_ret) > 0 else 0.0
        sum_wins    = float(pos_ret.sum()) if len(pos_ret) > 0 else 0.0
        sum_losses  = float(neg_ret.abs().sum()) if len(neg_ret) > 0 else 1e-10
        pf          = sum_wins / sum_losses

        # ── Trade statistics ─────────────────────────────────────────────────
        n_trades    = len(trade_log) if trade_log is not None and not trade_log.empty else 0
        avg_holding = float(n_bars / n_trades) if n_trades > 0 else float(n_bars)

        # ── Drawdown average ──────────────────────────────────────────────────
        rolling_max = nav.cummax()
        dd_series   = (nav - rolling_max) / rolling_max
        avg_dd      = float(dd_series.mean())

        # ── Worst-case ────────────────────────────────────────────────────────
        worst_day   = float(ret.min()) if len(ret) > 0 else 0.0
        worst_week  = float(ret.rolling(5).sum().min()) if len(ret) >= 5 else worst_day
        worst_month = float(ret.rolling(21).sum().min()) if len(ret) >= 21 else worst_week

        # Max consecutive losses
        loss_streak = self._max_consecutive_losses(ret)
        # Longest time underwater
        underwater_days = self._longest_underwater(nav)

        # ── Regime breakdown ─────────────────────────────────────────────────
        reg_breakdown = pd.DataFrame()
        if regime_series is not None and not regime_series.empty:
            try:
                reg_breakdown = self.regime_breakdown(ret, regime_series)
            except Exception as exc:
                logger.debug("Regime breakdown failed: %s", exc)

        # ── Confidence breakdown ──────────────────────────────────────────────
        conf_breakdown = pd.DataFrame()
        if trade_log is not None and "probability" in (trade_log.columns if hasattr(trade_log, "columns") else []):
            try:
                conf_breakdown = self._confidence_breakdown(ret, trade_log)
            except Exception as exc:
                logger.debug("Confidence breakdown failed: %s", exc)

        # ── Benchmark comparison ──────────────────────────────────────────────
        bm_return = bm_sharpe = ir = alpha = beta = None
        if benchmark is not None:
            bm_nav    = benchmark.reindex(nav.index, method="ffill").dropna()
            bm_ret    = bm_nav.pct_change().dropna()
            common    = ret.index.intersection(bm_ret.index)
            if len(common) > 10:
                bm_return = float(bm_nav.iloc[-1] / bm_nav.iloc[0] - 1)
                bm_sharpe = self.sharpe(bm_ret.reindex(common), self._rfr)
                ir        = self.information_ratio(ret.reindex(common), bm_ret.reindex(common))
                alpha, beta = self._alpha_beta(ret.reindex(common), bm_ret.reindex(common))

        return PerformanceReport(
            total_return             = total_ret,
            cagr                     = cagr_val,
            annualised_vol           = ann_vol,
            sharpe_ratio             = sharpe_val,
            sortino_ratio            = sortino_val,
            calmar_ratio             = calmar_val,
            max_drawdown             = max_dd,
            max_drawdown_duration_days = dd_dur,
            avg_drawdown             = avg_dd,
            n_trades                 = n_trades,
            win_rate                 = win_rate,
            avg_win                  = avg_win,
            avg_loss                 = avg_loss,
            profit_factor            = pf,
            avg_holding_bars         = avg_holding,
            worst_day                = worst_day,
            worst_week               = worst_week,
            worst_month              = worst_month,
            max_consecutive_losses   = loss_streak,
            longest_underwater_days  = underwater_days,
            regime_breakdown         = reg_breakdown,
            confidence_breakdown     = conf_breakdown,
            benchmark_total_return   = bm_return,
            benchmark_sharpe         = bm_sharpe,
            information_ratio        = ir,
            alpha                    = alpha,
            beta                     = beta,
            start_date               = nav.index[0],
            end_date                 = nav.index[-1],
            risk_free_rate           = self._rfr,
            n_bars                   = n_bars,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Individual metrics (static, exposed for unit tests)
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def sharpe(
        returns:        pd.Series,
        risk_free_rate: float = 0.045,
    ) -> float:
        """
        Annualised Sharpe ratio.

        Sharpe = (mean_daily_return − rfr/252) / std_daily_return × √252

        Parameters
        ----------
        returns       : pd.Series   Daily returns.
        risk_free_rate: float       Annualised risk-free rate.

        Returns
        -------
        float
        """
        ret = returns.dropna()
        if len(ret) < 2:
            return 0.0
        daily_rfr = risk_free_rate / 252.0
        excess    = ret - daily_rfr
        std       = float(excess.std())
        if std < 1e-12:
            return 0.0
        return float(excess.mean() / std * np.sqrt(252))

    @staticmethod
    def sortino(
        returns:        pd.Series,
        risk_free_rate: float = 0.045,
    ) -> float:
        """
        Annualised Sortino ratio (penalises only downside deviation).

        Downside deviation = std of returns below 0.

        Parameters
        ----------
        returns       : pd.Series
        risk_free_rate: float

        Returns
        -------
        float
        """
        ret = returns.dropna()
        if len(ret) < 2:
            return 0.0
        daily_rfr   = risk_free_rate / 252.0
        excess      = ret - daily_rfr
        downside    = ret[ret < 0]
        down_std    = float(downside.std()) if len(downside) > 1 else 1e-12
        if down_std < 1e-12:
            return 0.0
        return float(excess.mean() / down_std * np.sqrt(252))

    @staticmethod
    def max_drawdown(nav: pd.Series) -> tuple[float, int]:
        """
        Maximum drawdown and its duration (peak → trough).

        Parameters
        ----------
        nav : pd.Series   NAV (not returns).

        Returns
        -------
        tuple[float, int]   (max_drawdown_fraction, duration_in_trading_days)
        """
        nav = nav.dropna()
        if len(nav) < 2:
            return 0.0, 0

        rolling_max = nav.cummax()
        dd          = (nav - rolling_max) / rolling_max.replace(0, np.nan)
        max_dd      = float(dd.min())

        # Duration: peak → subsequent trough
        peak_idx = rolling_max.eq(nav).cumsum()
        duration = 0
        for grp_id in peak_idx.unique():
            grp = dd[peak_idx == grp_id]
            if len(grp) > duration:
                duration = len(grp)

        return max_dd, duration

    @staticmethod
    def calmar(nav: pd.Series, annualised_return: float) -> float:
        """
        Calmar ratio = CAGR / |max_drawdown|.

        Parameters
        ----------
        nav              : pd.Series
        annualised_return: float

        Returns
        -------
        float
        """
        max_dd, _ = PerformanceAnalyzer.max_drawdown(nav)
        if abs(max_dd) < 1e-12:
            return 0.0
        return annualised_return / abs(max_dd)

    @staticmethod
    def information_ratio(
        strategy_returns:  pd.Series,
        benchmark_returns: pd.Series,
    ) -> float:
        """
        Annualised information ratio.

        IR = mean(active_return) / std(active_return) × √252.

        Parameters
        ----------
        strategy_returns  : pd.Series
        benchmark_returns : pd.Series

        Returns
        -------
        float
        """
        common  = strategy_returns.index.intersection(benchmark_returns.index)
        active  = strategy_returns.reindex(common) - benchmark_returns.reindex(common)
        active  = active.dropna()
        if len(active) < 2:
            return 0.0
        std = float(active.std())
        if std < 1e-12:
            return 0.0
        return float(active.mean() / std * np.sqrt(252))

    def regime_breakdown(
        self,
        returns: pd.Series,
        regimes: pd.Series,
    ) -> pd.DataFrame:
        """
        Per-regime performance statistics.

        Aligns ``returns`` and ``regimes`` on the common date index.

        Parameters
        ----------
        returns : pd.Series   Daily strategy returns.
        regimes : pd.Series   Daily regime labels (aligned with returns).

        Returns
        -------
        pd.DataFrame
            Index = regime label.
            Columns = days, pct_time, total_return, cagr, annualised_vol,
                      sharpe, max_drawdown, win_rate.
        """
        common   = returns.index.intersection(regimes.index)
        ret_c    = returns.reindex(common).dropna()
        reg_c    = regimes.reindex(common).fillna("UNKNOWN")
        n_total  = len(ret_c)

        rows = []
        for regime_name, grp in ret_c.groupby(reg_c.reindex(ret_c.index)):
            n = len(grp)
            if n == 0:
                continue

            total_ret = float((1 + grp).prod() - 1)
            ann_vol   = float(grp.std() * np.sqrt(252)) if n > 1 else 0.0
            sh        = self.sharpe(grp, self._rfr)
            wr        = float((grp > 0).sum() / n)

            rows.append({
                "regime":       str(regime_name),
                "days":         n,
                "pct_time":     n / n_total,
                "total_return": total_ret,
                "annualised_vol": ann_vol,
                "sharpe":       sh,
                "win_rate":     wr,
            })

        return pd.DataFrame(rows).set_index("regime") if rows else pd.DataFrame()

    # ─────────────────────────────────────────────────────────────────────────
    # Output
    # ─────────────────────────────────────────────────────────────────────────

    def print_summary(self, report: PerformanceReport) -> None:
        """
        Print a formatted performance summary to the terminal.

        Uses Rich if available; falls back to plain text.

        Parameters
        ----------
        report : PerformanceReport
        """
        if _RICH_AVAILABLE:
            self._print_rich_summary(report)
        else:
            self._print_plain_summary(report)

    def print_benchmark_comparison(self, bench: dict) -> None:
        """
        Print benchmark comparison table.

        Parameters
        ----------
        bench : dict   From :meth:`Backtester._run_benchmarks`.
        """
        if _RICH_AVAILABLE:
            self._print_rich_benchmarks(bench)
        else:
            logger.info("Benchmark comparison: %s", bench)

    def export_csv(
        self,
        nav:     pd.Series,
        trades:  pd.DataFrame,
        regimes: pd.DataFrame,
        out_dir: str = ".",
    ) -> None:
        """
        Write equity_curve.csv, trade_log.csv, regime_history.csv.

        Parameters
        ----------
        nav     : pd.Series
        trades  : pd.DataFrame
        regimes : pd.DataFrame
        out_dir : str
        """
        os.makedirs(out_dir, exist_ok=True)
        nav.to_csv(os.path.join(out_dir, "equity_curve.csv"), header=["nav"])
        if not trades.empty:
            trades.to_csv(os.path.join(out_dir, "trade_log.csv"), index=False)
        if not regimes.empty:
            regimes.to_csv(os.path.join(out_dir, "regime_history.csv"), index=False)
        logger.info("CSV output written to %s/", out_dir)

    @staticmethod
    def to_dict(report: PerformanceReport) -> dict:
        """
        Serialise a :class:`PerformanceReport` to a JSON-friendly dict.
        (Excludes DataFrame fields.)
        """
        skip = {"regime_breakdown", "confidence_breakdown"}
        return {
            k: v for k, v in vars(report).items()
            if k not in skip and not isinstance(v, pd.DataFrame)
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _cagr(nav: pd.Series) -> float:
        """CAGR = (end/start)^(252/n_bars) − 1."""
        nav = nav.dropna()
        n   = len(nav)
        if n < 2 or float(nav.iloc[0]) == 0:
            return 0.0
        return float((nav.iloc[-1] / nav.iloc[0]) ** (252.0 / n) - 1)

    @staticmethod
    def _max_consecutive_losses(returns: pd.Series) -> int:
        """Count the longest run of negative-return days."""
        streak = max_streak = 0
        for r in returns:
            if r < 0:
                streak += 1
                max_streak = max(max_streak, streak)
            else:
                streak = 0
        return max_streak

    @staticmethod
    def _longest_underwater(nav: pd.Series) -> int:
        """Count the longest contiguous run of bars below a prior peak."""
        nav  = nav.dropna()
        peak = nav.cummax()
        dd   = nav < peak
        streak = max_streak = 0
        for v in dd:
            if v:
                streak += 1
                max_streak = max(max_streak, streak)
            else:
                streak = 0
        return max_streak

    @staticmethod
    def _alpha_beta(
        strategy_returns: pd.Series,
        benchmark_returns: pd.Series,
    ) -> tuple[float, float]:
        """OLS regression alpha and beta against benchmark."""
        x = benchmark_returns.values
        y = strategy_returns.values
        if len(x) < 3:
            return 0.0, 1.0
        cov   = np.cov(y, x)
        beta  = float(cov[0, 1] / (cov[1, 1] + 1e-12))
        alpha = float(y.mean() - beta * x.mean())
        return alpha * 252, beta   # annualise alpha

    def _confidence_breakdown(
        self,
        returns:   pd.Series,
        trade_log: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Group rebalance events by HMM confidence and compute metrics.

        Requires ``trade_log`` to have a ``timestamp`` and ``probability``
        column (populated by the OOS simulation).
        """
        if "probability" not in trade_log.columns or "timestamp" not in trade_log.columns:
            return pd.DataFrame()

        rows = []
        for lo, hi, label in self.CONFIDENCE_BUCKETS:
            mask   = (trade_log["probability"] >= lo) & (trade_log["probability"] < hi)
            bucket = trade_log[mask]

            # Returns in the period from one rebalance to the next
            if bucket.empty:
                continue

            bucket_rets = []
            ts_list = sorted(bucket["timestamp"].tolist())
            for ts in ts_list:
                # Returns from ts to next trade (or end)
                future = returns[returns.index >= ts]
                slice_ = future.iloc[:int(float(returns.index.shape[0]) * 0.1) + 1]
                bucket_rets.extend(slice_.tolist())

            if not bucket_rets:
                continue

            bret   = pd.Series(bucket_rets)
            sh     = self.sharpe(bret, self._rfr)
            wr     = float((bret > 0).mean())
            avg_pl = float(bret.mean())

            rows.append({
                "confidence": label,
                "trades":     len(bucket),
                "sharpe":     sh,
                "win_rate":   wr,
                "avg_return": avg_pl,
            })

        return pd.DataFrame(rows).set_index("confidence") if rows else pd.DataFrame()

    # ─────────────────────────────────────────────────────────────────────────
    # Rich / plain printing
    # ─────────────────────────────────────────────────────────────────────────

    def _print_rich_summary(self, r: PerformanceReport) -> None:
        """Render a Rich table to the console."""
        console = Console()

        # ── Overview table ────────────────────────────────────────────────────
        t = Table(title="═ Performance Summary ═", box=rich_box.ROUNDED, show_header=True)
        t.add_column("Metric",  style="bold cyan",  no_wrap=True)
        t.add_column("Value",   style="bold white", justify="right")

        def _pct(v):  return f"{v*100:+.2f} %"
        def _f2(v):   return f"{v:.2f}"
        def _f3(v):   return f"{v:.3f}"

        rows = [
            ("Period",             f"{r.start_date.date() if r.start_date else '?'} → "
                                   f"{r.end_date.date() if r.end_date else '?'}"),
            ("N Bars",             str(r.n_bars)),
            ("── Returns ──",      ""),
            ("Total Return",       _pct(r.total_return)),
            ("CAGR",               _pct(r.cagr)),
            ("Annualised Vol",     _pct(r.annualised_vol)),
            ("── Risk-Adjusted ──",""),
            ("Sharpe",             _f2(r.sharpe_ratio)),
            ("Sortino",            _f2(r.sortino_ratio)),
            ("Calmar",             _f2(r.calmar_ratio)),
            ("── Drawdown ──",     ""),
            ("Max Drawdown",       _pct(r.max_drawdown)),
            ("DD Duration",        f"{r.max_drawdown_duration_days} days"),
            ("Longest Underwater", f"{r.longest_underwater_days} days"),
            ("── Daily Stats ──",  ""),
            ("Win Rate",           f"{r.win_rate*100:.1f} %"),
            ("Avg Win",            _pct(r.avg_win)),
            ("Avg Loss",           _pct(r.avg_loss)),
            ("Profit Factor",      _f2(r.profit_factor)),
            ("── Trades ──",       ""),
            ("N Rebalances",       str(r.n_trades)),
            ("Avg Hold (bars)",    _f2(r.avg_holding_bars)),
            ("── Worst Case ──",   ""),
            ("Worst Day",          _pct(r.worst_day)),
            ("Worst Week",         _pct(r.worst_week)),
            ("Worst Month",        _pct(r.worst_month)),
            ("Max Consec. Losses", str(r.max_consecutive_losses)),
        ]
        for k, v in rows:
            style = "dim" if v == "" else "white"
            t.add_row(k, v, style=style)

        console.print(t)

        # ── Regime breakdown ──────────────────────────────────────────────────
        if not r.regime_breakdown.empty:
            rt = Table(title="Regime Performance Breakdown",
                       box=rich_box.SIMPLE_HEAD)
            for col in ["Regime", "Days", "% Time", "Total Ret", "Ann Vol", "Sharpe", "Win Rate"]:
                rt.add_column(col, justify="right" if col != "Regime" else "left")
            for idx, row in r.regime_breakdown.iterrows():
                rt.add_row(
                    str(idx),
                    str(int(row.get("days", 0))),
                    f"{row.get('pct_time', 0)*100:.1f} %",
                    f"{row.get('total_return', 0)*100:+.1f} %",
                    f"{row.get('annualised_vol', 0)*100:.1f} %",
                    f"{row.get('sharpe', 0):.2f}",
                    f"{row.get('win_rate', 0)*100:.1f} %",
                )
            console.print(rt)

        # ── Confidence breakdown ──────────────────────────────────────────────
        if not r.confidence_breakdown.empty:
            ct = Table(title="HMM Confidence Bucketed Performance",
                       box=rich_box.SIMPLE_HEAD)
            for col in ["Confidence", "Trades", "Sharpe", "Win Rate", "Avg Return"]:
                ct.add_column(col, justify="right" if col != "Confidence" else "left")
            for idx, row in r.confidence_breakdown.iterrows():
                ct.add_row(
                    str(idx),
                    str(int(row.get("trades", 0))),
                    f"{row.get('sharpe', 0):.2f}",
                    f"{row.get('win_rate', 0)*100:.1f} %",
                    f"{row.get('avg_return', 0)*100:+.3f} %",
                )
            console.print(ct)

    def _print_plain_summary(self, r: PerformanceReport) -> None:
        """Fallback plain-text summary."""
        lines = [
            "═══ Performance Summary ═══",
            f"Total Return : {r.total_return*100:+.2f} %",
            f"CAGR         : {r.cagr*100:+.2f} %",
            f"Sharpe       : {r.sharpe_ratio:.2f}",
            f"Sortino      : {r.sortino_ratio:.2f}",
            f"Max DD       : {r.max_drawdown*100:.2f} %  ({r.max_drawdown_duration_days} days)",
            f"Win Rate     : {r.win_rate*100:.1f} %",
            f"N Rebalances : {r.n_trades}",
        ]
        print("\n".join(lines))

    def _print_rich_benchmarks(self, bench: dict) -> None:
        """Print benchmark comparison table."""
        if not _RICH_AVAILABLE:
            return
        console = Console()
        t = Table(title="Benchmark Comparison", box=rich_box.ROUNDED)
        t.add_column("Strategy",      style="bold")
        t.add_column("Total Return",  justify="right")
        t.add_column("Sharpe",        justify="right")

        for label, result in [
            ("Buy & Hold",  bench.get("buy_and_hold")),
            ("SMA-200",     bench.get("sma200")),
        ]:
            if result and hasattr(result, "total_return"):
                t.add_row(
                    label,
                    f"{result.total_return*100:+.1f} %",
                    f"{result.sharpe_ratio:.2f}",
                )

        mean_sh  = bench.get("random_sharpe_mean", 0)
        std_sh   = bench.get("random_sharpe_std", 0)
        t.add_row(
            "Random (100 seeds)",
            "—",
            f"{mean_sh:.2f} ± {std_sh:.2f}",
        )
        console.print(t)
