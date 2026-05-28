"""
backtest
========
Walk-forward backtesting and performance analytics framework.

Sub-modules
-----------
backtester  : Walk-forward engine that drives train/test splits
performance : Metrics — Sharpe, Sortino, max drawdown, regime breakdown
stress_test : Synthetic crash injection and gap simulation
"""

from backtest.backtester import Backtester
from backtest.performance import PerformanceAnalyzer
from backtest.stress_test import StressTester

__all__ = [
    "Backtester",
    "PerformanceAnalyzer",
    "StressTester",
]
