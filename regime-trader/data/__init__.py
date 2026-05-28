"""
data
====
Market data acquisition and feature-engineering pipeline.

Sub-modules
-----------
market_data         : Real-time and historical OHLCV data fetching via Alpaca
feature_engineering : Technical indicators and model-ready feature computation
"""

from data.market_data import MarketData
from data.feature_engineering import FeatureEngineer

__all__ = [
    "MarketData",
    "FeatureEngineer",
]
