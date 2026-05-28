"""
core
====
Business-logic layer for regime-trader.

Sub-modules
-----------
hmm_engine        : Hidden Markov Model for volatility-regime detection
regime_strategies : Volatility-regime-based allocation rules
risk_manager      : Position sizing, leverage enforcement, drawdown guards
signal_generator  : Combines HMM output + strategy rules into tradeable signals
"""

from core.hmm_engine import HMMEngine
from core.regime_strategies import RegimeStrategies
from core.risk_manager import RiskManager
from core.signal_generator import SignalGenerator

__all__ = [
    "HMMEngine",
    "RegimeStrategies",
    "RiskManager",
    "SignalGenerator",
]
