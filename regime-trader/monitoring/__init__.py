"""
monitoring
==========
Observability stack for regime-trader.

Sub-modules
-----------
logger    : Structured JSON logging with rotating file handler
dashboard : Rich-powered terminal live dashboard
alerts    : Rate-limited email / webhook alert dispatcher
"""

from monitoring.logger import get_logger
from monitoring.dashboard import Dashboard
from monitoring.alerts import AlertDispatcher

__all__ = [
    "get_logger",
    "Dashboard",
    "AlertDispatcher",
]
