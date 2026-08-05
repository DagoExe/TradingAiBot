"""
monitoring
==========
Observability stack for regime-trader.

Sub-modules
-----------
logger        : Structured JSON logging with rotating file handler
dashboard     : Rich-powered terminal live dashboard
web_dashboard : Read-only browser dashboard + JSON API (FastAPI, separate
                process — imported on demand so FastAPI stays optional)
alerts        : Rate-limited email / webhook alert dispatcher
"""

from monitoring.logger import get_logger
from monitoring.dashboard import Dashboard
from monitoring.alerts import AlertDispatcher

__all__ = [
    "get_logger",
    "Dashboard",
    "AlertDispatcher",
]
