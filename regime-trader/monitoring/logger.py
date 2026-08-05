"""
monitoring/logger.py
====================
Structured JSON logging with four rotating log files and Rich console output.

Log files
---------
logs/main.log    — all events (INFO+)
logs/trades.log  — order / fill events
logs/alerts.log  — alert dispatches
logs/regime.log  — regime-change events

Every JSON record includes the trading context injected automatically via
``set_trading_context()``:
    timestamp, level, logger, message,
    regime, probability, equity, daily_pnl, positions, session_id

Rotation
--------
10 MB per file, 30 backup files.  Use ``setup_logging()`` once at startup;
``get_logger(name)`` / ``get_trade_logger()`` etc. can then be called freely.
"""

from __future__ import annotations

from timeutils import utcfromtimestamp

import json
import logging
import logging.handlers
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional


# ─── Module-level state ────────────────────────────────────────────────────────

_LOGGER_REGISTRY: dict[str, logging.Logger] = {}

# ONE RotatingFileHandler per log file, shared by every logger that writes to
# it.  On Windows os.rename() during rollover fails if ANY open handle exists
# on the file — multiple handlers on the same file (root + "main" + trade
# loggers) guarantee that failure.  Sharing a single handler removes the
# extra handles; handlers are internally locked so sharing is thread-safe.
_FILE_HANDLER_REGISTRY: dict[str, logging.Handler] = {}

# Thread-local trading context — injected into every log record
_ctx = threading.local()

_LOG_DIR: Path   = Path("logs")
_SETUP_DONE: bool = False

_RICH_AVAILABLE: bool | None = None


# ─── Log-file constants ────────────────────────────────────────────────────────

_MAIN_LOG    = "main.log"
_TRADES_LOG  = "trades.log"
_ALERTS_LOG  = "alerts.log"
_REGIME_LOG  = "regime.log"

_MAX_BYTES   = 10 * 1024 * 1024   # 10 MB per file
_BACKUP_COUNT = 30                 # 30 rotated backups ≈ 30 days at 10 MB/day


# ─────────────────────────────────────────────────────────────────────────────
# Public API — setup
# ─────────────────────────────────────────────────────────────────────────────

def setup_logging(
    log_dir:    str          = "logs",
    level:      int          = logging.INFO,
    session_id: Optional[str] = None,
) -> None:
    """
    Initialise all four rotating log files and the Rich console handler.

    Call **once** at startup before any loggers are acquired.  Subsequent calls
    are idempotent (second call is a no-op unless ``force=True``).

    Parameters
    ----------
    log_dir    : str   Directory for log files (created if missing).
    level      : int   Minimum log level (default ``logging.INFO``).
    session_id : str   Injected into every record under ``session_id``.
    """
    global _SETUP_DONE, _LOG_DIR
    _LOG_DIR = Path(log_dir)
    _LOG_DIR.mkdir(parents=True, exist_ok=True)

    if session_id:
        _ctx.session_id = session_id

    _SETUP_DONE = True


def configure_root_logging(level: int = logging.INFO) -> None:
    """
    Attach console + main.log handlers to the ROOT logger.

    Module-level loggers created with plain ``logging.getLogger(__name__)``
    (broker.order_executor, data.market_data, …) propagate to the root logger;
    without this call their records are silently dropped.  Loggers built by
    :func:`get_logger` set ``propagate=False`` so no duplicates occur.

    Idempotent — safe to call more than once.
    """
    root = logging.getLogger()
    if getattr(root, "_regime_trader_root_configured", False):
        return

    root.setLevel(level)

    fh = _make_file_handler(_effective_log_dir() / _MAIN_LOG, level)
    fh.addFilter(_ContextFilter())
    root.addHandler(fh)

    ch = _make_console_handler(level)
    ch.addFilter(_ContextFilter())
    root.addHandler(ch)

    # Reduce noise from third-party libraries
    for noisy in ("urllib3", "websocket", "websockets", "alpaca", "hpack", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    root._regime_trader_root_configured = True  # type: ignore[attr-defined]


# ─────────────────────────────────────────────────────────────────────────────
# Public API — logger factories
# ─────────────────────────────────────────────────────────────────────────────

def get_logger(
    name:       str,
    log_dir:    Optional[str] = None,
    level:      int           = logging.INFO,
    session_id: Optional[str] = None,
) -> logging.Logger:
    """
    Return a logger for ``name`` writing to ``main.log`` + console.

    Parameters
    ----------
    name       : Logger name (e.g. ``"hmm_engine"``, ``"main"``).
    log_dir    : Override the module-level log directory for this logger.
    level      : Minimum log level.
    session_id : Stored in thread-local context.

    Returns
    -------
    logging.Logger
    """
    cache_key = f"general:{name}"
    if cache_key in _LOGGER_REGISTRY:
        return _LOGGER_REGISTRY[cache_key]

    if session_id:
        _ctx.session_id = session_id

    ld = Path(log_dir) if log_dir else _effective_log_dir()
    log = _build_logger(name, ld, level, extra_file=_MAIN_LOG)
    _LOGGER_REGISTRY[cache_key] = log
    return log


def get_trade_logger() -> logging.Logger:
    """
    Logger for order / fill events.

    Writes to ``trades.log`` **and** ``main.log``.
    """
    return _get_specialized_logger("trades", _TRADES_LOG)


def get_alert_logger() -> logging.Logger:
    """
    Logger for alert dispatch events.

    Writes to ``alerts.log`` **and** ``main.log``.
    """
    return _get_specialized_logger("alerts", _ALERTS_LOG)


def get_regime_logger() -> logging.Logger:
    """
    Logger for regime-change events.

    Writes to ``regime.log`` **and** ``main.log``.
    """
    return _get_specialized_logger("regime", _REGIME_LOG)


# ─────────────────────────────────────────────────────────────────────────────
# Public API — context management
# ─────────────────────────────────────────────────────────────────────────────

def set_trading_context(
    regime:      Optional[str]             = None,
    probability: Optional[float]           = None,
    equity:      Optional[float]           = None,
    daily_pnl:   Optional[float]           = None,
    positions:   Optional[dict[str, float]] = None,
) -> None:
    """
    Update trading-context fields injected into every subsequent log record
    on this thread.  Pass only the fields you want to update; others are
    preserved.

    Parameters
    ----------
    regime      : HMM regime label, e.g. ``"LOW"``, ``"MID"``, ``"HIGH"``.
    probability : Posterior probability of the current regime (0–1).
    equity      : Current portfolio NAV in USD.
    daily_pnl   : Today's realised + unrealised P&L in USD.
    positions   : symbol → weight fraction (or notional) for log record.
    """
    if regime      is not None: _ctx.regime      = regime
    if probability is not None: _ctx.probability = probability
    if equity      is not None: _ctx.equity      = equity
    if daily_pnl   is not None: _ctx.daily_pnl   = daily_pnl
    if positions   is not None: _ctx.positions   = positions


def set_session_context(session_id: str, regime: Optional[str] = None) -> None:
    """
    Backward-compatible alias used by ``main.py``.

    Sets ``session_id`` in thread-local context and optionally ``regime``.
    """
    _ctx.session_id = session_id
    if regime is not None:
        _ctx.regime = regime


# ─────────────────────────────────────────────────────────────────────────────
# Internal — formatter and filter
# ─────────────────────────────────────────────────────────────────────────────

# Standard LogRecord fields we don't want to re-emit in the "extras" blob
_SKIP_FIELDS = frozenset({
    "name", "msg", "args", "created", "filename", "funcName", "levelname",
    "levelno", "lineno", "module", "msecs", "pathname", "process",
    "processName", "relativeCreated", "stack_info", "thread", "threadName",
    "exc_info", "exc_text", "message",
    # context fields handled explicitly
    "session_id", "regime", "probability", "equity", "daily_pnl", "positions",
})


class _JsonFormatter(logging.Formatter):
    """
    Formats every log record as a single-line JSON object with trading context.

    JSON schema (per record)
    ------------------------
    timestamp     ISO-8601 UTC string
    level         "INFO" | "WARNING" | "ERROR" | "CRITICAL" | "DEBUG"
    logger        Logger name
    message       Formatted log message
    session_id    str | null
    regime        str | null   e.g. "LOW", "MID", "HIGH"
    probability   float | null
    equity        float | null
    daily_pnl     float | null
    positions     dict | null  symbol → weight
    *extras       Any extra fields passed via logger.info("…", extra={…})
    exception     str | null   Formatted traceback if present
    """

    def format(self, record: logging.LogRecord) -> str:  # type: ignore[override]
        import datetime as _dt
        record.message = record.getMessage()

        # Use datetime.strftime so %f (microseconds) works on all platforms
        ts = utcfromtimestamp(record.created).strftime(
            "%Y-%m-%dT%H:%M:%S.%f"
        ) + "+00:00"

        obj: dict[str, Any] = {
            "timestamp":   ts,
            "level":       record.levelname,
            "logger":      record.name,
            "message":     record.message,
            # Trading context (injected by _ContextFilter)
            "session_id":  getattr(record, "session_id",  None),
            "regime":      getattr(record, "regime",      None),
            "probability": getattr(record, "probability", None),
            "equity":      getattr(record, "equity",      None),
            "daily_pnl":   getattr(record, "daily_pnl",   None),
            "positions":   getattr(record, "positions",   None),
        }

        # Traceback
        if record.exc_info:
            obj["exception"] = self.formatException(record.exc_info)

        # Caller-supplied extras
        for key, val in record.__dict__.items():
            if key not in _SKIP_FIELDS and not key.startswith("_"):
                try:
                    json.dumps(val)
                    obj[key] = val
                except (TypeError, ValueError):
                    obj[key] = str(val)

        return json.dumps(obj, ensure_ascii=False)


class _ContextFilter(logging.Filter):
    """
    Injects trading-context fields from thread-local storage into every record.
    Fields present: session_id, regime, probability, equity, daily_pnl, positions.
    """

    def filter(self, record: logging.LogRecord) -> bool:  # type: ignore[override]
        record.session_id  = getattr(_ctx, "session_id",  None)   # type: ignore[attr-defined]
        record.regime      = getattr(_ctx, "regime",      None)    # type: ignore[attr-defined]
        record.probability = getattr(_ctx, "probability", None)    # type: ignore[attr-defined]
        record.equity      = getattr(_ctx, "equity",      None)    # type: ignore[attr-defined]
        record.daily_pnl   = getattr(_ctx, "daily_pnl",   None)    # type: ignore[attr-defined]
        record.positions   = getattr(_ctx, "positions",   None)    # type: ignore[attr-defined]
        return True


class _RichConsoleHandler(logging.Handler):
    """
    Colour-coded console output via Rich.

    Falls back silently if Rich is not installed.
    """

    _LEVEL_STYLE: dict[str, str] = {
        "DEBUG":    "dim white",
        "INFO":     "bright_white",
        "WARNING":  "bold yellow",
        "ERROR":    "bold red",
        "CRITICAL": "bold magenta on dark_red",
    }

    _REGIME_STYLE: dict[str, str] = {
        "LOW":  "green",
        "MID":  "yellow",
        "HIGH": "red",
    }

    def __init__(self, level: int = logging.INFO) -> None:
        super().__init__(level)
        from rich.console import Console
        # stdout is reconfigured to UTF-8 in main() — safe to use Console directly
        self._console = Console(stderr=False, highlight=False, safe_box=True)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            import datetime as _dt
            msg         = record.getMessage()
            style       = self._LEVEL_STYLE.get(record.levelname, "white")
            # Use datetime directly — logging.Handler has no formatTime()
            ts          = utcfromtimestamp(record.created).strftime("%H:%M:%S")
            level_tag   = f"[{style}]{record.levelname:<8}[/{style}]"
            name_tag    = f"[dim cyan]{record.name}[/dim cyan]"

            # Append regime tag if available
            regime      = getattr(record, "regime", None)
            regime_tag  = ""
            if regime:
                rs = self._REGIME_STYLE.get(str(regime).upper(), "dim")
                regime_tag = f" [{rs}][{regime}][/{rs}]"

            self._console.print(
                f"[dim]{ts}[/dim] {level_tag} {name_tag}{regime_tag}  {msg}",
                markup=True,
                highlight=False,
            )
        except Exception:
            self.handleError(record)


# ─────────────────────────────────────────────────────────────────────────────
# Internal — builder helpers
# ─────────────────────────────────────────────────────────────────────────────

def _effective_log_dir() -> Path:
    """Return the configured log directory, creating it if needed."""
    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    return _LOG_DIR


class _SafeRotatingFileHandler(logging.handlers.RotatingFileHandler):
    """
    RotatingFileHandler that degrades gracefully on Windows.

    If the rollover rename fails (the log file is held open by another
    process — tail, editor, antivirus — or by another handler), the
    rotation is skipped, logging continues appending to the current file,
    and further rollover attempts are suppressed for 60 s instead of
    spamming '--- Logging error ---' tracebacks on every record.
    """

    _retry_after: float = 0.0

    def shouldRollover(self, record: logging.LogRecord) -> bool:  # type: ignore[override]
        if time.monotonic() < self._retry_after:
            return False
        return bool(super().shouldRollover(record))

    def doRollover(self) -> None:  # type: ignore[override]
        try:
            super().doRollover()
        except OSError:
            # Rotation failed — back off and keep writing to the same file.
            self._retry_after = time.monotonic() + 60.0
            if self.stream is None or getattr(self.stream, "closed", False):
                try:
                    self.stream = self._open()
                except OSError:
                    pass


def _make_file_handler(log_path: Path, level: int = logging.DEBUG) -> logging.Handler:
    """
    Return THE rotating JSON handler for ``log_path`` (shared, cached).

    A single handler instance per file keeps exactly one OS handle open,
    which is what allows rollover renames to succeed on Windows.
    """
    key = str(log_path.resolve()) if log_path.parent.exists() else str(log_path)
    cached = _FILE_HANDLER_REGISTRY.get(key)
    if cached is not None:
        # Widen the handler level if a caller needs more verbosity
        if level < cached.level:
            cached.setLevel(level)
        return cached

    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = _SafeRotatingFileHandler(
            log_path,
            maxBytes    = _MAX_BYTES,
            backupCount = _BACKUP_COUNT,
            encoding    = "utf-8",
        )
        fh.setFormatter(_JsonFormatter())
        fh.setLevel(level)
        _FILE_HANDLER_REGISTRY[str(log_path.resolve())] = fh
        return fh
    except OSError as exc:
        logging.getLogger(__name__).warning(
            "Could not create log file %s: %s", log_path, exc
        )
        # Return a NullHandler so the code path still works
        return logging.NullHandler()


def _make_console_handler(level: int = logging.INFO) -> logging.Handler:
    """Create a Rich or plain console handler."""
    global _RICH_AVAILABLE
    if _RICH_AVAILABLE is None:
        try:
            import rich  # noqa: F401
            _RICH_AVAILABLE = True
        except ImportError:
            _RICH_AVAILABLE = False

    if _RICH_AVAILABLE:
        try:
            return _RichConsoleHandler(level)
        except Exception:
            pass   # Rich failed at runtime — fall through to plain handler

    ch = logging.StreamHandler()
    ch.setFormatter(
        logging.Formatter(
            "%(asctime)s  %(levelname)-8s  %(name)-20s  %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    ch.setLevel(level)
    return ch


def _build_logger(
    name:       str,
    log_dir:    Path,
    level:      int,
    extra_file: Optional[str] = None,
) -> logging.Logger:
    """
    Build a logger with:
    - a rotating JSON handler for ``extra_file`` (usually main.log)
    - a console handler
    - the _ContextFilter on the logger itself
    """
    log = logging.getLogger(name)
    log.setLevel(level)
    log.propagate = False
    log.addFilter(_ContextFilter())

    # Main / shared log file
    if extra_file:
        log.addHandler(_make_file_handler(log_dir / extra_file, level))

    # Console
    log.addHandler(_make_console_handler(level))

    return log


def _get_specialized_logger(logger_name: str, file_name: str) -> logging.Logger:
    """
    Return a cached specialized logger that writes to its own file and main.log.
    """
    cache_key = f"special:{logger_name}"
    if cache_key in _LOGGER_REGISTRY:
        return _LOGGER_REGISTRY[cache_key]

    ld  = _effective_log_dir()
    log = logging.getLogger(logger_name)
    log.setLevel(logging.DEBUG)
    log.propagate = False
    log.addFilter(_ContextFilter())

    # Dedicated file (e.g. trades.log)
    log.addHandler(_make_file_handler(ld / file_name))
    # Also mirror to main.log
    log.addHandler(_make_file_handler(ld / _MAIN_LOG))
    # Console
    log.addHandler(_make_console_handler(logging.INFO))

    _LOGGER_REGISTRY[cache_key] = log
    return log
