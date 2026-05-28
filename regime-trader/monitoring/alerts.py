"""
monitoring/alerts.py
====================
Rate-limited multi-channel alert dispatcher for regime-trader.

Event types
-----------
REGIME_CHANGE       HMM detected a volatility-regime transition.
CIRCUIT_BREAKER     CircuitBreaker level escalated.
LARGE_PNL           Unusually large gain or loss (threshold configurable).
DATA_FEED_DOWN      Market-data stream stopped updating.
API_LOST            Alpaca REST / WebSocket connection dropped.
HMM_RETRAINED       Weekly HMM retrain completed (informational).
FLICKER_EXCEEDED    Regime-flicker rate above threshold.

Delivery channels
-----------------
1. Console  — always; colour-coded by AlertLevel via Rich (or plain stderr).
2. Log file — always; via ``monitoring.logger.get_alert_logger()``.
3. Email    — optional; SMTP credentials from env / credentials.yaml.
4. Webhook  — optional; Slack / Discord / custom HTTP via stdlib urllib.

Rate limiting
-------------
One dispatch per ``event_type`` per ``alert_rate_limit_minutes`` (default 15).
``force_dispatch()`` bypasses rate limiting (for HALT / CRITICAL events).
"""

from __future__ import annotations

import email.mime.multipart
import email.mime.text
import json
import logging
import os
import smtplib
import ssl
import threading
import urllib.error
import urllib.request
import datetime
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Optional

logger = logging.getLogger(__name__)

_RICH_AVAILABLE: bool | None = None


def _check_rich() -> bool:
    global _RICH_AVAILABLE
    if _RICH_AVAILABLE is None:
        try:
            import rich  # noqa: F401
            _RICH_AVAILABLE = True
        except ImportError:
            _RICH_AVAILABLE = False
    return _RICH_AVAILABLE  # type: ignore[return-value]


# ─────────────────────────────────────────────────────────────────────────────
# Public types
# ─────────────────────────────────────────────────────────────────────────────

class EventType(str, Enum):
    """Named event types for regime-trader alerts."""
    REGIME_CHANGE    = "REGIME_CHANGE"
    CIRCUIT_BREAKER  = "CIRCUIT_BREAKER"
    LARGE_PNL        = "LARGE_PNL"
    DATA_FEED_DOWN   = "DATA_FEED_DOWN"
    API_LOST         = "API_LOST"
    HMM_RETRAINED    = "HMM_RETRAINED"
    FLICKER_EXCEEDED = "FLICKER_EXCEEDED"


class AlertLevel(Enum):
    INFO     = auto()
    WARNING  = auto()
    CRITICAL = auto()


@dataclass
class Alert:
    """A single alert event."""

    event_type: str            # EventType value or arbitrary string
    level:      AlertLevel
    message:    str
    details:    dict           = field(default_factory=dict)
    timestamp:  datetime.datetime = field(default_factory=datetime.datetime.utcnow)


# ─────────────────────────────────────────────────────────────────────────────
# Dispatcher
# ─────────────────────────────────────────────────────────────────────────────

class AlertDispatcher:
    """
    Rate-limited multi-channel alert dispatcher.

    Parameters
    ----------
    config           : dict   Full settings dict (uses ``monitoring`` section).
    credentials_path : str, optional
        Path to ``credentials.yaml``; if not provided, falls back to
        environment variables for SMTP / webhook config.
    on_alert         : callable, optional
        Extra callback invoked synchronously for every dispatched alert.
        Signature: ``(alert: Alert) → None``.
    """

    # ── LARGE_PNL thresholds (% of NAV) ──────────────────────────────────────
    LARGE_GAIN_THRESHOLD  = 0.03   # +3% triggers INFO
    LARGE_LOSS_THRESHOLD  = 0.02   # −2% triggers WARNING
    CRITICAL_LOSS_THRESHOLD = 0.05  # −5% triggers CRITICAL

    # ── Flicker threshold ─────────────────────────────────────────────────────
    FLICKER_WARN_RATIO = 0.15     # 15% of window

    def __init__(
        self,
        config:           dict,
        credentials_path: Optional[str]                = None,
        on_alert:         Optional[Callable[[Alert], None]] = None,
    ) -> None:
        self.config            = config
        self._credentials_path = credentials_path
        self._on_alert         = on_alert

        self._last_sent: dict[str, datetime.datetime] = {}
        self._alert_history: list[Alert]              = []
        self._lock                                    = threading.Lock()
        self._creds: Optional[dict]                   = None

        mon_cfg = config.get("monitoring", {})
        self._rate_limit_minutes: float = float(
            mon_cfg.get("alert_rate_limit_minutes", 15)
        )

        # Optional alert-log file (writes via monitoring.logger if available)
        self._file_logger: Optional[logging.Logger] = None
        try:
            from monitoring.logger import get_alert_logger
            self._file_logger = get_alert_logger()
        except Exception:
            self._file_logger = logging.getLogger("alerts")

    # ─── Primary dispatch API ─────────────────────────────────────────────────

    def dispatch(self, alert: Alert) -> bool:
        """
        Attempt to send ``alert`` through all configured channels, subject
        to rate limiting.

        Returns
        -------
        bool   ``True`` if dispatched; ``False`` if suppressed by rate limiting.
        """
        key = str(alert.event_type)
        with self._lock:
            self._alert_history.append(alert)
            if self._is_rate_limited(key):
                logger.debug("Alert rate-limited: %s", key)
                return False
            self._last_sent[key] = alert.timestamp

        self._send_all(alert)
        return True

    def force_dispatch(self, alert: Alert) -> None:
        """
        Send ``alert`` bypassing all rate-limit checks.

        Use for CRITICAL / HALT events that must always reach the operator.
        """
        key = str(alert.event_type)
        with self._lock:
            self._alert_history.append(alert)
            self._last_sent[key] = alert.timestamp

        self._send_all(alert)

    @property
    def history(self) -> list[Alert]:
        """All alerts recorded this session (including rate-limited ones)."""
        with self._lock:
            return self._alert_history.copy()

    # ─── Convenience trigger methods ──────────────────────────────────────────

    def trigger_regime_change(
        self,
        old_regime:  str,
        new_regime:  str,
        probability: float = 0.0,
        stability_bars: int = 0,
    ) -> bool:
        """Trigger a REGIME_CHANGE alert."""
        level = (
            AlertLevel.WARNING
            if new_regime.upper() in ("HIGH", "BEAR")
            else AlertLevel.INFO
        )
        return self.dispatch(Alert(
            event_type = EventType.REGIME_CHANGE,
            level      = level,
            message    = (
                f"Regime changed: {old_regime} -> {new_regime} "
                f"(p={probability:.1%}, stability={stability_bars} bars)"
            ),
            details    = {
                "old_regime":     old_regime,
                "new_regime":     new_regime,
                "probability":    f"{probability:.1%}",
                "stability_bars": stability_bars,
            },
        ))

    def trigger_circuit_breaker(
        self,
        level:  str,
        reason: str = "",
        equity: float = 0.0,
    ) -> bool:
        """Trigger a CIRCUIT_BREAKER alert (always WARNING or CRITICAL)."""
        al = (
            AlertLevel.CRITICAL
            if "HALT" in level.upper()
            else AlertLevel.WARNING
        )
        alert = Alert(
            event_type = EventType.CIRCUIT_BREAKER,
            level      = al,
            message    = f"Circuit breaker {level}: {reason}" if reason else f"Circuit breaker: {level}",
            details    = {"level": level, "reason": reason, "equity": f"${equity:,.2f}"},
        )
        if al == AlertLevel.CRITICAL:
            self.force_dispatch(alert)
            return True
        return self.dispatch(alert)

    def trigger_large_pnl(
        self,
        pnl_pct: float,
        equity:  float = 0.0,
        pnl_usd: float = 0.0,
    ) -> bool:
        """
        Trigger a LARGE_PNL alert.

        ``pnl_pct`` is signed: positive = gain, negative = loss.
        """
        if pnl_pct < -self.CRITICAL_LOSS_THRESHOLD:
            level   = AlertLevel.CRITICAL
            label   = "Critical loss"
        elif pnl_pct < -self.LARGE_LOSS_THRESHOLD:
            level   = AlertLevel.WARNING
            label   = "Large loss"
        elif pnl_pct > self.LARGE_GAIN_THRESHOLD:
            level   = AlertLevel.INFO
            label   = "Large gain"
        else:
            return False   # threshold not met

        sign = "+" if pnl_pct >= 0 else ""
        alert = Alert(
            event_type = EventType.LARGE_PNL,
            level      = level,
            message    = f"{label}: {sign}{pnl_pct:.2%}  NAV=${equity:,.0f}",
            details    = {
                "pnl_pct": f"{sign}{pnl_pct:.2%}",
                "pnl_usd": f"{sign}${pnl_usd:,.2f}",
                "equity":  f"${equity:,.2f}",
            },
        )
        if level == AlertLevel.CRITICAL:
            self.force_dispatch(alert)
            return True
        return self.dispatch(alert)

    def trigger_data_feed_down(
        self,
        last_bar_time: Optional[str] = None,
        symbol:        Optional[str] = None,
    ) -> bool:
        """Trigger a DATA_FEED_DOWN alert."""
        details = {}
        if last_bar_time:
            details["last_bar"] = last_bar_time
        if symbol:
            details["symbol"] = symbol
        return self.dispatch(Alert(
            event_type = EventType.DATA_FEED_DOWN,
            level      = AlertLevel.CRITICAL,
            message    = (
                f"Market data feed down - last bar: {last_bar_time or 'unknown'}"
                + (f" ({symbol})" if symbol else "")
            ),
            details    = details,
        ))

    def trigger_api_lost(
        self,
        error: Optional[str] = None,
        retry_count: int = 0,
    ) -> bool:
        """Trigger an API_LOST alert."""
        return self.dispatch(Alert(
            event_type = EventType.API_LOST,
            level      = AlertLevel.CRITICAL,
            message    = (
                f"Alpaca API connection lost"
                + (f" (retries={retry_count})" if retry_count else "")
                + (f": {error}" if error else "")
            ),
            details    = {
                "error":       error or "",
                "retry_count": retry_count,
            },
        ))

    def trigger_hmm_retrained(
        self,
        n_states:    Optional[int]   = None,
        log_likelihood: Optional[float] = None,
        duration_secs: Optional[float] = None,
    ) -> bool:
        """Trigger an HMM_RETRAINED informational alert."""
        details: dict = {}
        if n_states         is not None: details["n_states"]      = n_states
        if log_likelihood   is not None: details["log_likelihood"] = f"{log_likelihood:.2f}"
        if duration_secs    is not None: details["duration"]       = f"{duration_secs:.1f}s"

        return self.dispatch(Alert(
            event_type = EventType.HMM_RETRAINED,
            level      = AlertLevel.INFO,
            message    = (
                "HMM retrained"
                + (f" - {n_states} states" if n_states is not None else "")
                + (f" - LL={log_likelihood:.2f}" if log_likelihood is not None else "")
            ),
            details    = details,
        ))

    def trigger_flicker_exceeded(
        self,
        flicker_count:  int,
        flicker_window: int,
        threshold_pct:  float = 15.0,
    ) -> bool:
        """Trigger a FLICKER_EXCEEDED alert."""
        rate_pct = (flicker_count / max(flicker_window, 1)) * 100.0
        return self.dispatch(Alert(
            event_type = EventType.FLICKER_EXCEEDED,
            level      = AlertLevel.WARNING,
            message    = (
                f"Regime flicker rate {rate_pct:.1f}% "
                f"({flicker_count}/{flicker_window}) "
                f"exceeds threshold {threshold_pct:.0f}% - entering uncertainty mode"
            ),
            details    = {
                "flicker_count":  flicker_count,
                "flicker_window": flicker_window,
                "rate_pct":       f"{rate_pct:.1f}%",
                "threshold_pct":  f"{threshold_pct:.0f}%",
            },
        ))

    # ─── Channel implementations ──────────────────────────────────────────────

    def _send_all(self, alert: Alert) -> None:
        """Send through all configured and available channels."""
        # 1. Console
        self._send_console(alert)

        # 2. Log file
        self._send_log(alert)

        # 3. Extra callback (e.g. dashboard.log_error)
        if self._on_alert:
            try:
                self._on_alert(alert)
            except Exception as exc:
                logger.debug("on_alert callback failed: %s", exc)

        # 4. Email + webhook (optional; errors are logged and swallowed)
        creds = self._load_credentials()
        if creds.get("smtp_host"):
            try:
                self._send_email(alert)
            except Exception as exc:
                logger.warning("Alert email failed: %s", exc)
        if creds.get("webhook_url"):
            try:
                self._send_webhook(alert)
            except Exception as exc:
                logger.warning("Alert webhook failed: %s", exc)

    def _send_console(self, alert: Alert) -> None:
        """Write a colour-coded alert line to the terminal."""
        _LEVEL_STYLE = {
            AlertLevel.INFO:     ("bright_white", "ℹ"),
            AlertLevel.WARNING:  ("bold yellow",  "⚠"),
            AlertLevel.CRITICAL: ("bold red",      "🚨"),
        }
        _LEVEL_LOG = {
            AlertLevel.INFO:     logging.INFO,
            AlertLevel.WARNING:  logging.WARNING,
            AlertLevel.CRITICAL: logging.ERROR,
        }

        if _check_rich():
            try:
                from rich.console import Console
                style, icon = _LEVEL_STYLE.get(alert.level, ("white", "•"))
                Console().print(
                    f"  [{style}]{icon} [{alert.event_type}][/{style}]  "
                    f"{alert.message}",
                    markup=True,
                    highlight=False,
                )
                return
            except Exception:
                pass

        # Plain fallback
        log_level = _LEVEL_LOG.get(alert.level, logging.WARNING)
        logger.log(log_level, "[%s] %s", alert.event_type, alert.message)

    def _send_log(self, alert: Alert) -> None:
        """Write structured log entry to the alerts log file."""
        if self._file_logger is None:
            return
        _LEVEL_MAP = {
            AlertLevel.INFO:     logging.INFO,
            AlertLevel.WARNING:  logging.WARNING,
            AlertLevel.CRITICAL: logging.CRITICAL,
        }
        self._file_logger.log(
            _LEVEL_MAP.get(alert.level, logging.WARNING),
            alert.message,
            extra={
                "event_type": alert.event_type,
                "level_name": alert.level.name,
                "details":    alert.details,
            },
        )

    def _send_email(self, alert: Alert) -> None:
        """Send an HTML email via SMTP."""
        creds     = self._load_credentials()
        smtp_host = creds.get("smtp_host", "")
        smtp_port = int(creds.get("smtp_port", 587))
        smtp_user = creds.get("smtp_user", "")
        smtp_pass = creds.get("smtp_password", "")
        from_addr = creds.get("smtp_from", smtp_user)
        to_addr   = creds.get("alert_email", "")

        if not smtp_host or not to_addr:
            raise RuntimeError("SMTP not configured (smtp_host / alert_email missing).")

        subject = f"[regime-trader] {alert.level.name}: {alert.event_type}"
        body    = self._build_email_body(alert)

        msg = email.mime.multipart.MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"]    = from_addr
        msg["To"]      = to_addr
        msg.attach(email.mime.text.MIMEText(body, "html", "utf-8"))

        ctx = ssl.create_default_context()
        with smtplib.SMTP(smtp_host, smtp_port, timeout=10) as srv:
            srv.ehlo()
            srv.starttls(context=ctx)
            if smtp_user:
                srv.login(smtp_user, smtp_pass)
            srv.sendmail(from_addr, to_addr, msg.as_string())

        logger.info("Alert email sent: %s → %s", alert.event_type, to_addr)

    def _send_webhook(self, alert: Alert) -> None:
        """POST a Slack/Discord-compatible JSON payload to the webhook URL."""
        creds = self._load_credentials()
        url   = creds.get("webhook_url", "")
        if not url:
            return

        _COLOUR = {
            AlertLevel.INFO:     "#36a64f",
            AlertLevel.WARNING:  "#ffcc00",
            AlertLevel.CRITICAL: "#cc0000",
        }

        payload = {
            "attachments": [{
                "color":  _COLOUR.get(alert.level, "#888888"),
                "title":  f"[{alert.level.name}] {alert.event_type}",
                "text":   alert.message,
                "ts":     int(alert.timestamp.timestamp()),
                "fields": [
                    {"title": k, "value": str(v), "short": True}
                    for k, v in alert.details.items()
                ],
            }]
        }

        data = json.dumps(payload).encode("utf-8")
        req  = urllib.request.Request(
            url, data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10):
            pass

        logger.debug("Webhook dispatch: %s", alert.event_type)

    # ─── Rate limiting ────────────────────────────────────────────────────────

    def _is_rate_limited(self, event_type_key: str) -> bool:
        """True if ``event_type_key`` was dispatched within the rate-limit window."""
        last = self._last_sent.get(event_type_key)
        if last is None:
            return False
        delta = datetime.datetime.utcnow() - last
        return delta.total_seconds() < self._rate_limit_minutes * 60

    # ─── Email body ───────────────────────────────────────────────────────────

    def _build_email_body(self, alert: Alert) -> str:
        """Render an HTML email body for ``alert``."""
        _LEVEL_COLOUR = {
            AlertLevel.INFO:     "#0070c0",
            AlertLevel.WARNING:  "#d68000",
            AlertLevel.CRITICAL: "#c00000",
        }
        colour = _LEVEL_COLOUR.get(alert.level, "#333333")
        ts_str = alert.timestamp.strftime("%Y-%m-%d %H:%M:%S UTC")

        rows = "".join(
            f"<tr><td style='padding:4px 8px'><b>{k}</b></td>"
            f"<td style='padding:4px 8px'>{v}</td></tr>"
            for k, v in alert.details.items()
        )
        table = (
            f"<table border='1' cellpadding='0' cellspacing='0' "
            f"style='border-collapse:collapse;margin-top:12px'>{rows}</table>"
            if rows else ""
        )

        return f"""<!DOCTYPE html>
<html>
<head><meta charset="utf-8"></head>
<body style="font-family:Arial,sans-serif;color:#333;padding:16px">
  <h2 style="color:{colour};margin-bottom:4px">
    [{alert.level.name}] {alert.event_type}
  </h2>
  <p style="color:#666;margin-top:0"><small>{ts_str}</small></p>
  <p style="font-size:1.05em">{alert.message}</p>
  {table}
  <hr style="border:none;border-top:1px solid #ddd;margin-top:20px">
  <p style="font-size:0.8em;color:#aaa">Sent by regime-trader</p>
</body>
</html>"""

    # ─── Credentials ──────────────────────────────────────────────────────────

    def _load_credentials(self) -> dict:
        """
        Load SMTP and webhook credentials.

        Priority: environment variables > credentials.yaml.
        Environment variables:
            RT_SMTP_HOST, RT_SMTP_PORT, RT_SMTP_USER, RT_SMTP_PASSWORD,
            RT_SMTP_FROM, RT_ALERT_EMAIL, RT_WEBHOOK_URL
        """
        if self._creds is not None:
            return self._creds

        creds: dict = {}

        # YAML file
        if self._credentials_path:
            try:
                import yaml  # type: ignore[import]
                with open(self._credentials_path, encoding="utf-8") as fh:
                    raw = yaml.safe_load(fh) or {}
                sec = raw.get("alerts", raw)
                for key in ("smtp_host", "smtp_port", "smtp_user", "smtp_password",
                            "smtp_from", "alert_email", "webhook_url"):
                    if key in sec:
                        creds[key] = sec[key]
            except Exception as exc:
                logger.debug("credentials.yaml load failed: %s", exc)

        # Environment variables always override file
        _ENV = {
            "smtp_host":     "RT_SMTP_HOST",
            "smtp_port":     "RT_SMTP_PORT",
            "smtp_user":     "RT_SMTP_USER",
            "smtp_password": "RT_SMTP_PASSWORD",
            "smtp_from":     "RT_SMTP_FROM",
            "alert_email":   "RT_ALERT_EMAIL",
            "webhook_url":   "RT_WEBHOOK_URL",
        }
        for key, env_var in _ENV.items():
            val = os.environ.get(env_var)
            if val:
                creds[key] = val

        self._creds = creds
        return creds
