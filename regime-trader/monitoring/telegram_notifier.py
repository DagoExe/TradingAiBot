"""
monitoring/telegram_notifier.py
================================
Telegram notification + command channel for regime-trader.

Reads TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID from the environment (.env).
If either variable is absent or python-telegram-bot is not installed, every
public method is a no-op and the bot starts normally with no crash.

Architecture
------------
A single daemon thread owns a new asyncio event loop and runs the
python-telegram-bot Application (long-polling).  Proactive sends from the
trading thread use asyncio.run_coroutine_threadsafe() into that loop.

Notifications (push)         Commands (pull)
──────────────────────────   ────────────────────────────────────────────────
notify_system_online         /dashboard  — interactive dashboard panel
notify_regime_change         /status     — NAV, regime, CB level, mode
notify_signal                /positions  — open positions with P&L per symbol
notify_order_executed        /regime     — current HMM state + last 5 changes
notify_trade_event   ← new   /risk       — drawdowns vs circuit-breaker limits
notify_circuit_breaker       /chart      — session equity curve
notify_daily_summary         /candles    — OHLC candles per symbol
notify_error                 /events     — recent trading-loop events
                             /pause /resume — suspend / re-enable signals
                             /help /ping — command list, liveness

Position alerts
---------------
``notify_trade_event`` renders the four lifecycle events emitted by
:class:`~broker.position_tracker.PositionTracker` — OPEN, ADD, REDUCE and
CLOSE — so every entry, scale-in, partial exit and exit (including broker-side
stop fills that the trading loop never sees) arrives on the phone with its
realised P&L and profit/loss framing.

Dashboard panel
---------------
``/dashboard`` replies with the web-dashboard URL plus an inline keyboard that
switches between the same views as the browser page — overview, positions,
regime, risk, equity chart, candles and events — editing the message in place.
The data comes from the files the trading loop writes (``state_snapshot.json``,
``state_bars.json``, ``logs/state_history.jsonl``), read through the helpers in
``monitoring.web_dashboard``, so the panel shows exactly what the web page
shows and works whether or not the web dashboard process is running.  This
module never imports FastAPI.

Charts are PNG when matplotlib is installed and unicode sparklines otherwise —
see :mod:`monitoring.telegram_charts`.

Security
--------
Only the configured TELEGRAM_CHAT_ID may run commands: /pause, /resume and the
state commands are refused for any other chat, so possession of the bot's
@username is not enough to touch the trading loop.
"""

from __future__ import annotations

from timeutils import utcnow

import asyncio
import datetime
import io
import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

_TG_AVAILABLE: Optional[bool] = None

# Telegram hard limits
_MAX_TEXT    = 4096
_MAX_CAPTION = 1024

# Dashboard panel views (callback data is "dash:<view>[:arg]")
_CB_PREFIX = "dash"
VIEW_OVERVIEW  = "overview"
VIEW_POSITIONS = "positions"
VIEW_REGIME    = "regime"
VIEW_RISK      = "risk"
VIEW_EVENTS    = "events"
VIEW_CHART     = "chart"
VIEW_CANDLES   = "candles"


def _telegram_available() -> bool:
    global _TG_AVAILABLE
    if _TG_AVAILABLE is None:
        try:
            import telegram  # noqa: F401
            _TG_AVAILABLE = True
        except ImportError:
            _TG_AVAILABLE = False
    return bool(_TG_AVAILABLE)


# ── Formatting helpers ────────────────────────────────────────────────────────

def _esc(text: Any) -> str:
    """Escape HTML special characters for Telegram HTML parse mode."""
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _ts_utc() -> str:
    return utcnow().strftime("%Y-%m-%d %H:%M UTC")


def _ts_short() -> str:
    return utcnow().strftime("%H:%M:%S UTC")


def _f(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if out == out and out not in (float("inf"), float("-inf")) else default


def _money(value: float, signed: bool = False) -> str:
    sign = "+" if (signed and value >= 0) else ("-" if value < 0 else "")
    return f"{sign}${abs(value):,.2f}"


def _pct(value: float, signed: bool = True) -> str:
    sign = "+" if (signed and value >= 0) else ("-" if value < 0 else "")
    return f"{sign}{abs(value):.2%}"


def _pnl_icon(value: float) -> str:
    return "🟢" if value >= 0 else "🔴"


def _duration(seconds: Optional[float]) -> str:
    """``2d 4h`` / ``3h 12m`` / ``45s`` — empty string when unknown."""
    if seconds is None:
        return ""
    secs = int(max(0.0, _f(seconds)))
    days, rem   = divmod(secs, 86400)
    hours, rem  = divmod(rem, 3600)
    minutes, sec = divmod(rem, 60)
    if days:
        return f"{days}d {hours}h"
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {sec}s"
    return f"{sec}s"


def _regime_icon(regime: str) -> str:
    up = str(regime).upper()
    if any(k in up for k in ("HIGH", "BEAR", "CRASH", "STRESS")):
        return "🔴"
    if any(k in up for k in ("LOW", "BULL", "CALM")):
        return "🟢"
    return "🟡"


def _clip(text: str, limit: int = _MAX_TEXT) -> str:
    """Trim to Telegram's length limit without splitting an HTML entity."""
    if len(text) <= limit:
        return text
    cut = text[: limit - 1]
    # Never end inside "&amp;" / "<b" — drop back to the last safe boundary
    for marker in ("&", "<"):
        idx = cut.rfind(marker)
        if idx > limit - 12:
            cut = cut[:idx]
    return cut + "…"


# ═══════════════════════════════════════════════════════════════════════════════
# Panel renderers  (pure functions of the /api/state payload — unit-testable)
# ═══════════════════════════════════════════════════════════════════════════════

def render_overview(payload: Dict[str, Any], history: Optional[dict] = None) -> str:
    """Headline view: mode, NAV, P&L, exposure, regime, circuit breaker."""
    if not payload.get("available"):
        return (
            "🖥 <b>Dashboard</b>\n\n"
            f"⚠️ {_esc(payload.get('message', 'State snapshot unavailable.'))}"
        )

    port   = payload.get("portfolio", {}) or {}
    regime = payload.get("regime",    {}) or {}
    risk   = payload.get("risk",      {}) or {}
    trade  = payload.get("trading",   {}) or {}

    pnl     = _f(port.get("pnl_today"))
    nav     = _f(port.get("nav"))
    icon    = _pnl_icon(pnl)
    paused  = "\n⏸ <i>Signal generation is PAUSED</i>" if trade.get("signals_paused") else ""
    stale   = "\n⚠️ <i>Snapshot is stale — the trading loop may be down.</i>" if payload.get("stale") else ""

    spark = ""
    if history:
        from monitoring.telegram_charts import equity_series, sparkline
        values = equity_series(history.get("points", []))
        if len(values) >= 2:
            spark = f"\n<pre>{sparkline(values, width=36)}</pre>"

    return (
        f"🖥 <b>Dashboard — Overview</b>{paused}{stale}\n\n"
        f"<pre>"
        f"{'Mode':<16} {_esc(payload.get('mode', '?')):>12}\n"
        f"{'NAV':<16} ${nav:>12,.2f}\n"
        f"{'P&L Today':<16} {_money(pnl, signed=True):>13}\n"
        f"{'P&L %':<16} {_pct(_f(port.get('pnl_pct'))):>13}\n"
        f"{'Cash':<16} ${_f(port.get('cash')):>12,.2f}\n"
        f"{'Exposure':<16} {_f(port.get('exposure_pct')):>12.1%}\n"
        f"{'Leverage':<16} {_f(port.get('leverage')):>11.2f}x\n"
        f"{'Positions':<16} {len(payload.get('positions', []) or []):>12}\n"
        f"{'Regime':<16} {_esc(regime.get('name', 'UNKNOWN')):>12}\n"
        f"{'Regime prob':<16} {_f(regime.get('probability')):>12.1%}\n"
        f"{'CB Level':<16} {_esc(risk.get('cb_level', 'NONE')):>12}\n"
        f"{'Trades Today':<16} "
        f"{str(_i(trade.get('daily_trades'))) + '/' + str(_i(trade.get('max_daily_trades'), 20)):>12}\n"
        f"</pre>{spark}\n"
        f"{icon} <i>{_age_line(payload)}</i>"
    )


def render_positions(payload: Dict[str, Any]) -> str:
    """Per-symbol table: qty, entry, price, unrealised P&L, stop, weight."""
    if not payload.get("available"):
        return "📂 <b>Positions</b>\n\n⚠️ <i>State snapshot unavailable.</i>"

    rows = payload.get("positions", []) or []
    if not rows:
        return (
            "📭 <b>No open positions.</b>\n\n"
            f"<i>{_age_line(payload)}</i>"
        )

    nav   = _f((payload.get("portfolio", {}) or {}).get("nav"))
    total = sum(_f(p.get("unrealised_pl")) for p in rows)
    blocks: List[str] = []
    for pos in rows[:20]:
        unpl = _f(pos.get("unrealised_pl"))
        stop = pos.get("stop_price")
        stop_line = (
            f"  stop {_money(_f(stop))}" if stop not in (None, 0)
            else "  stop —"
        )
        blocks.append(
            f"{_pnl_icon(unpl)} <b>{_esc(pos.get('symbol', '?'))}</b>  "
            f"<b>{_money(unpl, signed=True)}</b> ({_pct(_f(pos.get('unrealised_pl_pct')))})\n"
            f"<pre>"
            f"qty {_f(pos.get('qty')):>10.4f}   entry {_f(pos.get('avg_entry_price')):>10,.2f}\n"
            f"now {_f(pos.get('current_price')):>10,.2f}   value {_f(pos.get('market_value')):>10,.2f}\n"
            f"{stop_line:<20} weight {_f(pos.get('weight_pct')):>7.1%}\n"
            f"regime {_esc(pos.get('regime_at_entry', '?')):<14} bars {_i(pos.get('holding_bars')):>8}\n"
            f"</pre>"
        )

    more = f"\n<i>+{len(rows) - 20} more</i>" if len(rows) > 20 else ""
    exposure = (
        f"{sum(_f(p.get('market_value')) for p in rows) / nav:.1%}" if nav > 1 else "—"
    )
    return _clip(
        f"📂 <b>Open Positions ({len(rows)})</b>  ·  exposure {exposure}\n\n"
        + "\n".join(blocks)
        + more
        + f"\n{_pnl_icon(total)} <b>Unrealised total:</b> {_money(total, signed=True)}\n"
        + f"<i>{_age_line(payload)}</i>"
    )


def render_regime(payload: Dict[str, Any]) -> str:
    """HMM state, confidence, stability and the last transitions."""
    if not payload.get("available"):
        return "🧠 <b>Regime</b>\n\n⚠️ <i>State snapshot unavailable.</i>"

    regime = payload.get("regime", {}) or {}
    name   = str(regime.get("name", "UNKNOWN"))
    hist   = list(regime.get("history", []) or [])[-6:]

    hist_block = ""
    if hist:
        rows = "\n".join(
            f"{str(h.get('timestamp', ''))[:16]}  →  "
            f"{_esc(h.get('regime', '?'))} (p={_f(h.get('prob')):.0%})"
            for h in reversed(hist)
        )
        hist_block = f"\n<b>Last transitions:</b>\n<pre>{rows}</pre>"

    return (
        f"🧠 <b>HMM Regime</b>\n\n"
        f"{_regime_icon(name)} <b>{_esc(name)}</b> — probability {_f(regime.get('probability')):.1%}\n\n"
        f"<pre>"
        f"{'Stability bars':<18} {_i(regime.get('stability_bars')):>6}\n"
        f"{'Flickers':<18} "
        f"{str(_i(regime.get('flicker_count'))) + '/' + str(_i(regime.get('flicker_window'), 20)):>6}\n"
        f"{'Bars processed':<18} {_i((payload.get('trading', {}) or {}).get('bar_count')):>6}\n"
        f"</pre>{hist_block}\n"
        f"<i>{_age_line(payload)}</i>"
    )


def render_risk(payload: Dict[str, Any]) -> str:
    """Drawdowns against the circuit-breaker limits, as usage bars."""
    if not payload.get("available"):
        return "🛡 <b>Risk</b>\n\n⚠️ <i>State snapshot unavailable.</i>"

    from monitoring.telegram_charts import progress_bar

    risk  = payload.get("risk",    {}) or {}
    port  = payload.get("portfolio", {}) or {}
    trade = payload.get("trading", {}) or {}
    level = str(risk.get("cb_level", "NONE"))
    icon  = "🟢" if level.upper() in ("NONE", "NORMAL") else "🚨"

    lines = []
    for label, cur_key, lim_key in (
        ("Daily",  "daily_dd_pct",  "daily_dd_limit_pct"),
        ("Weekly", "weekly_dd_pct", "weekly_dd_limit_pct"),
        ("Peak",   "peak_dd_pct",   "peak_dd_limit_pct"),
    ):
        current = abs(_f(risk.get(cur_key)))
        limit   = abs(_f(risk.get(lim_key))) or 1.0
        usage   = current / limit
        lines.append(
            f"{label:<7} {current:>6.2%} /{limit:>7.2%}  {progress_bar(usage)} {usage:>4.0%}"
        )

    trades     = _i(trade.get("daily_trades"))
    max_trades = _i(trade.get("max_daily_trades"), 20) or 20
    lines.append(
        f"{'Trades':<7} {trades:>6} /{max_trades:>7}  "
        f"{progress_bar(trades / max_trades)} {trades / max_trades:>4.0%}"
    )

    return (
        f"🛡 <b>Risk &amp; Circuit Breaker</b>\n\n"
        f"{icon} <b>Level:</b> <code>{_esc(level)}</code>\n\n"
        f"<pre>{chr(10).join(lines)}</pre>\n"
        f"<pre>"
        f"{'Peak equity':<16} ${_f(port.get('peak_equity')):>12,.2f}\n"
        f"{'Daily open':<16} ${_f(port.get('daily_open_equity')):>12,.2f}\n"
        f"{'Weekly open':<16} ${_f(port.get('weekly_open_equity')):>12,.2f}\n"
        f"{'Gross exposure':<16} ${_f(port.get('gross_exposure')):>12,.2f}\n"
        f"</pre>\n"
        f"<i>{_age_line(payload)}</i>"
    )


def render_events(payload: Dict[str, Any]) -> str:
    """The trading loop's recent-event ring buffer, newest first."""
    if not payload.get("available"):
        return "🗒 <b>Events</b>\n\n⚠️ <i>State snapshot unavailable.</i>"

    events = list(payload.get("events", []) or [])[-15:]
    if not events:
        return f"🗒 <b>Events</b>\n\n<i>Nothing recorded yet.</i>\n<i>{_age_line(payload)}</i>"

    icons = {
        "order": "📝", "signal": "📈", "regime": "🧠", "position": "💼",
        "breaker": "🚨", "error": "💥", "info": "•",
    }
    lines = [
        f"{icons.get(str(ev.get('kind', '')), '•')} <code>{str(ev.get('time', ''))[11:19]}</code>  "
        f"{_esc(ev.get('text', ''))}"
        for ev in reversed(events)
    ]
    return _clip(
        f"🗒 <b>Recent events ({len(events)})</b>\n\n"
        + "\n".join(lines)
        + f"\n\n<i>{_age_line(payload)}</i>"
    )


_NEWS_SOURCE_NAMES = {
    "calendar_file":  "macro calendar file",
    "alpaca_news":    "Alpaca news",
    "sec_edgar":      "SEC EDGAR",
    "finnhub":        "Finnhub",
    "news_sentiment": "sentiment model",
}


def render_news(news: Optional[Dict[str, Any]]) -> str:
    """
    The news / event filter in a few lines: what is coming, what it held back
    today, which source it cannot use.  Empty string while the filter is off,
    so callers can append it unconditionally.
    """
    if not isinstance(news, dict) or not news.get("enabled"):
        return ""
    mode  = "enforced" if news.get("enforce") else "shadow — logs only"
    lines = [f"🗞 <b>News / event filter</b> <i>({_esc(mode)})</i>"]

    upcoming = [e for e in (news.get("upcoming") or []) if isinstance(e, dict)]
    if upcoming:
        lines.append("<b>Coming up</b>")
        for ev in upcoming[:8]:
            stops = ", ".join(str(d)[5:] for d in (ev.get("blocks") or []))
            tail  = f" — no entries {_esc(stops)}" if stops else ""
            lines.append(f"  • <code>{_esc(str(ev.get('session', ''))[5:])}</code> "
                         f"{_esc(ev.get('label') or ev.get('kind') or '?')}{tail}")
    else:
        lines.append("<i>No scheduled event in the next 5 sessions.</i>")

    today = [r for r in (news.get("today") or [])
             if isinstance(r, dict) and r.get("action") in ("block", "scale")]
    if today:
        lines.append("<b>Held back today</b>" if news.get("enforce")
                     else "<b>Would have been held back today</b>")
        for row in today[:10]:
            what = "add" if row.get("held") else "entry"
            lines.append(f"  • <code>{_esc(row.get('symbol', '?'))}</code> {what}: "
                         f"{_esc(row.get('reasons') or '')}")
    else:
        lines.append("<i>Nothing held back today.</i>")

    down = [s for s in (news.get("sources") or [])
            if isinstance(s, dict) and s.get("needed") and not (s.get("ok") and s.get("configured", True))]
    for src in down:
        name = _NEWS_SOURCE_NAMES.get(str(src.get("name")), str(src.get("name")))
        lines.append(f"⚠️ {_esc(name)} unavailable — that rule is standing aside"
                     f"{': ' + _esc(str(src.get('error'))[:80]) if src.get('error') else ''}")
    return "\n".join(lines)


def _age_line(payload: Dict[str, Any]) -> str:
    """``updated 14s ago · 2026-08-09 15:04 UTC`` footer shared by every view."""
    age = payload.get("age_seconds")
    if age is None:
        return _ts_utc()
    return f"updated {_duration(age)} ago · {_ts_utc()}"


def _i(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def payload_from_bot_state(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Shape a live ``LiveTrader._get_bot_state()`` dict like ``/api/state``.

    Used when no snapshot file exists yet (the first bars of a session), so the
    panel renders from in-process state instead of an error message.
    """
    positions = []
    for pos in state.get("positions_detail", []) or []:
        if not isinstance(pos, dict):
            continue
        positions.append({
            "symbol":            str(pos.get("symbol", "?")),
            "qty":               _f(pos.get("qty")),
            "avg_entry_price":   _f(pos.get("avg_entry_price")),
            "current_price":     _f(pos.get("current_price")),
            "market_value":      _f(pos.get("market_value")),
            "unrealised_pl":     _f(pos.get("unrealised_pl")),
            "unrealised_pl_pct": _f(pos.get("unrealised_pl_pct")),
            "stop_price":        pos.get("stop_price"),
            "weight_pct":        _f(pos.get("weight_pct")),
            "regime_at_entry":   str(pos.get("regime_at_entry", "?")),
            "holding_bars":      _i(pos.get("holding_bars")),
        })

    nav = _f(state.get("nav"))
    return {
        "available":   True,
        "source":      "live",
        "age_seconds": 0.0,
        "stale":       False,
        "mode":        str(state.get("mode", "?")),
        "dry_run":     bool(state.get("dry_run", False)),
        "regime": {
            "name":        str(state.get("regime", "UNKNOWN")),
            "probability": _f(state.get("regime_prob")),
            "history":     list(state.get("regime_history", []) or []),
        },
        "portfolio": {
            "nav":       nav,
            "pnl_today": _f(state.get("pnl_today")),
            "pnl_pct":   _f(state.get("pnl_pct")),
        },
        "positions": positions,
        "risk":      {"cb_level": str(state.get("cb_level", "NONE"))},
        "trading": {
            "daily_trades":   _i(state.get("daily_trades")),
            "signals_paused": bool(state.get("signals_paused", False)),
        },
        "events": [],
    }


# ═══════════════════════════════════════════════════════════════════════════════
# TelegramNotifier
# ═══════════════════════════════════════════════════════════════════════════════

class TelegramNotifier:
    """
    Thread-safe, optional Telegram notifier + command handler.

    Usage
    -----
    notifier = TelegramNotifier.from_env()
    notifier.set_config(config)                    # settings.yaml
    notifier.set_state_callback(trader.get_bot_state)
    notifier.set_pause_callbacks(trader.pause_signals, trader.resume_signals)
    notifier.start()
    notifier.schedule_daily_summary(trader.get_bot_state)
    ...
    notifier.stop()
    """

    _DAILY_HOUR_ET   = 16
    _DAILY_MINUTE_ET = 5

    # notify_* method → monitoring.telegram.alerts key
    _ALERT_KEYS = {
        "system":         "system",
        "regime":         "regime",
        "signal":         "signals",
        "order":          "orders",
        "position":       "positions",
        "circuit_breaker": "circuit_breaker",
        "daily_summary":  "daily_summary",
        "error":          "errors",
        "news":           "news",
    }

    def __init__(self, bot_token: str = "", chat_id: str = "") -> None:
        self._token   = bot_token.strip()
        self._chat_id = chat_id.strip()
        self._enabled = bool(self._token and self._chat_id) and _telegram_available()

        # Callbacks wired by LiveTrader after startup
        self._state_callback:  Optional[Callable[[], Dict[str, Any]]] = None
        self._pause_callback:  Optional[Callable[[], None]]           = None
        self._resume_callback: Optional[Callable[[], None]]           = None

        # monitoring.web_dashboard section — powers /dashboard
        self._web_cfg: Dict[str, Any] = {}
        # monitoring.telegram section — alert toggles and chart preferences
        self._tg_cfg:  Dict[str, Any] = {}

        # Set by _run_application; used for cross-thread sends and stop
        self._loop:       Optional[asyncio.AbstractEventLoop] = None
        self._app         = None          # telegram.ext.Application
        self._stop_event: Optional[asyncio.Event] = None

        self._worker_thread:  Optional[threading.Thread] = None
        self._summary_thread: Optional[threading.Thread] = None

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def from_env(cls) -> "TelegramNotifier":
        return cls(
            bot_token = os.environ.get("TELEGRAM_BOT_TOKEN", ""),
            chat_id   = os.environ.get("TELEGRAM_CHAT_ID",   ""),
        )

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_state_callback(self, cb: Callable[[], Dict[str, Any]]) -> None:
        """Register the callable that returns current bot state for commands."""
        self._state_callback = cb

    def set_config(self, config: Optional[dict]) -> None:
        """
        Register settings.yaml — both the ``web_dashboard`` and ``telegram``
        sections of ``monitoring``.

        A ``monitoring.telegram.enabled: false`` switches the notifier off even
        when credentials are present, which is the least surprising way to mute
        the bot without editing .env.
        """
        cfg = config or {}
        monitoring = cfg.get("monitoring", {}) or {}
        self.set_web_dashboard_config(cfg)
        self._tg_cfg = dict(monitoring.get("telegram", {}) or {})

        if self._enabled and not bool(self._tg_cfg.get("enabled", True)):
            self._enabled = False
            logger.info("Telegram notifier disabled by monitoring.telegram.enabled.")

        self._DAILY_HOUR_ET   = _i(self._tg_cfg.get("daily_summary_hour_et"),   self._DAILY_HOUR_ET)
        self._DAILY_MINUTE_ET = _i(self._tg_cfg.get("daily_summary_minute_et"), self._DAILY_MINUTE_ET)

    def set_web_dashboard_config(self, config: Optional[dict]) -> None:
        """
        Register settings.yaml so ``/dashboard`` can report the dashboard URL.

        Accepts either the full settings dict or the ``web_dashboard`` section
        itself.  No FastAPI import happens here or anywhere in this module.
        """
        cfg = config or {}
        section = ((cfg.get("monitoring", {}) or {}).get("web_dashboard", {}) or {}) \
            if "monitoring" in cfg else cfg
        self._web_cfg = dict(section or {})

    def set_pause_callbacks(
        self,
        pause_cb:  Callable[[], None],
        resume_cb: Callable[[], None],
    ) -> None:
        """Register callables that pause/resume signal generation."""
        self._pause_callback  = pause_cb
        self._resume_callback = resume_cb

    def start(self) -> None:
        """Start Application polling thread. No-op when disabled."""
        if not self._enabled:
            if not _telegram_available():
                logger.info(
                    "Telegram notifier disabled: "
                    "python-telegram-bot not installed."
                )
            elif not (self._token and self._chat_id):
                logger.info(
                    "Telegram notifier disabled: "
                    "TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set in .env."
                )
            return

        self._worker_thread = threading.Thread(
            target = self._worker,
            name   = "tg-application",
            daemon = True,
        )
        self._worker_thread.start()

        # Wait up to 5 s for the event loop to be ready before returning
        for _ in range(50):
            if self._loop is not None:
                break
            time.sleep(0.1)

        logger.info("Telegram notifier started (chat_id=%s).", self._chat_id)

    def stop(self) -> None:
        """Signal the Application to stop polling and exit cleanly."""
        if not self._enabled or self._loop is None:
            return
        if self._stop_event is not None:
            self._loop.call_soon_threadsafe(self._stop_event.set)

    def schedule_daily_summary(
        self,
        state_callback: Callable[[], Dict[str, Any]],
    ) -> None:
        """Launch a daemon thread that fires daily_summary at 16:05 ET."""
        if not self._enabled or not self._alert_enabled("daily_summary"):
            return
        self._summary_thread = threading.Thread(
            target = self._daily_summary_loop,
            args   = (state_callback,),
            name   = "tg-daily-summary",
            daemon = True,
        )
        self._summary_thread.start()
        logger.info(
            "Telegram daily-summary scheduler started (fires at %02d:%02d ET).",
            self._DAILY_HOUR_ET, self._DAILY_MINUTE_ET,
        )

    # ── Public notification methods ───────────────────────────────────────────

    def notify_system_online(
        self,
        nav:       float,
        regime:    str,
        positions: List[str],
        n_states:  int,
        mode:      str,
        symbols:   List[str],
    ) -> None:
        if not self._alert_enabled("system"):
            return
        pos_str = ", ".join(positions) if positions else "—"
        syms = " ".join(f"<code>{_esc(s)}</code>" for s in symbols[:6])
        if len(symbols) > 6:
            syms += f" +{len(symbols) - 6} more"
        self._send(
            f"🟢 <b>System Online</b>\n\n"
            f"<b>Mode    :</b> <code>{_esc(mode)}</code>\n"
            f"<b>NAV     :</b> <code>${nav:,.2f}</code>\n"
            f"<b>Regime  :</b> <code>{_esc(regime)}</code>\n"
            f"<b>HMM     :</b> {n_states} states\n"
            f"<b>Symbols :</b> {syms}\n"
            f"<b>Positions:</b> <code>{_esc(pos_str)}</code>\n"
            f"\n<i>{_ts_utc()}</i>\n"
            f"Send /dashboard for the live panel."
        )

    def notify_regime_change(
        self,
        symbol:      str,
        old_regime:  str,
        new_regime:  str,
        probability: float,
        confirmed:   bool,
    ) -> None:
        if not self._alert_enabled("regime"):
            return
        self._send(
            f"{_regime_icon(new_regime)} <b>Regime Change</b>\n\n"
            f"<b>Symbol    :</b> <code>{_esc(symbol)}</code>\n"
            f"<b>Transition:</b> "
            f"<code>{_esc(old_regime)}</code> → <code>{_esc(new_regime)}</code>\n"
            f"<b>Probability:</b> {probability:.1%}\n"
            f"<b>Confirmed  :</b> {'✅ Yes' if confirmed else '⏳ Pending'}\n"
            f"\n<i>{_ts_short()}</i>"
        )

    def notify_signal(
        self,
        symbol:    str,
        direction: str,
        size_pct:  float,
        leverage:  float,
        regime:    str,
        reason:    str = "",
        dry_run:   bool = False,
    ) -> None:
        if not self._alert_enabled("signal"):
            return
        icon    = "📈" if direction.upper() in ("BUY", "LONG") else "📉"
        dry_tag = " <i>[DRY-RUN]</i>" if dry_run else ""
        reason_line = f"<b>Reason   :</b> {_esc(reason)}\n" if reason else ""
        self._send(
            f"{icon} <b>Signal Generated{dry_tag}</b>\n\n"
            f"<b>Symbol   :</b> <code>{_esc(symbol)}</code>\n"
            f"<b>Direction:</b> <b>{_esc(direction.upper())}</b>\n"
            f"<b>Size     :</b> {size_pct:.1%} of NAV\n"
            f"<b>Leverage :</b> {leverage:.1f}x\n"
            f"<b>Regime   :</b> <code>{_esc(regime)}</code>\n"
            f"{reason_line}"
            f"\n<i>{_ts_short()}</i>"
        )

    def notify_order_executed(
        self,
        symbol:     str,
        side:       str,
        quantity:   float,
        order_type: str,
        trade_id:   str,
        price:      float = 0.0,
        dry_run:    bool  = False,
    ) -> None:
        if not self._alert_enabled("order"):
            return
        icon      = "🟩" if side.upper() in ("BUY", "LONG") else "🟥"
        dry_tag   = " <i>[DRY-RUN]</i>" if dry_run else ""
        price_str = f"<code>${price:,.4f}</code>" if price else "<i>market</i>"
        notional  = f"<code>${quantity * price:,.2f}</code>" if price else "<i>—</i>"
        tid_short = trade_id[:16] + ("…" if len(trade_id) > 16 else "")
        self._send(
            f"{icon} <b>Order Submitted{dry_tag}</b>\n\n"
            f"<b>Symbol :</b> <code>{_esc(symbol)}</code>\n"
            f"<b>Side   :</b> <b>{_esc(side.upper())}</b>\n"
            f"<b>Qty    :</b> <code>{quantity:.4f}</code>\n"
            f"<b>Type   :</b> {_esc(order_type)}\n"
            f"<b>Price  :</b> {price_str}\n"
            f"<b>Value  :</b> {notional}\n"
            f"<b>ID     :</b> <code>{_esc(tid_short)}</code>\n"
            f"\n<i>{_ts_short()}</i>"
        )

    def notify_trade_event(self, event: Any, dry_run: bool = False) -> None:
        """
        Render one position lifecycle event (OPEN / ADD / REDUCE / CLOSE).

        *event* is a :class:`~broker.position_tracker.TradeEvent` — read via
        ``getattr`` so this module never imports the broker package.
        """
        if not self._alert_enabled("position"):
            return
        text = self.format_trade_event(event, dry_run=dry_run)
        if text:
            self._send(text)

    @staticmethod
    def format_trade_event(event: Any, dry_run: bool = False) -> str:
        """
        Message body for a trade event — pure formatting, no I/O.

        Exposed separately so the wording can be unit-tested without a bot.
        """
        kind   = str(getattr(event, "kind", "") or "").upper()
        symbol = str(getattr(event, "symbol", "?"))
        qty    = _f(getattr(event, "qty", 0.0))
        price  = _f(getattr(event, "price", 0.0))
        value  = _f(getattr(event, "notional", qty * price))
        held   = _duration(getattr(event, "holding_seconds", None))
        bars   = _i(getattr(event, "holding_bars", 0))
        regime = getattr(event, "regime_at_entry", None)
        stop   = getattr(event, "stop_price", None)
        dry    = " <i>[DRY-RUN]</i>" if dry_run else ""

        regime_line = (
            f"<b>Regime @entry:</b> <code>{_esc(regime)}</code>\n" if regime else ""
        )

        if kind == "OPEN":
            stop_line = ""
            if stop:
                risk = (price - _f(stop)) / price if price > 0 else 0.0
                stop_line = f"<b>Stop  :</b> <code>${_f(stop):,.2f}</code>  ({-risk:.2%})\n"
            return (
                f"🟢📈 <b>Position OPENED — {_esc(symbol)}</b>{dry}\n\n"
                f"<b>Qty   :</b> <code>{qty:,.4f}</code>\n"
                f"<b>Entry :</b> <code>${price:,.4f}</code>\n"
                f"<b>Value :</b> <code>${value:,.2f}</code>\n"
                f"{stop_line}{regime_line}"
                f"\n<i>{_ts_short()}</i>"
            )

        if kind == "ADD":
            return (
                f"➕ <b>Position INCREASED — {_esc(symbol)}</b>{dry}\n\n"
                f"<b>Added :</b> <code>{qty:,.4f}</code> @ <code>${price:,.4f}</code>\n"
                f"<b>Value :</b> <code>${value:,.2f}</code>\n"
                f"<b>New qty:</b> <code>{_f(getattr(event, 'position_qty', 0.0)):,.4f}</code>\n"
                f"<b>New avg:</b> <code>${_f(getattr(event, 'avg_entry_price', 0.0)):,.4f}</code>\n"
                f"{regime_line}"
                f"\n<i>{_ts_short()}</i>"
            )

        if kind not in ("REDUCE", "CLOSE"):
            return ""

        # ── Exits: the profit / loss verdict is the headline ──────────────────
        pnl     = _f(getattr(event, "realised_pl", 0.0))
        pnl_pct = _f(getattr(event, "realised_pl_pct", 0.0))
        entry   = _f(getattr(event, "avg_entry_price", 0.0))
        today   = _f(getattr(event, "realised_pl_today", 0.0))
        won     = pnl >= 0
        icon    = "🟢💰" if won else "🔴📉"
        verdict = "PROFIT" if won else "LOSS"
        title   = "CLOSED" if kind == "CLOSE" else "REDUCED"

        held_line = ""
        if held or bars:
            parts = [p for p in (held, f"{bars} bars" if bars else "") if p]
            held_line = f"<b>Held  :</b> {' · '.join(parts)}\n"
        remaining_line = (
            f"<b>Left  :</b> <code>{_f(getattr(event, 'position_qty', 0.0)):,.4f}</code> shares\n"
            if kind == "REDUCE" else ""
        )

        return (
            f"{icon} <b>Position {title} — {_esc(symbol)}</b>  "
            f"<b>{verdict}</b>{dry}\n\n"
            f"<b>P&amp;L   :</b> <b>{_money(pnl, signed=True)}</b>  ({_pct(pnl_pct)})\n"
            f"<b>Qty   :</b> <code>{qty:,.4f}</code>\n"
            f"<b>Entry :</b> <code>${entry:,.4f}</code>\n"
            f"<b>Exit  :</b> <code>${price:,.4f}</code>\n"
            f"<b>Value :</b> <code>${value:,.2f}</code>\n"
            f"{remaining_line}{held_line}{regime_line}"
            f"<b>Realised today:</b> {_money(today, signed=True)}\n"
            f"\n<i>{_ts_short()}</i>"
        )

    def notify_circuit_breaker(
        self,
        level:   str,
        reason:  str,
        nav:     float,
        dry_run: bool = False,
    ) -> None:
        if not self._alert_enabled("circuit_breaker"):
            return
        dry_tag = " <i>(DRY-RUN)</i>" if dry_run else ""
        action  = (
            "Positions would be closed." if dry_run
            else "⚠️ All positions are being closed."
        )
        self._send(
            f"🚨 <b>CIRCUIT BREAKER HALT{dry_tag}</b>\n\n"
            f"<b>Level  :</b> <code>{_esc(level)}</code>\n"
            f"<b>Reason :</b> {_esc(reason)}\n"
            f"<b>NAV    :</b> <code>${nav:,.2f}</code>\n\n"
            f"{action}\n"
            f"\n<i>{_ts_utc()}</i>"
        )

    def notify_news_filter(
        self,
        symbol:   str,
        action:   str,
        reasons:  str,
        enforced: bool,
        held:     bool = False,
        dry_run:  bool = False,
    ) -> None:
        """An entry or add the news / event filter held back — or, in shadow mode, would have."""
        if not self._alert_enabled("news"):
            return
        what    = "add" if held else "entry"
        verb    = "held back" if action == "block" else "sized down"
        dry_tag = " <i>[DRY-RUN]</i>" if dry_run else ""
        if enforced:
            title, note = f"🗞 <b>{_esc(symbol)} {what} {verb}{dry_tag}</b>", \
                "No new buying in this symbol this session. Stops and exits are unaffected."
        else:
            title, note = f"🗞 <b>{_esc(symbol)} {what} would be {verb}{dry_tag}</b>", \
                "Shadow mode: logged only, the bot trades as usual."
        self._send(
            f"{title}\n\n"
            f"<b>Why:</b> {_esc(reasons)}\n"
            f"<i>{note}</i>\n"
            f"\n<i>{_ts_short()}</i>"
        )

    def notify_news_source(self, name: str, ok: bool, error: str = "") -> None:
        """A source the news / event filter needs went down, or came back."""
        if not self._alert_enabled("news"):
            return
        label = _NEWS_SOURCE_NAMES.get(str(name), str(name))
        if ok:
            self._send(f"🗞 <b>News filter: {_esc(label)} is back</b>\n\n<i>{_ts_short()}</i>")
            return
        self._send(
            f"⚠️ <b>News filter: {_esc(label)} unavailable</b>\n\n"
            f"<b>Error:</b> {_esc(str(error)[:200])}\n"
            f"<i>The rules that need it stand aside; the bot keeps trading without them. "
            f"Stops, exits and circuit breakers do not depend on it.</i>\n"
            f"\n<i>{_ts_short()}</i>"
        )

    def notify_daily_summary(
        self,
        nav:          float,
        pnl_today:    float,
        pnl_pct:      float,
        regime:       str,
        positions:    List[str],
        daily_trades: int,
        dry_run:      bool = False,
        news:         Optional[Dict[str, Any]] = None,
    ) -> None:
        if not self._alert_enabled("daily_summary"):
            return
        sign     = "+" if pnl_today >= 0 else ""
        pnl_icon = _pnl_icon(pnl_today)
        date_str = datetime.date.today().strftime("%Y-%m-%d")
        pos_lines = (
            "\n".join(f"  • <code>{_esc(p)}</code>" for p in positions)
            or "  <i>—</i>"
        )
        news_block = render_news(news)
        self._send(
            f"📊 <b>Daily Summary — {date_str}</b>\n\n"
            f"<pre>"
            f"{'NAV':<16} ${nav:>12,.2f}\n"
            f"{'P&L Today':<16} {sign}${pnl_today:>11,.2f}\n"
            f"{'P&L %':<16} {sign}{pnl_pct:>10.2%}\n"
            f"{'Regime':<16} {_esc(regime):>12}\n"
            f"{'Trades Today':<16} {daily_trades:>12}\n"
            f"{'Mode':<16} {'DRY-RUN' if dry_run else 'PAPER':>12}\n"
            f"</pre>\n"
            f"{pnl_icon} <b>Open positions:</b>\n{pos_lines}"
            + (f"\n\n{news_block}" if news_block else "")
        )
        self.send_equity_chart(caption=f"📊 Session equity — {date_str}")

    def notify_error(
        self,
        error_type:    str,
        message:       str,
        traceback_str: str = "",
    ) -> None:
        if not self._alert_enabled("error"):
            return
        tb_block = (
            f"\n\n<pre>{_esc(traceback_str[:800])}</pre>"
            if traceback_str else ""
        )
        self._send(
            f"💥 <b>Critical Error</b>\n\n"
            f"<b>Type   :</b> <code>{_esc(error_type)}</code>\n"
            f"<b>Message:</b> {_esc(str(message)[:300])}\n"
            f"{tb_block}\n"
            f"<i>{_ts_utc()}</i>"
        )

    def send_equity_chart(self, caption: str = "📉 Session equity") -> None:
        """Push the dashboard image (PNG when possible, sparkline otherwise)."""
        if not self._enabled:
            return
        from monitoring.telegram_charts import equity_text_block
        history = self._history()
        png = self._render_dashboard_image(history)
        if png:
            self._send_photo(png, caption=caption, filename="dashboard.png")
        else:
            self._send(equity_text_block(history.get("points", [])))

    def _render_dashboard_image(self, history: Dict[str, Any]) -> Optional[bytes]:
        """
        The dashboard as one image: equity curve + NAV/P&L/regime/CB tiles.

        Falls back to the bare equity curve when the snapshot is unavailable,
        and to ``None`` when charts are switched off or matplotlib is missing —
        callers then send the text block instead.
        """
        if not self._charts_enabled():
            return None
        from monitoring.telegram_charts import render_dashboard_png, render_equity_png
        points  = history.get("points", [])
        payload = self._panel_payload()
        if payload.get("available"):
            png = render_dashboard_png(payload, points)
            if png:
                return png
        return render_equity_png(points, session_start=history.get("session_start"))

    # ── Private — proactive send ──────────────────────────────────────────────

    def _alert_enabled(self, name: str) -> bool:
        """Config gate for one alert family (all enabled unless switched off)."""
        if not self._enabled:
            return False
        alerts = self._tg_cfg.get("alerts", {}) or {}
        return bool(alerts.get(self._ALERT_KEYS.get(name, name), True))

    def _charts_enabled(self) -> bool:
        return bool(self._tg_cfg.get("charts", True))

    def _chart_bars(self) -> int:
        return max(10, _i(self._tg_cfg.get("chart_bars"), 90))

    def _send(self, text: str) -> None:
        """Schedule a send on the Application's event loop (non-blocking)."""
        if not self._enabled or self._loop is None or self._app is None:
            return
        asyncio.run_coroutine_threadsafe(self._send_async(text), self._loop)

    async def _send_async(self, text: str) -> None:
        try:
            await self._app.bot.send_message(
                chat_id    = self._chat_id,
                text       = _clip(text),
                parse_mode = "HTML",
                disable_web_page_preview = True,
            )
        except Exception as exc:
            logger.warning("Telegram send error: %s", exc)

    def _send_photo(
        self,
        png:      bytes,
        caption:  str = "",
        filename: str = "chart.png",
    ) -> None:
        """Schedule a photo send from the trading thread (non-blocking)."""
        if not self._enabled or self._loop is None or self._app is None:
            return
        asyncio.run_coroutine_threadsafe(
            self._send_photo_async(png, caption, filename), self._loop
        )

    async def _send_photo_async(self, png: bytes, caption: str, filename: str) -> None:
        try:
            await self._app.bot.send_photo(
                chat_id    = self._chat_id,
                photo      = io.BytesIO(png),
                caption    = _clip(caption, _MAX_CAPTION),
                parse_mode = "HTML",
                filename   = filename,
            )
        except Exception as exc:
            logger.warning("Telegram photo send error: %s", exc)

    # ── Private — Application worker ─────────────────────────────────────────

    def _worker(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._run_application())
        finally:
            loop.close()

    async def _run_application(self) -> None:
        from telegram.ext import Application, CallbackQueryHandler, CommandHandler

        app = Application.builder().token(self._token).build()
        self._app = app

        app.add_handler(CommandHandler("start",     self._cmd_help))
        app.add_handler(CommandHandler("help",      self._cmd_help))
        app.add_handler(CommandHandler("status",    self._cmd_status))
        app.add_handler(CommandHandler("positions", self._cmd_positions))
        app.add_handler(CommandHandler("regime",    self._cmd_regime))
        app.add_handler(CommandHandler("risk",      self._cmd_risk))
        app.add_handler(CommandHandler("events",    self._cmd_events))
        app.add_handler(CommandHandler("chart",     self._cmd_chart))
        app.add_handler(CommandHandler("candles",   self._cmd_candles))
        app.add_handler(CommandHandler("dashboard", self._cmd_dashboard))
        app.add_handler(CommandHandler("app",       self._cmd_app))
        app.add_handler(CommandHandler("pause",     self._cmd_pause))
        app.add_handler(CommandHandler("resume",    self._cmd_resume))
        app.add_handler(CommandHandler("ping",      self._cmd_ping))
        app.add_handler(CallbackQueryHandler(self._on_callback, pattern=f"^{_CB_PREFIX}:"))

        await app.initialize()
        await app.start()
        await self._publish_command_menu(app)
        await self._set_menu_button(app)
        await app.updater.start_polling(drop_pending_updates=True)

        self._stop_event = asyncio.Event()
        await self._stop_event.wait()   # block until stop() is called

        await app.updater.stop()
        await app.stop()
        await app.shutdown()

    @staticmethod
    async def _publish_command_menu(app) -> None:
        """Populate Telegram's command menu — never fatal if the call fails."""
        try:
            from telegram import BotCommand
            await app.bot.set_my_commands([
                BotCommand("dashboard", "Live dashboard panel"),
                BotCommand("app",       "Open the Mini App"),
                BotCommand("status",    "NAV, P&L, regime, circuit breaker"),
                BotCommand("positions", "Open positions with P&L"),
                BotCommand("regime",    "HMM regime + transitions"),
                BotCommand("risk",      "Drawdowns vs circuit-breaker limits"),
                BotCommand("chart",     "Session equity curve"),
                BotCommand("candles",   "OHLC candles per symbol"),
                BotCommand("events",    "Recent trading-loop events"),
                BotCommand("pause",     "Suspend signal generation"),
                BotCommand("resume",    "Re-enable signal generation"),
                BotCommand("ping",      "Liveness check"),
                BotCommand("help",      "Command list"),
            ])
        except Exception as exc:
            logger.debug("Could not publish Telegram command menu: %s", exc)

    async def _set_menu_button(self, app) -> None:
        """
        Persistent 'open app' button next to the text field (like a native app
        icon). Only set once a real HTTPS dashboard URL is configured — with
        none, the default (commands list) stays, and this is never fatal.
        """
        if not self._chat_id:
            return
        url = self._dashboard_url()
        if not url.startswith("https://"):
            return
        try:
            from telegram import MenuButtonWebApp, WebAppInfo
            await app.bot.set_chat_menu_button(
                chat_id=int(self._chat_id),
                menu_button=MenuButtonWebApp(
                    text="Dashboard",
                    web_app=WebAppInfo(url=self._webapp_url(url)),
                ),
            )
        except Exception as exc:
            logger.debug("Could not set Telegram menu button: %s", exc)

    # ── Authorization ─────────────────────────────────────────────────────────

    def _chat_allowed(self, chat_id: Any) -> bool:
        """
        True when *chat_id* may drive this bot.

        With no configured chat id (unit tests, notifier disabled) there is
        nothing to compare against and everything is allowed — the notifier
        cannot send anything in that state anyway.
        """
        if not self._chat_id:
            return True
        return str(chat_id) == self._chat_id

    async def _authorized(self, update) -> bool:
        """Guard every handler: refuse chats other than the configured one."""
        chat = getattr(update, "effective_chat", None)
        if chat is None:
            return True                       # no chat context (tests) — allow
        if self._chat_allowed(getattr(chat, "id", None)):
            return True
        logger.warning(
            "Telegram command from unauthorized chat_id=%s ignored.",
            getattr(chat, "id", "?"),
        )
        message = getattr(update, "message", None)
        if message is not None:
            try:
                await message.reply_text(
                    "⛔️ This bot is bound to another chat and will not answer here."
                )
            except Exception:
                pass
        return False

    # ── Command handlers ──────────────────────────────────────────────────────

    async def _cmd_help(self, update, context) -> None:
        if not await self._authorized(update):
            return
        await update.message.reply_text(
            "🤖 <b>regime-trader commands</b>\n\n"
            "/dashboard    — live dashboard panel (buttons)\n"
            "/app          — open the Mini App directly\n"
            "/status       — NAV, P&amp;L, regime, circuit breaker\n"
            "/positions    — open positions with P&amp;L per symbol\n"
            "/regime       — HMM regime + last 5 transitions\n"
            "/risk         — drawdowns vs circuit-breaker limits\n"
            "/chart        — session equity curve\n"
            "/candles SYM  — OHLC candles for a symbol\n"
            "/events       — recent trading-loop events\n"
            "/pause        — suspend signal generation\n"
            "/resume       — re-enable signal generation\n"
            "/ping         — liveness check\n"
            "/help         — this message\n\n"
            "<i>Alerts are pushed automatically: signals, orders, positions "
            "opened/closed with P&amp;L, regime changes, circuit-breaker halts "
            "and the daily summary.</i>",
            parse_mode="HTML",
        )

    async def _cmd_ping(self, update, context) -> None:
        if not await self._authorized(update):
            return
        state = self._safe_state()
        alive = "🟢 trading loop responding" if state is not None else "🟡 no bot state yet"
        await update.message.reply_text(f"🏓 <b>pong</b> — {alive}\n<i>{_ts_utc()}</i>",
                                        parse_mode="HTML")

    async def _cmd_status(self, update, context) -> None:
        if not await self._authorized(update):
            return
        state = self._safe_state()
        if state is None:
            await update.message.reply_text("⚠️ Bot state not available yet.")
            return
        await update.message.reply_text(
            self._status_text(state), parse_mode="HTML"
        )

    @staticmethod
    def _status_text(state: Dict[str, Any]) -> str:
        """Render the /status body — shared with /dashboard."""
        nav      = _f(state.get("nav"))
        pnl      = _f(state.get("pnl_today"))
        pnl_pct  = _f(state.get("pnl_pct"))
        regime   = str(state.get("regime",   "UNKNOWN"))
        cb_level = str(state.get("cb_level", "NORMAL"))
        trades   = _i(state.get("daily_trades"))
        mode     = str(state.get("mode", "?"))
        paused   = bool(state.get("signals_paused", False))

        sign      = "+" if pnl >= 0 else ""
        pause_tag = "\n⏸ <i>Signal generation is PAUSED</i>" if paused else ""

        return (
            f"📋 <b>Status</b>{pause_tag}\n\n"
            f"<pre>"
            f"{'NAV':<16} ${nav:>12,.2f}\n"
            f"{'P&L Today':<16} {sign}${pnl:>11,.2f}\n"
            f"{'P&L %':<16} {sign}{pnl_pct:>10.2%}\n"
            f"{'Regime':<16} {_esc(regime):>12}\n"
            f"{'CB Level':<16} {_esc(cb_level):>12}\n"
            f"{'Trades Today':<16} {trades:>12}\n"
            f"{'Mode':<16} {_esc(mode):>12}\n"
            f"</pre>\n"
            f"{_pnl_icon(pnl)} <i>{_ts_utc()}</i>"
        )

    async def _cmd_positions(self, update, context) -> None:
        if not await self._authorized(update):
            return
        await update.message.reply_text(
            render_positions(self._panel_payload()),
            parse_mode="HTML",
            reply_markup=self._panel_keyboard(VIEW_POSITIONS),
        )

    async def _cmd_regime(self, update, context) -> None:
        if not await self._authorized(update):
            return
        await update.message.reply_text(
            render_regime(self._panel_payload()),
            parse_mode="HTML",
            reply_markup=self._panel_keyboard(VIEW_REGIME),
        )

    async def _cmd_risk(self, update, context) -> None:
        if not await self._authorized(update):
            return
        await update.message.reply_text(
            render_risk(self._panel_payload()),
            parse_mode="HTML",
            reply_markup=self._panel_keyboard(VIEW_RISK),
        )

    async def _cmd_events(self, update, context) -> None:
        if not await self._authorized(update):
            return
        await update.message.reply_text(
            render_events(self._panel_payload()),
            parse_mode="HTML",
            reply_markup=self._panel_keyboard(VIEW_EVENTS),
        )

    async def _cmd_chart(self, update, context) -> None:
        if not await self._authorized(update):
            return
        await self._reply_equity_chart(update.message)

    async def _cmd_candles(self, update, context) -> None:
        if not await self._authorized(update):
            return
        args = list(getattr(context, "args", []) or []) if context is not None else []
        symbol = str(args[0]).upper() if args else None
        await self._reply_candles(update.message, symbol)

    async def _cmd_dashboard(self, update, context) -> None:
        """Web dashboard URL + the /status summary + the interactive panel."""
        if not await self._authorized(update):
            return

        if not bool(self._web_cfg.get("enabled", False)):
            await update.message.reply_text(
                "🖥 <b>Web dashboard</b>\n\n"
                "Web dashboard non attiva — it is disabled in settings.yaml "
                "(<code>monitoring.web_dashboard.enabled</code>).\n\n"
                "Start it with <code>python main.py --web-dashboard</code>.\n\n"
                "<i>The panel below works anyway — it reads the same state files.</i>",
                parse_mode="HTML",
                reply_markup=self._panel_keyboard(VIEW_OVERVIEW),
            )
            return

        url       = self._dashboard_url()
        reachable = self._probe_dashboard(self._probe_url())
        icon      = "🟢" if reachable else "🔴"
        note      = (
            "" if reachable else
            "\n\n⚠️ <i>Web dashboard non attiva — nothing is answering at that "
            "address. Start it with</i> <code>python main.py --web-dashboard</code>"
        )
        auth_note = (
            "\n<i>Token required — append </i><code>?token=…</code><i> to the URL.</i>"
            if self._dashboard_token_required() else ""
        )

        state   = self._safe_state()
        summary = (
            "\n\n" + self._status_text(state) if state is not None
            else "\n\n⚠️ Bot state not available yet."
        )

        await update.message.reply_text(
            f"🖥 <b>Web dashboard</b>  {icon}\n\n"
            f"<a href=\"{_esc(url)}\">{_esc(url)}</a>{auth_note}{note}"
            f"{summary}",
            parse_mode="HTML",
            disable_web_page_preview=True,
            reply_markup=self._panel_keyboard(VIEW_OVERVIEW),
        )

    async def _cmd_app(self, update, context) -> None:
        """Standalone Mini App launcher — the fast path, no status text."""
        if not await self._authorized(update):
            return
        url = self._dashboard_url()
        if not url.startswith("https://"):
            await update.message.reply_text(
                "📱 <b>Mini App</b>\n\n"
                "No HTTPS URL configured — Telegram only opens Mini Apps over "
                "https://. Set <code>monitoring.web_dashboard.public_url</code> "
                "in settings.yaml (e.g. a <code>tailscale serve</code> address).",
                parse_mode="HTML",
            )
            return
        from telegram import InlineKeyboardButton, InlineKeyboardMarkup, WebAppInfo
        await update.message.reply_text(
            "📱 <b>regime-trader</b>\n\nTap below to open the live dashboard inside Telegram.",
            parse_mode="HTML",
            reply_markup=InlineKeyboardMarkup([[
                InlineKeyboardButton("🚀 Apri Mini App", web_app=WebAppInfo(url=self._webapp_url(url)))
            ]]),
        )

    async def _cmd_pause(self, update, context) -> None:
        if not await self._authorized(update):
            return
        if self._pause_callback is None:
            await update.message.reply_text("⚠️ Pause callback not registered.")
            return
        try:
            self._pause_callback()
            await update.message.reply_text(
                "⏸ <b>Signal generation paused.</b>\n\n"
                "Existing stops remain active in Alpaca.\n"
                "Send /resume to re-enable.",
                parse_mode="HTML",
            )
        except Exception as exc:
            await update.message.reply_text(
                f"❌ Error: {_esc(str(exc))}", parse_mode="HTML"
            )

    async def _cmd_resume(self, update, context) -> None:
        if not await self._authorized(update):
            return
        if self._resume_callback is None:
            await update.message.reply_text("⚠️ Resume callback not registered.")
            return
        try:
            self._resume_callback()
            await update.message.reply_text(
                "▶️ <b>Signal generation resumed.</b>",
                parse_mode="HTML",
            )
        except Exception as exc:
            await update.message.reply_text(
                f"❌ Error: {_esc(str(exc))}", parse_mode="HTML"
            )

    # ── Dashboard panel ───────────────────────────────────────────────────────

    async def _on_callback(self, update, context) -> None:
        """Inline-keyboard router: ``dash:<view>[:arg]``."""
        query = getattr(update, "callback_query", None)
        if query is None:
            return

        chat = getattr(update, "effective_chat", None)
        if chat is not None and not self._chat_allowed(getattr(chat, "id", None)):
            logger.warning("Telegram callback from unauthorized chat ignored.")
            await self._answer(query, "Not your bot.")
            return

        parts = str(getattr(query, "data", "") or "").split(":")
        view  = parts[1] if len(parts) > 1 else VIEW_OVERVIEW
        arg   = parts[2] if len(parts) > 2 else None

        await self._answer(query)

        message = getattr(query, "message", None)
        if view == VIEW_CHART:
            await self._reply_equity_chart(message)
            return
        if view == VIEW_CANDLES:
            await self._reply_candles(message, arg)
            return

        text = self._render_view(view)
        try:
            await query.edit_message_text(
                text,
                parse_mode = "HTML",
                disable_web_page_preview = True,
                reply_markup = self._panel_keyboard(view),
            )
        except Exception as exc:
            # "message is not modified" when nothing changed since last refresh
            logger.debug("Panel edit skipped: %s", exc)

    def _render_view(self, view: str) -> str:
        payload = self._panel_payload()
        if view == VIEW_POSITIONS:
            return render_positions(payload)
        if view == VIEW_REGIME:
            return render_regime(payload)
        if view == VIEW_RISK:
            return render_risk(payload)
        if view == VIEW_EVENTS:
            return render_events(payload)
        return render_overview(payload, self._history())

    def _panel_keyboard(self, active: str = VIEW_OVERVIEW, symbols: Sequence[str] = ()):
        """
        Inline keyboard for the panel; ``None`` when telegram is not installed.

        The active view is marked with a bullet so the panel shows where you
        are after an in-place edit.
        """
        if not _telegram_available():
            return None
        try:
            from telegram import InlineKeyboardButton, InlineKeyboardMarkup
        except ImportError:                                # pragma: no cover
            return None

        def button(label: str, view: str, arg: str = "") -> Any:
            mark = "• " if view == active and not arg else ""
            data = f"{_CB_PREFIX}:{view}" + (f":{arg}" if arg else "")
            return InlineKeyboardButton(f"{mark}{label}", callback_data=data)

        rows = [
            [
                button("📊 Overview",  VIEW_OVERVIEW),
                button("📂 Positions", VIEW_POSITIONS),
            ],
            [
                button("🧠 Regime", VIEW_REGIME),
                button("🛡 Risk",   VIEW_RISK),
                button("🗒 Events", VIEW_EVENTS),
            ],
            [
                button("📉 Equity",  VIEW_CHART),
                button("🕯 Candles", VIEW_CANDLES),
            ],
        ]
        if symbols:
            rows.append([button(s, VIEW_CANDLES, s) for s in list(symbols)[:5]])

        url = self._dashboard_url()
        if url.startswith("https://"):
            # Telegram only opens web_app buttons over https:// and only in a
            # private chat — both true here (single fixed chat_id, tailscale
            # serve HTTPS) — so this embeds the dashboard as a real Mini App
            # instead of just linking out to the system browser.
            from telegram import WebAppInfo
            rows.append([
                InlineKeyboardButton("📱 Apri Mini App", web_app=WebAppInfo(url=self._webapp_url(url)))
            ])
        return InlineKeyboardMarkup(rows)

    def _dashboard_token_value(self) -> str:
        return (
            os.environ.get("DASHBOARD_AUTH_TOKEN", "").strip()
            or str(self._web_cfg.get("auth_token", "") or "").strip()
        )

    def _webapp_url(self, url: str) -> str:
        """*url* with the dashboard token appended, so the Mini App opens pre-authenticated."""
        token = self._dashboard_token_value()
        if not token:
            return url
        sep = "&" if "?" in url else "?"
        return f"{url}{sep}token={token}"

    def _panel_payload(self) -> Dict[str, Any]:
        """
        The ``/api/state`` payload behind every panel view.

        Prefers ``state_snapshot.json`` (identical to what the web dashboard
        renders) and falls back to the in-process state callback while the
        first snapshot has not been written yet.
        """
        try:
            from monitoring.web_dashboard import build_state_payload, load_snapshot
            snap, err = load_snapshot()
            if snap is not None:
                return build_state_payload(snap, err)
        except Exception as exc:
            logger.debug("Panel snapshot read failed: %s", exc)

        state = self._safe_state()
        if state is not None:
            return payload_from_bot_state(state)
        return {
            "available": False,
            "message":   "Waiting for state snapshot — the trading bot has not "
                         "written one yet.",
        }

    def _history(self) -> Dict[str, Any]:
        """Session equity points from ``logs/state_history.jsonl``."""
        try:
            from monitoring.web_dashboard import load_snapshot, session_history
            snap, _ = load_snapshot()
            return session_history(snap)
        except Exception as exc:
            logger.debug("Panel history read failed: %s", exc)
            return {"points": [], "count": 0, "session_start": None}

    def _bars(self, symbol: Optional[str] = None) -> Dict[str, Any]:
        """OHLC payload for one symbol from ``state_bars.json``."""
        try:
            from monitoring.web_dashboard import build_bars_payload, load_bars
            data, err = load_bars()
            return build_bars_payload(data, err, symbol=symbol, limit=self._chart_bars())
        except Exception as exc:
            logger.debug("Panel bars read failed: %s", exc)
            return {"available": False, "bars": [], "symbols": [], "symbol": symbol}

    async def _reply_equity_chart(self, message) -> None:
        """Dashboard image (equity + tiles), or the sparkline block as fallback."""
        if message is None:
            return
        from monitoring.telegram_charts import equity_text_block

        history  = self._history()
        points   = history.get("points", [])
        png      = self._render_dashboard_image(history)
        keyboard = self._panel_keyboard(VIEW_CHART)
        try:
            if png:
                await message.reply_photo(
                    photo      = io.BytesIO(png),
                    caption    = "📉 <b>Session equity</b>",
                    parse_mode = "HTML",
                    filename   = "dashboard.png",
                    reply_markup = keyboard,
                )
            else:
                await message.reply_text(
                    equity_text_block(points),
                    parse_mode="HTML",
                    reply_markup=keyboard,
                )
        except Exception as exc:
            logger.warning("Equity chart reply failed: %s", exc)

    async def _reply_candles(self, message, symbol: Optional[str] = None) -> None:
        """Candles as a photo (plus a symbol-switch row), or the text block."""
        if message is None:
            return
        from monitoring.telegram_charts import candles_text_block, render_candles_png

        payload = self._bars(symbol)
        bars    = payload.get("bars", []) or []
        chosen  = str(payload.get("symbol") or symbol or "—")
        tf      = str(payload.get("timeframe") or "")
        keyboard = self._panel_keyboard(VIEW_CANDLES, payload.get("symbols", []) or [])

        if not bars:
            await message.reply_text(
                f"🕯 <b>{_esc(chosen)}</b>\n\n"
                f"⚠️ {_esc(payload.get('message', 'No candles available yet.'))}",
                parse_mode="HTML",
                reply_markup=keyboard,
            )
            return

        png = (
            render_candles_png(bars, chosen, timeframe=tf, limit=self._chart_bars())
            if self._charts_enabled() else None
        )
        try:
            if png:
                last = _f(bars[-1].get("close"))
                await message.reply_photo(
                    photo      = io.BytesIO(png),
                    caption    = f"🕯 <b>{_esc(chosen)}</b> — last <code>${last:,.2f}</code>",
                    parse_mode = "HTML",
                    filename   = f"{chosen}.png",
                    reply_markup = keyboard,
                )
            else:
                await message.reply_text(
                    candles_text_block(bars, chosen, timeframe=tf),
                    parse_mode="HTML",
                    reply_markup=keyboard,
                )
        except Exception as exc:
            logger.warning("Candle chart reply failed: %s", exc)

    @staticmethod
    async def _answer(query, text: str = "") -> None:
        """Acknowledge a callback query — Telegram spins the button otherwise."""
        try:
            if text:
                await query.answer(text)
            else:
                await query.answer()
        except Exception:
            pass

    # ── Private — helpers ─────────────────────────────────────────────────────

    def _dashboard_url(self) -> str:
        """Browsable dashboard URL — env first, then config, then host:port.

        ``DASHBOARD_PUBLIC_URL`` wins over ``public_url`` so a private address
        (a tailnet hostname, a tunnel domain) can live in .env instead of a
        settings file that gets committed — the same split the dashboard token
        already uses.
        """
        public = (
            os.environ.get("DASHBOARD_PUBLIC_URL", "").strip()
            or str(self._web_cfg.get("public_url", "") or "").strip()
        )
        if public:
            return public.rstrip("/")
        host = str(self._web_cfg.get("host", "127.0.0.1") or "127.0.0.1").strip()
        port = self._web_cfg.get("port", 8899)
        try:
            port = int(port)
        except (TypeError, ValueError):
            port = 8899
        if host in ("0.0.0.0", "::", ""):
            host = "127.0.0.1"          # wildcard binds are not browsable as-is
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"          # IPv6 literal
        return f"http://{host}:{port}"

    def _dashboard_token_required(self) -> bool:
        return bool(self._dashboard_token_value())

    def _probe_url(self) -> str:
        """
        Address to actually *check* liveness at.

        When running in a container the process has no route to the public
        tailscale/tunnel hostname in ``_dashboard_url()`` — only the host
        (and, over the compose network, the dashboard container by its
        service name) can reach that. ``DASHBOARD_INTERNAL_URL`` (set in
        docker-compose.yml) points at the sibling container directly; without
        it (bare-metal / non-container runs) this falls back to the public
        URL, unchanged from before.
        """
        internal = os.environ.get("DASHBOARD_INTERNAL_URL", "").strip()
        return internal or self._dashboard_url()

    @staticmethod
    def _probe_dashboard(url: str, timeout: float = 2.0) -> bool:
        """
        True when something answers ``/healthz`` at *url*.

        stdlib-only and never raises — /healthz needs no token, and any HTTP
        response (including 503 for a stale snapshot) proves the process is up.
        """
        import urllib.error
        import urllib.request
        try:
            with urllib.request.urlopen(url.rstrip("/") + "/healthz", timeout=timeout):
                return True
        except urllib.error.HTTPError:
            return True                 # answered — just not "healthy"
        except Exception:
            return False

    def _safe_state(self) -> Optional[Dict[str, Any]]:
        if self._state_callback is None:
            return None
        try:
            return self._state_callback()
        except Exception as exc:
            logger.warning("Telegram state callback error: %s", exc)
            return None

    def _daily_summary_loop(
        self,
        state_callback: Callable[[], Dict[str, Any]],
    ) -> None:
        ET = self._get_et_timezone()
        while True:
            now_et = self._now_et(ET)
            target = now_et.replace(
                hour        = self._DAILY_HOUR_ET,
                minute      = self._DAILY_MINUTE_ET,
                second      = 0,
                microsecond = 0,
            )
            if now_et >= target:
                target += datetime.timedelta(days=1)
            wait_secs = (target - now_et).total_seconds()
            logger.debug("Telegram daily summary fires in %.0f s.", wait_secs)

            elapsed = 0.0
            while elapsed < wait_secs:
                time.sleep(min(60.0, wait_secs - elapsed))
                elapsed += 60.0

            try:
                state = state_callback()
                self.notify_daily_summary(
                    nav          = _f(state.get("nav")),
                    pnl_today    = _f(state.get("pnl_today")),
                    pnl_pct      = _f(state.get("pnl_pct")),
                    regime       = str(state.get("regime", "UNKNOWN")),
                    positions    = list(state.get("positions", [])),
                    daily_trades = _i(state.get("daily_trades")),
                    dry_run      = bool(state.get("dry_run", False)),
                    news         = state.get("news"),
                )
            except Exception as exc:
                logger.error("Telegram daily-summary callback failed: %s", exc)

    @staticmethod
    def _get_et_timezone():
        try:
            from zoneinfo import ZoneInfo
            return ZoneInfo("America/New_York")
        except Exception:
            return None

    @staticmethod
    def _now_et(tz) -> datetime.datetime:
        if tz is not None:
            return datetime.datetime.now(tz)
        # Fallback: UTC-5 (EST, ignores DST)
        return utcnow() - datetime.timedelta(hours=5)
