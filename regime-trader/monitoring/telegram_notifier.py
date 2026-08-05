"""
monitoring/telegram_notifier.py
================================
Optional Telegram notification + command channel for regime-trader.

Reads TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID from the environment (.env).
If either variable is absent or python-telegram-bot is not installed, every
public method is a no-op and the bot starts normally with no crash.

Architecture
------------
A single daemon thread owns a new asyncio event loop and runs the
python-telegram-bot Application (long-polling).  Proactive sends from the
trading thread use asyncio.run_coroutine_threadsafe() into that loop.

Notifications (push)        Commands (pull)
─────────────────────────   ─────────────────────────────────────────────
notify_system_online        /help      — list all commands
notify_regime_change        /status    — NAV, regime, CB level, mode
notify_signal               /positions — open positions with P&L per symbol
notify_order_executed       /regime    — current HMM state + last 5 changes
notify_circuit_breaker      /pause     — suspend signal generation
notify_daily_summary        /resume    — re-enable signal generation
notify_error                /dashboard — web dashboard URL + status summary

The /dashboard command only needs the ``monitoring.web_dashboard`` config
section and a stdlib HTTP probe — this module never imports FastAPI, so it
works exactly the same whether or not the web dashboard is installed or up.
"""

from __future__ import annotations

from timeutils import utcnow

import asyncio
import datetime
import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

_TG_AVAILABLE: Optional[bool] = None


def _telegram_available() -> bool:
    global _TG_AVAILABLE
    if _TG_AVAILABLE is None:
        try:
            import telegram  # noqa: F401
            _TG_AVAILABLE = True
        except ImportError:
            _TG_AVAILABLE = False
    return bool(_TG_AVAILABLE)


# ── HTML helpers ──────────────────────────────────────────────────────────────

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


# ─────────────────────────────────────────────────────────────────────────────
# TelegramNotifier
# ─────────────────────────────────────────────────────────────────────────────

class TelegramNotifier:
    """
    Thread-safe, optional Telegram notifier + command handler.

    Usage
    -----
    notifier = TelegramNotifier.from_env()
    notifier.set_state_callback(trader.get_bot_state)
    notifier.set_pause_callbacks(trader.pause_signals, trader.resume_signals)
    notifier.start()
    notifier.schedule_daily_summary(trader.get_bot_state)
    ...
    notifier.stop()
    """

    _DAILY_HOUR_ET   = 16
    _DAILY_MINUTE_ET = 5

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
            else:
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
        if not self._enabled:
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
            f"\n<i>{_ts_utc()}</i>"
        )

    def notify_regime_change(
        self,
        symbol:      str,
        old_regime:  str,
        new_regime:  str,
        probability: float,
        confirmed:   bool,
    ) -> None:
        nr_up = new_regime.upper()
        icon = (
            "🔴" if any(k in nr_up for k in ("HIGH", "BEAR", "CRASH", "STRESS"))
            else "🟢" if any(k in nr_up for k in ("LOW", "BULL", "CALM"))
            else "🟡"
        )
        self._send(
            f"{icon} <b>Regime Change</b>\n\n"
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
    ) -> None:
        icon      = "✅" if side.upper() in ("BUY", "LONG") else "🔻"
        price_str = f"<code>${price:,.4f}</code>" if price else "<i>market</i>"
        tid_short = trade_id[:16] + ("…" if len(trade_id) > 16 else "")
        self._send(
            f"{icon} <b>Order Executed</b>\n\n"
            f"<b>Symbol :</b> <code>{_esc(symbol)}</code>\n"
            f"<b>Side   :</b> <b>{_esc(side.upper())}</b>\n"
            f"<b>Qty    :</b> <code>{quantity:.4f}</code>\n"
            f"<b>Type   :</b> {_esc(order_type)}\n"
            f"<b>Price  :</b> {price_str}\n"
            f"<b>ID     :</b> <code>{_esc(tid_short)}</code>\n"
            f"\n<i>{_ts_short()}</i>"
        )

    def notify_circuit_breaker(
        self,
        level:   str,
        reason:  str,
        nav:     float,
        dry_run: bool = False,
    ) -> None:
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

    def notify_daily_summary(
        self,
        nav:          float,
        pnl_today:    float,
        pnl_pct:      float,
        regime:       str,
        positions:    List[str],
        daily_trades: int,
        dry_run:      bool = False,
    ) -> None:
        sign     = "+" if pnl_today >= 0 else ""
        pnl_icon = "🟢" if pnl_today >= 0 else "🔴"
        date_str = datetime.date.today().strftime("%Y-%m-%d")
        pos_lines = (
            "\n".join(f"  • <code>{_esc(p)}</code>" for p in positions)
            or "  <i>—</i>"
        )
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
        )

    def notify_error(
        self,
        error_type:    str,
        message:       str,
        traceback_str: str = "",
    ) -> None:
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

    # ── Private — proactive send ──────────────────────────────────────────────

    def _send(self, text: str) -> None:
        """Schedule a send on the Application's event loop (non-blocking)."""
        if not self._enabled or self._loop is None or self._app is None:
            return
        asyncio.run_coroutine_threadsafe(self._send_async(text), self._loop)

    async def _send_async(self, text: str) -> None:
        try:
            await self._app.bot.send_message(
                chat_id    = self._chat_id,
                text       = text,
                parse_mode = "HTML",
            )
        except Exception as exc:
            logger.warning("Telegram send error: %s", exc)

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
        from telegram.ext import Application, CommandHandler

        app = Application.builder().token(self._token).build()
        self._app = app

        app.add_handler(CommandHandler("help",      self._cmd_help))
        app.add_handler(CommandHandler("status",    self._cmd_status))
        app.add_handler(CommandHandler("positions", self._cmd_positions))
        app.add_handler(CommandHandler("regime",    self._cmd_regime))
        app.add_handler(CommandHandler("dashboard", self._cmd_dashboard))
        app.add_handler(CommandHandler("pause",     self._cmd_pause))
        app.add_handler(CommandHandler("resume",    self._cmd_resume))

        await app.initialize()
        await app.start()
        await app.updater.start_polling(drop_pending_updates=True)

        self._stop_event = asyncio.Event()
        await self._stop_event.wait()   # block until stop() is called

        await app.updater.stop()
        await app.stop()
        await app.shutdown()

    # ── Command handlers ──────────────────────────────────────────────────────

    async def _cmd_help(self, update, context) -> None:
        await update.message.reply_text(
            "🤖 <b>regime-trader commands</b>\n\n"
            "/status       — NAV, P&amp;L, regime, circuit breaker\n"
            "/positions    — open positions with P&amp;L per symbol\n"
            "/regime       — HMM regime + last 5 transitions\n"
            "/dashboard    — web dashboard URL + status summary\n"
            "/pause        — suspend signal generation\n"
            "/resume       — re-enable signal generation\n"
            "/help         — this message",
            parse_mode="HTML",
        )

    async def _cmd_status(self, update, context) -> None:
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
        nav      = float(state.get("nav",          0.0))
        pnl      = float(state.get("pnl_today",    0.0))
        pnl_pct  = float(state.get("pnl_pct",      0.0))
        regime   = str(state.get("regime",         "UNKNOWN"))
        cb_level = str(state.get("cb_level",       "NORMAL"))
        trades   = int(state.get("daily_trades",   0))
        mode     = str(state.get("mode",           "?"))
        paused   = bool(state.get("signals_paused", False))

        sign      = "+" if pnl >= 0 else ""
        pnl_icon  = "🟢" if pnl >= 0 else "🔴"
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
            f"{pnl_icon} <i>{_ts_utc()}</i>"
        )

    async def _cmd_positions(self, update, context) -> None:
        state = self._safe_state()
        if state is None:
            await update.message.reply_text("⚠️ Bot state not available yet.")
            return

        positions: list = state.get("positions_detail", [])
        if not positions:
            await update.message.reply_text(
                "📭 <b>No open positions.</b>", parse_mode="HTML"
            )
            return

        lines: List[str] = []
        for p in positions:
            sym   = _esc(p.get("symbol", "?"))
            qty   = float(p.get("qty",              0.0))
            unpl  = float(p.get("unrealised_pl",    0.0))
            pct   = float(p.get("unrealised_pl_pct", 0.0))
            reg   = _esc(p.get("regime_at_entry",   "?"))
            icon  = "🟢" if unpl >= 0 else "🔴"
            sign  = "+" if unpl >= 0 else ""
            lines.append(
                f"{icon} <code>{sym:<6}</code>  "
                f"qty={qty:.3f}  "
                f"P&amp;L: <b>{sign}${unpl:,.2f}</b> ({sign}{pct:.1%})\n"
                f"       entry regime: <code>{reg}</code>"
            )

        await update.message.reply_text(
            f"📂 <b>Open Positions ({len(positions)})</b>\n\n"
            + "\n\n".join(lines)
            + f"\n\n<i>{_ts_utc()}</i>",
            parse_mode="HTML",
        )

    async def _cmd_regime(self, update, context) -> None:
        state = self._safe_state()
        if state is None:
            await update.message.reply_text("⚠️ Bot state not available yet.")
            return

        regime  = str(state.get("regime",       "UNKNOWN"))
        prob    = float(state.get("regime_prob", 0.0))
        history = list(state.get("regime_history", []))[-5:]

        nr_up = regime.upper()
        icon = (
            "🔴" if any(k in nr_up for k in ("HIGH", "BEAR", "CRASH", "STRESS"))
            else "🟢" if any(k in nr_up for k in ("LOW", "BULL", "CALM"))
            else "🟡"
        )

        hist_block = ""
        if history:
            rows = "\n".join(
                f"  {str(h.get('timestamp',''))[:16]}  →  {_esc(h.get('regime','?'))}"
                f"  (p={float(h.get('prob', 0)):.0%})"
                for h in reversed(history)
            )
            hist_block = f"\n\n<b>Last transitions:</b>\n<pre>{rows}</pre>"

        await update.message.reply_text(
            f"🧠 <b>HMM Regime</b>\n\n"
            f"{icon} <b>{_esc(regime)}</b>  —  probability: {prob:.1%}"
            f"{hist_block}\n\n"
            f"<i>{_ts_short()}</i>",
            parse_mode="HTML",
        )

    async def _cmd_dashboard(self, update, context) -> None:
        """Web dashboard URL + the /status summary."""
        if not bool(self._web_cfg.get("enabled", False)):
            await update.message.reply_text(
                "🖥 <b>Web dashboard</b>\n\n"
                "Web dashboard non attiva — it is disabled in settings.yaml "
                "(<code>monitoring.web_dashboard.enabled</code>).\n\n"
                "Start it with <code>python main.py --web-dashboard</code>.",
                parse_mode="HTML",
            )
            return

        url       = self._dashboard_url()
        reachable = self._probe_dashboard(url)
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
        )

    async def _cmd_pause(self, update, context) -> None:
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

    # ── Private — helpers ─────────────────────────────────────────────────────

    def _dashboard_url(self) -> str:
        """Browsable dashboard URL from config (public_url wins when set)."""
        public = str(self._web_cfg.get("public_url", "") or "").strip()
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
        return bool(
            os.environ.get("DASHBOARD_AUTH_TOKEN", "").strip()
            or str(self._web_cfg.get("auth_token", "") or "").strip()
        )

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
                    nav          = float(state.get("nav",          0.0)),
                    pnl_today    = float(state.get("pnl_today",    0.0)),
                    pnl_pct      = float(state.get("pnl_pct",      0.0)),
                    regime       = str(state.get("regime",         "UNKNOWN")),
                    positions    = list(state.get("positions",     [])),
                    daily_trades = int(state.get("daily_trades",   0)),
                    dry_run      = bool(state.get("dry_run",       False)),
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
