"""
tests/test_telegram.py
======================
Unit tests for the Telegram layer: position alerts, the dashboard panel and
the chart renderers.

Test scope
----------
Trade events (broker/position_tracker.py)
  TG-01  A buy from flat emits OPEN with qty, price and notional
  TG-02  A buy into an existing position emits ADD with the new average
  TG-03  A partial sell emits REDUCE with realised P&L and the shares left
  TG-04  A full sell emits CLOSE with realised P&L %, entry basis and metadata
         captured before the position is deleted
  TG-05  A sell with nothing held emits nothing
  TG-06  A raising callback never breaks fill processing
  TG-07  Cumulative partial fills are not double-counted into the event

Alert formatting (monitoring/telegram_notifier.py)
  TG-08  OPEN renders entry, notional and the stop with its risk %
  TG-09  CLOSE renders PROFIT / LOSS with signed P&L in $ and %
  TG-10  REDUCE renders the remaining share count
  TG-11  Dry-run marks the message
  TG-12  An unknown event kind renders nothing (no message is sent)
  TG-13  Symbols and regimes are HTML-escaped

Alert gating
  TG-14  monitoring.telegram.enabled=false disables the notifier
  TG-15  alerts.positions=false suppresses position alerts only

Authorization
  TG-16  Commands from another chat are refused
  TG-17  With no chat id configured every chat is allowed (disabled notifier)

Panel renderers
  TG-18  Overview renders NAV, P&L, regime and the paused / stale banners
  TG-19  Positions lists each symbol and the unrealised total; empty → notice
  TG-20  Risk renders drawdown usage against the configured limits
  TG-21  Events renders newest first
  TG-22  An unavailable payload renders a warning, never an exception
  TG-23  payload_from_bot_state maps a live state dict into the payload shape
  TG-24  The panel prefers the snapshot file and falls back to the callback

Charts (monitoring/telegram_charts.py)
  TG-25  sparkline resamples, scales, and survives a flat series
  TG-26  Text blocks stand in for both charts when PNG is unavailable
  TG-27  Without matplotlib the renderers return None instead of raising
  TG-28  progress_bar clamps out-of-range fractions

Dry-run mirror (main.py)
  TG-29  A simulated buy then sell emits OPEN then CLOSE with realised P&L
  TG-30  A simulated sell with no simulated position emits nothing
"""

from __future__ import annotations

import asyncio
import datetime
import json
from pathlib import Path

import pytest

from broker.position_tracker import (
    TRADE_ADD,
    TRADE_CLOSE,
    TRADE_OPEN,
    TRADE_REDUCE,
    PositionTracker,
    TradeEvent,
)
from monitoring import telegram_charts as tc
from monitoring.telegram_notifier import (
    TelegramNotifier,
    payload_from_bot_state,
    render_events,
    render_overview,
    render_positions,
    render_regime,
    render_risk,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _StubClient:
    """PositionTracker only stores the client until a REST/stream call."""


def _tracker() -> PositionTracker:
    return PositionTracker(_StubClient(), {})


def _collect(tracker: PositionTracker) -> list:
    events: list = []
    tracker.set_trade_event_callback(events.append)
    return events


def _fill(symbol: str, side: str, qty: float, price: float, order_id: str = "") -> dict:
    return {
        "symbol":           symbol,
        "side":             side,
        "qty":              qty,
        "filled_qty":       qty,
        "filled_avg_price": price,
        "event":            "fill",
        "order_id":         order_id,
    }


def _event(kind: str, **extra) -> TradeEvent:
    base = dict(
        kind=kind, symbol="SPY", side="buy" if kind in (TRADE_OPEN, TRADE_ADD) else "sell",
        qty=10.0, price=500.0, notional=5000.0,
    )
    base.update(extra)
    return TradeEvent(**base)


def _payload(**extra) -> dict:
    base = {
        "available":   True,
        "age_seconds": 12.0,
        "stale":       False,
        "mode":        "PAPER",
        "regime":      {"name": "LOW_VOL_BULL", "probability": 0.82,
                        "stability_bars": 4, "flicker_count": 1,
                        "flicker_window": 20, "history": []},
        "portfolio":   {"nav": 100_500.0, "cash": 40_000.0, "pnl_today": 500.0,
                        "pnl_pct": 0.005, "exposure_pct": 0.6, "leverage": 1.1,
                        "peak_equity": 101_000.0, "daily_open_equity": 100_000.0,
                        "weekly_open_equity": 99_000.0, "gross_exposure": 60_000.0},
        "positions":   [],
        "risk":        {"cb_level": "NONE", "daily_dd_pct": -0.01,
                        "daily_dd_limit_pct": 0.03, "weekly_dd_pct": 0.0,
                        "weekly_dd_limit_pct": 0.07, "peak_dd_pct": 0.0,
                        "peak_dd_limit_pct": 0.10},
        "trading":     {"daily_trades": 3, "max_daily_trades": 20,
                        "signals_paused": False, "bar_count": 42},
        "events":      [],
    }
    base.update(extra)
    return base


def _position_row(symbol: str = "SPY", **extra) -> dict:
    row = {
        "symbol": symbol, "qty": 10.0, "avg_entry_price": 500.0,
        "current_price": 510.0, "market_value": 5100.0,
        "unrealised_pl": 100.0, "unrealised_pl_pct": 0.02,
        "stop_price": 480.0, "weight_pct": 0.05,
        "regime_at_entry": "LOW_VOL_BULL", "holding_bars": 7,
    }
    row.update(extra)
    return row


# ---------------------------------------------------------------------------
# TG-01 … TG-07  Trade events
# ---------------------------------------------------------------------------

class TestTradeEvents:

    def test_buy_from_flat_emits_open(self):
        """TG-01."""
        tracker = _tracker()
        events  = _collect(tracker)

        tracker.on_fill(_fill("SPY", "buy", 10.0, 500.0))

        assert len(events) == 1
        ev = events[0]
        assert (ev.kind, ev.symbol, ev.side) == (TRADE_OPEN, "SPY", "buy")
        assert ev.qty == 10.0 and ev.price == 500.0
        assert ev.notional == pytest.approx(5000.0)
        assert ev.position_qty == 10.0
        assert ev.avg_entry_price == 500.0
        assert ev.realised_pl == 0.0

    def test_buy_into_position_emits_add_with_new_average(self):
        """TG-02."""
        tracker = _tracker()
        tracker.on_fill(_fill("SPY", "buy", 10.0, 500.0, "o1"))
        events = _collect(tracker)

        tracker.on_fill(_fill("SPY", "buy", 10.0, 520.0, "o2"))

        assert len(events) == 1
        ev = events[0]
        assert ev.kind == TRADE_ADD
        assert ev.qty == 10.0
        assert ev.position_qty == 20.0
        assert ev.avg_entry_price == pytest.approx(510.0)

    def test_partial_sell_emits_reduce(self):
        """TG-03."""
        tracker = _tracker()
        tracker.on_fill(_fill("SPY", "buy", 10.0, 500.0, "o1"))
        events = _collect(tracker)

        tracker.on_fill(_fill("SPY", "sell", 4.0, 550.0, "o2"))

        ev = events[0]
        assert ev.kind == TRADE_REDUCE
        assert ev.qty == 4.0
        assert ev.position_qty == pytest.approx(6.0)
        assert ev.realised_pl == pytest.approx(200.0)      # (550−500) × 4
        assert ev.realised_pl_pct == pytest.approx(0.10)   # 200 / (4 × 500)
        assert ev.is_profit is True
        assert "SPY" in tracker.positions               # still open

    def test_full_sell_emits_close_with_pre_delete_metadata(self):
        """TG-04."""
        tracker = _tracker()
        tracker.on_fill(_fill("SPY", "buy", 10.0, 500.0, "o1"))
        tracker.set_stop_price("SPY", 480.0)
        tracker.set_regime_at_entry("SPY", "LOW_VOL_BULL")
        tracker.increment_holding_bars("SPY")
        events = _collect(tracker)

        tracker.on_fill(_fill("SPY", "sell", 10.0, 450.0, "o2"))

        ev = events[0]
        assert ev.kind == TRADE_CLOSE
        assert ev.position_qty == 0.0
        assert ev.avg_entry_price == 500.0                # basis of the closed lot
        assert ev.realised_pl == pytest.approx(-500.0)
        assert ev.realised_pl_pct == pytest.approx(-0.10)
        assert ev.realised_pl_today == pytest.approx(-500.0)
        assert ev.is_profit is False
        assert ev.stop_price == 480.0
        assert ev.regime_at_entry == "LOW_VOL_BULL"
        assert ev.holding_bars == 1
        assert ev.holding_seconds is not None
        assert "SPY" not in tracker.positions             # gone by now

    def test_sell_without_position_emits_nothing(self):
        """TG-05."""
        tracker = _tracker()
        events  = _collect(tracker)

        tracker.on_fill(_fill("SPY", "sell", 5.0, 500.0))

        assert events == []

    def test_callback_error_does_not_break_fills(self):
        """TG-06."""
        tracker = _tracker()
        seen: list = []

        def _boom(_event):
            raise RuntimeError("notifier down")

        tracker.set_trade_event_callback(_boom)
        tracker.set_trade_event_callback(seen.append)

        tracker.on_fill(_fill("SPY", "buy", 10.0, 500.0))

        assert tracker.positions["SPY"].qty == 10.0        # book still updated
        assert len(seen) == 1                              # later callbacks still run

    def test_cumulative_partial_fills_are_not_double_counted(self):
        """TG-07: Alpaca reports cumulative totals per order."""
        tracker = _tracker()
        events  = _collect(tracker)

        first = _fill("SPY", "buy", 4.0, 500.0, "same-order")
        first["event"] = "partial_fill"
        tracker.on_fill(first)

        second = _fill("SPY", "buy", 10.0, 510.0, "same-order")   # cumulative
        tracker.on_fill(second)

        assert [e.kind for e in events] == [TRADE_OPEN, TRADE_ADD]
        assert events[1].qty == pytest.approx(6.0)                # increment only
        assert tracker.positions["SPY"].qty == pytest.approx(10.0)


# ---------------------------------------------------------------------------
# TG-08 … TG-13  Alert formatting
# ---------------------------------------------------------------------------

class TestAlertFormatting:

    def test_open_message(self):
        """TG-08."""
        text = TelegramNotifier.format_trade_event(
            _event(TRADE_OPEN, price=500.0, notional=5000.0, stop_price=480.0,
                   regime_at_entry="LOW_VOL_BULL")
        )
        assert "Position OPENED" in text and "SPY" in text
        assert "$500.0000" in text
        assert "$5,000.00" in text
        assert "$480.00" in text and "-4.00%" in text      # stop distance
        assert "LOW_VOL_BULL" in text

    def test_close_profit_and_loss(self):
        """TG-09."""
        win = TelegramNotifier.format_trade_event(
            _event(TRADE_CLOSE, price=550.0, notional=5500.0,
                   avg_entry_price=500.0, realised_pl=500.0,
                   realised_pl_pct=0.10, realised_pl_today=500.0)
        )
        assert "PROFIT" in win and "🟢" in win
        assert "+$500.00" in win and "+10.00%" in win

        loss = TelegramNotifier.format_trade_event(
            _event(TRADE_CLOSE, price=450.0, notional=4500.0,
                   avg_entry_price=500.0, realised_pl=-500.0,
                   realised_pl_pct=-0.10, realised_pl_today=-500.0)
        )
        assert "LOSS" in loss and "🔴" in loss
        assert "-$500.00" in loss and "-10.00%" in loss

    def test_reduce_shows_remaining_shares(self):
        """TG-10."""
        text = TelegramNotifier.format_trade_event(
            _event(TRADE_REDUCE, qty=4.0, price=550.0, notional=2200.0,
                   position_qty=6.0, avg_entry_price=500.0,
                   realised_pl=200.0, realised_pl_pct=0.10)
        )
        assert "Position REDUCED" in text
        assert "6.0000" in text

    def test_dry_run_is_marked(self):
        """TG-11."""
        text = TelegramNotifier.format_trade_event(_event(TRADE_OPEN), dry_run=True)
        assert "DRY-RUN" in text

    def test_unknown_kind_renders_nothing(self):
        """TG-12."""
        assert TelegramNotifier.format_trade_event(_event("SOMETHING")) == ""

        sent: list = []
        notifier = TelegramNotifier()
        notifier._enabled = True
        notifier._send = sent.append           # type: ignore[assignment]
        notifier.notify_trade_event(_event("SOMETHING"))
        assert sent == []

    def test_html_is_escaped(self):
        """TG-13."""
        text = TelegramNotifier.format_trade_event(
            _event(TRADE_OPEN, symbol="<b>X</b>", regime_at_entry="A&B")
        )
        assert "&lt;b&gt;X&lt;/b&gt;" in text
        assert "A&amp;B" in text


# ---------------------------------------------------------------------------
# TG-14 … TG-15  Alert gating
# ---------------------------------------------------------------------------

class TestAlertGating:

    def test_config_switch_disables_the_notifier(self):
        """TG-14."""
        notifier = TelegramNotifier("token", "12345")
        notifier._enabled = True               # pretend python-telegram-bot is present
        notifier.set_config({"monitoring": {"telegram": {"enabled": False}}})
        assert notifier.enabled is False

    def test_position_alerts_can_be_switched_off(self):
        """TG-15."""
        sent: list = []
        notifier = TelegramNotifier()
        notifier._enabled = True
        notifier._send = sent.append           # type: ignore[assignment]
        notifier.set_config(
            {"monitoring": {"telegram": {"alerts": {"positions": False}}}}
        )

        notifier.notify_trade_event(_event(TRADE_OPEN))
        assert sent == []

        notifier.notify_signal("SPY", "BUY", 0.1, 1.0, "LOW_VOL_BULL")
        assert len(sent) == 1                  # other families untouched


# ---------------------------------------------------------------------------
# TG-16 … TG-17  Authorization
# ---------------------------------------------------------------------------

class _FakeMessage:
    def __init__(self) -> None:
        self.replies: list = []

    async def reply_text(self, text, **kwargs):
        self.replies.append(text)


class _FakeChat:
    def __init__(self, chat_id) -> None:
        self.id = chat_id


class _FakeUpdate:
    def __init__(self, chat_id=None) -> None:
        self.message = _FakeMessage()
        self.effective_chat = _FakeChat(chat_id) if chat_id is not None else None


class TestAuthorization:

    def test_other_chats_are_refused(self):
        """TG-16."""
        notifier = TelegramNotifier("token", "12345")
        assert notifier._chat_allowed("12345") is True
        assert notifier._chat_allowed(12345) is True
        assert notifier._chat_allowed("99999") is False

        update = _FakeUpdate(chat_id=99999)
        asyncio.run(notifier._cmd_status(update, None))
        assert len(update.message.replies) == 1
        assert "another chat" in update.message.replies[0]

        allowed = _FakeUpdate(chat_id=12345)
        asyncio.run(notifier._cmd_status(allowed, None))
        assert "Bot state not available" in allowed.message.replies[0]

    def test_no_configured_chat_allows_everything(self):
        """TG-17: the notifier cannot send anything in that state anyway."""
        notifier = TelegramNotifier()
        assert notifier._chat_allowed("whoever") is True

        update = _FakeUpdate(chat_id=42)
        asyncio.run(notifier._cmd_ping(update, None))
        assert "pong" in update.message.replies[0]


# ---------------------------------------------------------------------------
# Dashboard URL resolution
# ---------------------------------------------------------------------------

class TestDashboardUrl:
    """A tailnet hostname identifies the machine it runs on, so it belongs in
    .env — not in the settings file that gets committed."""

    def test_env_wins_over_settings(self, monkeypatch):
        notifier = TelegramNotifier()
        notifier._web_cfg = {"public_url": "https://from-settings.example"}
        monkeypatch.setenv("DASHBOARD_PUBLIC_URL", "https://from-env.example")

        assert notifier._dashboard_url() == "https://from-env.example"

    def test_settings_used_when_env_is_unset(self, monkeypatch):
        notifier = TelegramNotifier()
        notifier._web_cfg = {"public_url": "https://from-settings.example"}
        monkeypatch.delenv("DASHBOARD_PUBLIC_URL", raising=False)

        assert notifier._dashboard_url() == "https://from-settings.example"

    def test_falls_back_to_host_and_port(self, monkeypatch):
        notifier = TelegramNotifier()
        notifier._web_cfg = {"public_url": "", "host": "127.0.0.1", "port": 8899}
        monkeypatch.setenv("DASHBOARD_PUBLIC_URL", "   ")

        assert notifier._dashboard_url() == "http://127.0.0.1:8899"


# ---------------------------------------------------------------------------
# TG-18 … TG-24  Panel renderers
# ---------------------------------------------------------------------------

class TestPanelRenderers:

    def test_overview(self):
        """TG-18."""
        text = render_overview(_payload())
        assert "Overview" in text
        assert "100,500.00" in text
        assert "LOW_VOL_BULL" in text
        assert "3/20" in text
        assert "PAUSED" not in text and "stale" not in text

        loud = render_overview(_payload(
            stale=True,
            trading={"daily_trades": 0, "max_daily_trades": 20,
                     "signals_paused": True, "bar_count": 0},
        ))
        assert "PAUSED" in loud and "stale" in loud

    def test_positions(self):
        """TG-19."""
        empty = render_positions(_payload())
        assert "No open positions" in empty

        text = render_positions(_payload(positions=[
            _position_row("SPY"),
            _position_row("QQQ", unrealised_pl=-40.0, unrealised_pl_pct=-0.01),
        ]))
        assert "SPY" in text and "QQQ" in text
        assert "Open Positions (2)" in text
        assert "+$60.00" in text               # unrealised total

    def test_risk(self):
        """TG-20."""
        text = render_risk(_payload())
        assert "Circuit Breaker" in text
        assert "1.00% /  3.00%" in text
        assert "█" in text or "░" in text

    def test_events_newest_first(self):
        """TG-21."""
        text = render_events(_payload(events=[
            {"time": "2026-08-09T14:00:00", "kind": "order",    "text": "BUY SPY"},
            {"time": "2026-08-09T14:05:00", "kind": "position", "text": "CLOSE SPY"},
        ]))
        assert text.index("CLOSE SPY") < text.index("BUY SPY")

    def test_unavailable_payload_renders_a_warning(self):
        """TG-22."""
        payload = {"available": False, "message": "Waiting for state snapshot"}
        for renderer in (render_overview, render_positions,
                         render_regime, render_risk, render_events):
            text = renderer(payload)
            assert "⚠️" in text

    def test_payload_from_bot_state(self):
        """TG-23."""
        payload = payload_from_bot_state({
            "nav": 100_000.0, "pnl_today": -120.0, "pnl_pct": -0.0012,
            "regime": "HIGH_VOL_BEAR", "regime_prob": 0.61, "cb_level": "NONE",
            "mode": "DRY-RUN", "signals_paused": True, "daily_trades": 2,
            "positions_detail": [{"symbol": "SPY", "qty": 3.0,
                                  "unrealised_pl": -12.0}],
        })
        assert payload["available"] is True
        assert payload["portfolio"]["nav"] == 100_000.0
        assert payload["regime"]["name"] == "HIGH_VOL_BEAR"
        assert payload["positions"][0]["symbol"] == "SPY"
        assert render_overview(payload).count("DRY-RUN") == 1

    def test_panel_prefers_snapshot_then_falls_back(self, tmp_path, monkeypatch):
        """TG-24."""
        from monitoring import web_dashboard as wd

        snapshot = tmp_path / "state_snapshot.json"
        snapshot.write_text(json.dumps({
            "saved_at":       datetime.datetime.now().isoformat(),
            "total_nav":      123_456.0,
            "current_regime": "MID_VOL_NEUTRAL",
        }), encoding="utf-8")
        # The notifier imports load_snapshot lazily, so patching the module
        # attribute is enough — no path plumbing through the notifier.
        read = wd.load_snapshot
        monkeypatch.setattr(wd, "load_snapshot", lambda *a, **kw: read(snapshot))

        notifier = TelegramNotifier()
        notifier.set_state_callback(lambda: {"nav": 1.0, "regime": "FROM_CALLBACK"})

        payload = notifier._panel_payload()
        assert payload["portfolio"]["nav"] == 123_456.0

        monkeypatch.setattr(wd, "load_snapshot", lambda *a, **kw: (None, "missing"))
        payload = notifier._panel_payload()
        assert payload["regime"]["name"] == "FROM_CALLBACK"

        notifier.set_state_callback(None)
        assert notifier._panel_payload()["available"] is False


# ---------------------------------------------------------------------------
# TG-25 … TG-28  Charts
# ---------------------------------------------------------------------------

class TestCharts:

    def test_sparkline(self):
        """TG-25."""
        assert tc.sparkline([]) == ""
        assert tc.sparkline([100.0, 100.0, 100.0]) == "▅▅▅"      # flat, no div/0

        line = tc.sparkline([1.0, 2.0, 3.0])
        assert line[0] == "▁" and line[-1] == "█"
        assert len(tc.sparkline(list(range(1, 500)), width=20)) == 20

    def test_text_blocks(self):
        """TG-26."""
        points = [{"nav": 100.0}, {"nav": 110.0}]
        block  = tc.equity_text_block(points)
        assert "+$10.00" in block and "+10.00%" in block
        assert "Not enough history" in tc.equity_text_block([{"nav": 100.0}])

        bars = [
            {"timestamp": "2026-08-08", "open": 10, "high": 12, "low": 9,  "close": 11},
            {"timestamp": "2026-08-09", "open": 11, "high": 13, "low": 10, "close": 12},
        ]
        candles = tc.candles_text_block(bars, "SPY", timeframe="1Day")
        assert "SPY" in candles and "1Day" in candles
        assert "No bars exported yet" in tc.candles_text_block([], "SPY")

    def test_renderers_degrade_without_matplotlib(self, monkeypatch):
        """TG-27."""
        monkeypatch.setattr(tc, "matplotlib_available", lambda: False)
        points = [{"nav": 100.0}, {"nav": 110.0}]
        bars   = [{"open": 1, "high": 2, "low": 1, "close": 2}] * 3

        assert tc.render_equity_png(points) is None
        assert tc.render_candles_png(bars, "SPY") is None
        assert tc.render_dashboard_png(_payload(), points) is None

    def test_progress_bar_clamps(self):
        """TG-28."""
        assert tc.progress_bar(-1.0, width=4) == "░░░░"
        assert tc.progress_bar(2.0,  width=4) == "████"
        assert tc.progress_bar(0.5,  width=4) == "██░░"


# ---------------------------------------------------------------------------
# TG-29 … TG-30  Dry-run mirror
# ---------------------------------------------------------------------------

class _SimRecord:
    """The fields _emit_dry_run_trade_event reads off an OrderRecord."""

    def __init__(self, symbol, side, quantity, price, stop_price=None) -> None:
        self.symbol           = symbol
        self.side             = side
        self.quantity         = quantity
        self.filled_avg_price = price
        self.stop_price       = stop_price


class TestDryRunMirror:

    @pytest.fixture(autouse=True)
    def _isolate_trade_log(self, monkeypatch, tmp_path):
        """
        Keep synthetic fills out of the real account's trade history.

        ``_on_trade_event`` appends every CLOSE/REDUCE to
        ``logs/trade_log.jsonl``, which ``/api/trades`` then aggregates into a
        live win rate.  The writer resolves its path from a default argument
        bound at import time, so the function is wrapped rather than the path
        constant — without this the simulated $500 win below shows up on the
        dashboard as a real one.
        """
        from monitoring import web_dashboard as wd
        real = wd.append_trade
        monkeypatch.setattr(
            wd, "append_trade",
            lambda record, **_kw: real(record, path=tmp_path / "trade_log.jsonl"),
        )

    @pytest.fixture
    def trader(self):
        import main as main_mod
        return main_mod.LiveTrader(
            {"broker": {"paper_trading": True, "symbols": ["SPY"]},
             "hmm": {}, "strategy": {}, "risk": {}},
            dry_run=True,
        )

    def test_simulated_buy_then_sell(self, trader):
        """TG-29."""
        seen: list = []
        trader.telegram.notify_trade_event = lambda ev, dry_run=False: seen.append(ev)

        trader._emit_dry_run_trade_event(
            _SimRecord("SPY", "buy", 10.0, 500.0, stop_price=480.0), 500.0
        )
        trader._emit_dry_run_trade_event(
            _SimRecord("SPY", "sell", 10.0, 550.0), 550.0
        )

        assert [e.kind for e in seen] == [TRADE_OPEN, TRADE_CLOSE]
        close = seen[1]
        assert close.realised_pl == pytest.approx(500.0)
        assert close.realised_pl_pct == pytest.approx(0.10)
        assert close.position_qty == 0.0
        assert trader._dry_book == {}
        assert trader._dry_realised_today == pytest.approx(500.0)

    def test_simulated_sell_without_position(self, trader):
        """TG-30."""
        seen: list = []
        trader.telegram.notify_trade_event = lambda ev, dry_run=False: seen.append(ev)

        trader._emit_dry_run_trade_event(_SimRecord("SPY", "sell", 5.0, 500.0), 500.0)

        assert seen == []
