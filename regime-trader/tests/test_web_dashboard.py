"""
tests/test_web_dashboard.py
===========================
Unit tests for :mod:`monitoring.web_dashboard` — the read-only browser
dashboard and JSON API served by ``python main.py --web-dashboard``.

Test scope
----------
Snapshot parsing
  WD-01  Missing snapshot file → ("missing") payload, no exception
  WD-02  Corrupt / truncated JSON → ("corrupt") payload, no exception
  WD-03  Non-dict JSON payload → treated as corrupt
  WD-04  Legacy snapshot (pre-web-dashboard keys only) still renders
  WD-05  Enriched snapshot maps into regime/portfolio/risk/positions blocks
  WD-06  Staleness flag driven by saved_at age

Health endpoint
  WD-07  Fresh snapshot during market hours → 200
  WD-08  Stale snapshot during market hours → 503
  WD-09  Missing snapshot while the market is closed → 200 (not enforced)

Configuration & auth
  WD-10  Non-loopback host without a token is refused at start-up
  WD-11  DASHBOARD_AUTH_TOKEN overrides settings.yaml
  WD-12  No token configured → endpoints open
  WD-13  Token configured → 401 without it, 200 with header or query param
  WD-14  /healthz stays reachable without a token
  WD-15  Reported URL honours public_url / non-bindable hosts

History log
  WD-16  append_history writes one JSON line per call
  WD-17  Records older than the retention window are pruned
  WD-18  Corrupt lines are skipped by the reader
  WD-19  session_history filters on session_start, falling back to full log

Telegram /dashboard
  WD-20  URL resolution (public_url, wildcard host, bad port)
  WD-21  Disabled dashboard → "web dashboard non attiva"
  WD-22  Enabled + unreachable → URL plus a not-running warning
  WD-23  The notifier never imports FastAPI

Snapshot round-trip (LiveTrader → file → dashboards)
  WD-24  _save_snapshot_now() keeps every legacy key and adds the new ones
  WD-25  The written snapshot renders identically in the web payload and in
         the Rich dashboard (--dashboard), and appends one history point
  WD-26  Snapshot writing survives a broken position tracker

OHLC bars (state_bars.json → /api/bars)
  WD-27  Missing / corrupt / malformed bar export is reported, not raised
  WD-28  Symbol selection: explicit, primary fallback, unknown symbol
  WD-29  /api/bars honours the token and returns candles + symbol list
  WD-30  _save_bars_now() exports the tail of every non-empty bar buffer

Feed staleness (LiveTrader._check_feed_health shares the market-hours gate)
  WD-31  A stale gap during market hours warns once and clears the flag
  WD-32  The same gap out of hours is ignored — no bar is expected
  WD-33  The flag recovers once bars flow again inside market hours
"""

from __future__ import annotations

import datetime
import json
import os
import re
from pathlib import Path

import pytest

from monitoring import web_dashboard as wd


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _snapshot(saved_at: datetime.datetime, **extra) -> dict:
    """Minimal legacy-format snapshot; *extra* adds the enriched keys."""
    base = {
        "saved_at":           saved_at.isoformat(),
        "session_start":      (saved_at - datetime.timedelta(hours=2)).isoformat(),
        "current_regime":     "LOW_VOL_BULL",
        "daily_trades":       3,
        "trading_date":       str(saved_at.date()),
        "daily_open_equity":  100_000.0,
        "weekly_open_equity": 99_000.0,
        "peak_equity":        101_000.0,
        "last_train_date":    str(saved_at.date()),
        "regime_history":     [],
        "dry_run":            False,
        "total_nav":          100_500.0,
        "open_positions":     ["SPY", "QQQ"],
    }
    base.update(extra)
    return base


def _write(path: Path, snap: dict) -> Path:
    path.write_text(json.dumps(snap), encoding="utf-8")
    return path


# A Wednesday 14:00 UTC = 10:00 ET → inside regular trading hours.
MARKET_OPEN_UTC   = datetime.datetime(2026, 3, 4, 15, 0, 0)
# Saturday → market closed.
MARKET_CLOSED_UTC = datetime.datetime(2026, 3, 7, 15, 0, 0)


# ---------------------------------------------------------------------------
# WD-01 … WD-06  Snapshot parsing
# ---------------------------------------------------------------------------

class TestSnapshotParsing:

    def test_missing_snapshot_is_reported_not_raised(self, tmp_path):
        """WD-01: absent file → error='missing' and an 'available': False payload."""
        snap, err = wd.load_snapshot(tmp_path / "nope.json")
        assert snap is None and err == "missing"

        payload = wd.build_state_payload(snap, err)
        assert payload["available"] is False
        assert payload["error"] == "missing"
        assert "Waiting for state snapshot" in payload["message"]

    def test_corrupt_snapshot_is_reported_not_raised(self, tmp_path):
        """WD-02: half-written JSON must not take the dashboard down."""
        path = tmp_path / "state_snapshot.json"
        path.write_text('{"saved_at": "2026-01-01T00:00:00", "total_nav": 10', encoding="utf-8")

        snap, err = wd.load_snapshot(path)
        assert snap is None and err == "corrupt"

        payload = wd.build_state_payload(snap, err)
        assert payload["available"] is False
        assert payload["error"] == "corrupt"

    def test_non_dict_json_is_corrupt(self, tmp_path):
        """WD-03: a JSON list is not a snapshot."""
        path = tmp_path / "state_snapshot.json"
        path.write_text("[1, 2, 3]", encoding="utf-8")
        snap, err = wd.load_snapshot(path)
        assert snap is None and err == "corrupt"

    def test_legacy_snapshot_still_renders(self, tmp_path):
        """WD-04: a pre-web-dashboard snapshot yields defaults, never KeyError."""
        now  = wd.utcnow()
        snap = _snapshot(now)
        payload = wd.build_state_payload(snap, None, now=now)

        assert payload["available"] is True
        assert payload["regime"]["name"] == "LOW_VOL_BULL"
        assert payload["regime"]["probability"] == 0.0
        assert payload["portfolio"]["nav"] == 100_500.0
        assert payload["risk"]["cb_level"] == "NONE"
        assert payload["risk"]["daily_dd_limit_pct"] == 0.03
        assert payload["mode"] == "PAPER"
        # Symbols-only fallback: one row per open position
        assert [p["symbol"] for p in payload["positions"]] == ["SPY", "QQQ"]
        assert payload["events"] == []

    def test_enriched_snapshot_is_mapped(self, tmp_path):
        """WD-05: the additive snapshot keys land in the right payload blocks."""
        now  = wd.utcnow()
        snap = _snapshot(
            now,
            mode                   = "DRY-RUN",
            dry_run                = True,
            cb_level               = "REDUCE_DAILY",
            signals_paused         = True,
            pnl_today              = -250.0,
            pnl_pct                = -0.0025,
            gross_exposure         = 50_250.0,
            leverage               = 0.5,
            regime_prob            = 0.81,
            regime_stability_bars  = 4,
            regime_flicker_count   = 2,
            regime_flicker_window  = 20,
            max_daily_trades       = 20,
            drawdowns = {
                "daily_pct": -0.012, "daily_limit_pct": 0.03,
                "weekly_pct": -0.02, "weekly_limit_pct": 0.07,
                "peak_pct": -0.005,  "peak_limit_pct": 0.10,
            },
            positions_detail = [{
                "symbol": "SPY", "qty": 10.0, "avg_entry_price": 500.0,
                "current_price": 510.0, "market_value": 5100.0,
                "unrealised_pl": 100.0, "unrealised_pl_pct": 0.02,
                "stop_price": 480.0, "weight_pct": 0.05,
                "regime_at_entry": "LOW_VOL_BULL", "holding_bars": 7,
            }],
            recent_events = [{"time": now.isoformat(), "kind": "order", "text": "BUY SPY"}],
        )
        payload = wd.build_state_payload(snap, None, now=now)

        assert payload["mode"] == "DRY-RUN"
        assert payload["regime"]["probability"] == 0.81
        assert payload["regime"]["stability_bars"] == 4
        assert payload["risk"]["cb_level"] == "REDUCE_DAILY"
        assert payload["risk"]["weekly_dd_pct"] == -0.02
        assert payload["trading"]["signals_paused"] is True
        assert payload["portfolio"]["pnl_today"] == -250.0
        assert payload["portfolio"]["exposure_pct"] == pytest.approx(50_250.0 / 100_500.0)

        pos = payload["positions"][0]
        assert pos["symbol"] == "SPY"
        assert pos["stop_price"] == 480.0
        assert pos["weight_pct"] == 0.05
        assert payload["events"][0]["text"] == "BUY SPY"

    def test_staleness_flag(self):
        """WD-06: 'stale' flips once saved_at is older than the threshold."""
        now = wd.utcnow()
        fresh = wd.build_state_payload(_snapshot(now - datetime.timedelta(minutes=2)), None, now=now)
        old   = wd.build_state_payload(_snapshot(now - datetime.timedelta(minutes=40)), None, now=now)

        assert fresh["stale"] is False
        assert old["stale"] is True
        assert old["age_seconds"] == pytest.approx(2400, abs=5)

    def test_unparsable_saved_at_yields_unknown_age(self):
        """A garbage timestamp must not raise — age is simply unknown."""
        payload = wd.build_state_payload({"saved_at": "not-a-date", "total_nav": 1.0}, None)
        assert payload["age_seconds"] is None
        assert payload["stale"] is False


# ---------------------------------------------------------------------------
# WD-07 … WD-09  /healthz semantics
# ---------------------------------------------------------------------------

class TestHealthStatus:

    def test_fresh_snapshot_during_market_hours_is_healthy(self):
        """WD-07."""
        snap = _snapshot(MARKET_OPEN_UTC - datetime.timedelta(minutes=1))
        status, body = wd.health_status(snap, now=MARKET_OPEN_UTC)
        assert status == 200 and body["status"] == "ok"
        assert body["market_open"] is True

    def test_stale_snapshot_during_market_hours_is_unhealthy(self):
        """WD-08: older than 15 minutes with the market open → 503."""
        snap = _snapshot(MARKET_OPEN_UTC - datetime.timedelta(minutes=20))
        status, body = wd.health_status(snap, now=MARKET_OPEN_UTC)
        assert status == 503 and body["status"] == "unhealthy"

    def test_missing_snapshot_during_market_hours_is_unhealthy(self):
        """WD-08b."""
        status, _ = wd.health_status(None, now=MARKET_OPEN_UTC)
        assert status == 503

    def test_market_closed_is_always_healthy(self):
        """WD-09: no bars are expected out of hours — staleness not enforced."""
        status, body = wd.health_status(None, now=MARKET_CLOSED_UTC)
        assert status == 200 and body["market_open"] is False

    def test_is_market_hours_boundaries(self):
        """09:30–16:00 ET on weekdays only."""
        assert wd.is_market_hours(datetime.datetime(2026, 3, 4, 14, 35)) is True    # 09:35 ET
        assert wd.is_market_hours(datetime.datetime(2026, 3, 4, 14, 20)) is False   # 09:20 ET
        assert wd.is_market_hours(datetime.datetime(2026, 3, 4, 22, 0))  is False   # 17:00 ET
        assert wd.is_market_hours(datetime.datetime(2026, 3, 7, 16, 0))  is False   # Saturday


# ---------------------------------------------------------------------------
# WD-10, WD-11, WD-15  Configuration
# ---------------------------------------------------------------------------

class TestWebDashboardConfig:

    def test_public_host_without_token_is_refused(self, monkeypatch):
        """WD-10: never publish the dashboard to the LAN unauthenticated."""
        monkeypatch.delenv("DASHBOARD_AUTH_TOKEN", raising=False)
        config = {"monitoring": {"web_dashboard": {"host": "0.0.0.0", "port": 8899}}}
        with pytest.raises(ValueError, match="auth token"):
            wd.load_web_config(config)

    def test_public_host_with_token_is_allowed(self, monkeypatch):
        monkeypatch.delenv("DASHBOARD_AUTH_TOKEN", raising=False)
        config = {"monitoring": {"web_dashboard": {"host": "0.0.0.0", "auth_token": "s3cr3t"}}}
        cfg = wd.load_web_config(config)
        assert cfg.requires_auth is True and cfg.is_loopback is False

    def test_cli_host_override_is_validated_too(self, monkeypatch):
        """A --host flag cannot bypass the token requirement."""
        monkeypatch.delenv("DASHBOARD_AUTH_TOKEN", raising=False)
        with pytest.raises(ValueError):
            wd.load_web_config({}, host="192.168.1.20")

    def test_env_token_overrides_config(self, monkeypatch):
        """WD-11: DASHBOARD_AUTH_TOKEN wins over settings.yaml."""
        monkeypatch.setenv("DASHBOARD_AUTH_TOKEN", "from-env")
        config = {"monitoring": {"web_dashboard": {"auth_token": "from-yaml"}}}
        assert wd.load_web_config(config).auth_token == "from-env"

        monkeypatch.setenv("DASHBOARD_AUTH_TOKEN", "   ")
        assert wd.load_web_config(config).auth_token == "from-yaml"

    def test_defaults_are_loopback(self, monkeypatch):
        monkeypatch.delenv("DASHBOARD_AUTH_TOKEN", raising=False)
        cfg = wd.load_web_config({})
        assert cfg.host == "127.0.0.1" and cfg.port == 8899
        assert cfg.requires_auth is False

    def test_cli_port_override(self, monkeypatch):
        monkeypatch.delenv("DASHBOARD_AUTH_TOKEN", raising=False)
        config = {"monitoring": {"web_dashboard": {"port": 8899}}}
        assert wd.load_web_config(config, port=9100).port == 9100

    def test_reported_url(self, monkeypatch):
        """WD-15: 0.0.0.0 is not browsable; public_url wins when configured."""
        monkeypatch.delenv("DASHBOARD_AUTH_TOKEN", raising=False)
        assert wd.WebDashboardConfig(host="127.0.0.1", port=8899).url == "http://127.0.0.1:8899"
        assert wd.WebDashboardConfig(host="0.0.0.0", port=9000, auth_token="t").url == \
            "http://127.0.0.1:9000"
        assert wd.WebDashboardConfig(
            host="0.0.0.0", port=9000, auth_token="t",
            public_url="https://bot.example.ts.net/",
        ).url == "https://bot.example.ts.net"


# ---------------------------------------------------------------------------
# WD-12 … WD-14  HTTP layer (auth)
# ---------------------------------------------------------------------------

class TestHttpEndpoints:
    """Exercised through FastAPI's TestClient; skipped when FastAPI is absent."""

    @pytest.fixture
    def client_factory(self, tmp_path):
        pytest.importorskip("fastapi", reason="FastAPI not installed")
        from fastapi.testclient import TestClient

        snap_path = _write(tmp_path / "state_snapshot.json", _snapshot(wd.utcnow()))
        hist_path = tmp_path / "state_history.jsonl"
        hist_path.write_text(
            json.dumps({"timestamp": wd.utcnow().isoformat(), "nav": 100_500.0,
                        "regime": "LOW_VOL_BULL", "cb_level": "NONE"}) + "\n",
            encoding="utf-8",
        )

        def _make(token: str = ""):
            cfg = wd.WebDashboardConfig(host="127.0.0.1", port=8899, auth_token=token)
            app = wd.create_app(web_config=cfg, snapshot_path=snap_path, history_path=hist_path)
            return TestClient(app)

        return _make

    def test_endpoints_open_without_token(self, client_factory):
        """WD-12: loopback + no token → no auth wall."""
        client = client_factory()
        assert client.get("/").status_code == 200
        assert client.get("/api/state").status_code == 200
        assert client.get("/api/history").status_code == 200

    def test_state_endpoint_shape(self, client_factory):
        body = client_factory().get("/api/state").json()
        assert body["available"] is True
        for key in ("regime", "portfolio", "positions", "risk", "trading", "events"):
            assert key in body

    def test_history_endpoint_shape(self, client_factory):
        body = client_factory().get("/api/history").json()
        assert body["count"] == len(body["points"]) == 1
        assert body["points"][0]["nav"] == 100_500.0

    def test_token_required_when_configured(self, client_factory):
        """WD-13: 401 without the token, 200 with header or query parameter."""
        client = client_factory(token="s3cr3t")

        assert client.get("/api/state").status_code == 401
        assert client.get("/").status_code == 401
        assert client.get("/api/history").status_code == 401
        assert client.get("/api/state?token=wrong").status_code == 401

        assert client.get("/api/state?token=s3cr3t").status_code == 200
        assert client.get(
            "/api/state", headers={"Authorization": "Bearer s3cr3t"}
        ).status_code == 200
        assert client.get("/", headers={"Authorization": "Bearer s3cr3t"}).status_code == 200

    def test_healthz_never_requires_a_token(self, client_factory):
        """WD-14: external monitors must reach /healthz without the secret."""
        assert client_factory(token="s3cr3t").get("/healthz").status_code in (200, 503)

    #: The one external URL the page is allowed to reference.  Telegram
    #: Mini Apps only work when the SDK is served from telegram.org — a
    #: vendored copy is not supported by Telegram and breaks the webview's
    #: initData handshake — so this single host is the price of the Mini App
    #: and everything else stays inlined.
    _ALLOWED_EXTERNAL_URLS = ("https://telegram.org/js/telegram-web-app.js",)

    def test_positions_carry_their_exit_info(self, tmp_path):
        """The payload must pass through what each position is waiting for."""
        now  = wd.utcnow()
        snap = _snapshot(now, positions_detail=[{
            "symbol": "SPY", "qty": 100.0, "avg_entry_price": 90.0,
            "current_price": 100.0, "market_value": 10_000.0,
            "unrealised_pl": 1_000.0, "unrealised_pl_pct": 0.11,
            "stop_price": 95.0, "weight_pct": 0.1,
            "target_value": 9_000.0, "trim_above_price": 100.0,
            "closing_next": True,
        }])

        row = wd.build_state_payload(snap, None, now=now)["positions"][0]

        assert row["stop_price"]       == pytest.approx(95.0)
        assert row["target_value"]     == pytest.approx(9_000.0)
        assert row["trim_above_price"] == pytest.approx(100.0)
        assert row["closing_next"] is True

    def test_snapshot_without_exit_info_says_unknown(self, tmp_path):
        """A snapshot written before these keys must not invent prices."""
        now  = wd.utcnow()
        snap = _snapshot(now, positions_detail=[{
            "symbol": "SPY", "qty": 100.0, "avg_entry_price": 90.0,
            "current_price": 100.0, "market_value": 10_000.0,
            "unrealised_pl": 1_000.0, "unrealised_pl_pct": 0.11,
        }])

        row = wd.build_state_payload(snap, None, now=now)["positions"][0]

        assert row["target_value"] is None
        assert row["trim_above_price"] is None
        assert row["closing_next"] is False

    def test_symbols_only_snapshot_still_has_the_exit_keys(self):
        """The oldest fallback shape must not break the renderer either."""
        now  = wd.utcnow()
        row  = wd.build_state_payload(_snapshot(now), None, now=now)["positions"][0]

        assert row["target_value"] is None
        assert row["trim_above_price"] is None
        assert row["closing_next"] is False

    def test_access_log_flag_reads_the_environment(self, monkeypatch):
        """Off by default; the diagnostic switch has to be asked for."""
        from monitoring.web_dashboard import _env_flag

        monkeypatch.delenv("DASHBOARD_ACCESS_LOG", raising=False)
        assert _env_flag("DASHBOARD_ACCESS_LOG") is False

        for value in ("1", "true", "TRUE", "yes", "on"):
            monkeypatch.setenv("DASHBOARD_ACCESS_LOG", value)
            assert _env_flag("DASHBOARD_ACCESS_LOG") is True

        for value in ("0", "false", "no", ""):
            monkeypatch.setenv("DASHBOARD_ACCESS_LOG", value)
            assert _env_flag("DASHBOARD_ACCESS_LOG") is False

    def test_index_page_is_self_contained(self, client_factory):
        """No external script/style hosts beyond the Telegram Mini App SDK."""
        html = client_factory().get("/").text
        assert "<title>regime-trader</title>" in html

        stripped = html
        for url in self._ALLOWED_EXTERNAL_URLS:
            stripped = stripped.replace(url, "")

        assert "src=\"http" not in stripped and "href=\"http" not in stripped
        assert "cdn" not in stripped.lower()

    def test_index_page_references_no_unexpected_external_host(self, client_factory):
        """Pin the allowlist: a second external host has to be a deliberate act."""
        html  = client_factory().get("/").text
        hosts = set(re.findall(r"(?:src|href)=\"https?://([^/\"]+)", html))
        assert hosts <= {"telegram.org"}

    def test_missing_snapshot_returns_waiting_payload(self, tmp_path):
        """The dashboard starts with no trading bot running."""
        pytest.importorskip("fastapi", reason="FastAPI not installed")
        from fastapi.testclient import TestClient

        app = wd.create_app(
            web_config    = wd.WebDashboardConfig(host="127.0.0.1"),
            snapshot_path = tmp_path / "absent.json",
            history_path  = tmp_path / "absent.jsonl",
        )
        client = TestClient(app)
        assert client.get("/").status_code == 200          # page still served

        body = client.get("/api/state").json()
        assert body["available"] is False and body["error"] == "missing"
        assert client.get("/api/history").json() == {
            "session_start": None, "count": 0, "points": [],
        }


# ---------------------------------------------------------------------------
# WD-16 … WD-19  History log
# ---------------------------------------------------------------------------

class TestHistoryLog:

    def test_append_writes_one_line_per_record(self, tmp_path):
        """WD-16."""
        path = tmp_path / "logs" / "state_history.jsonl"
        for nav in (100.0, 101.0, 102.0):
            wd.append_history(
                {"timestamp": wd.utcnow().isoformat(), "nav": nav,
                 "regime": "LOW_VOL_BULL", "cb_level": "NONE"},
                path=path,
            )
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 3
        assert [json.loads(l)["nav"] for l in lines] == [100.0, 101.0, 102.0]

    def test_append_never_raises_on_unwritable_path(self, tmp_path):
        """A broken log path must not disturb the trading loop."""
        blocker = tmp_path / "blocker"
        blocker.write_text("not a directory", encoding="utf-8")
        wd.append_history({"timestamp": wd.utcnow().isoformat(), "nav": 1.0},
                          path=blocker / "sub" / "history.jsonl")

    def test_rotation_drops_records_older_than_retention(self, tmp_path):
        """WD-17: only the last 30 days survive."""
        path = tmp_path / "state_history.jsonl"
        now  = wd.utcnow()
        rows = [
            {"timestamp": (now - datetime.timedelta(days=d)).isoformat(),
             "nav": 100.0 + d, "regime": "LOW_VOL_BULL", "cb_level": "NONE"}
            for d in (90, 45, 31, 29, 5, 0)
        ]
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        dropped = wd.prune_history(path, retention_days=30, now=now)
        assert dropped == 3

        kept = wd.read_history(path)
        assert len(kept) == 3
        assert all(
            wd._parse_iso(r["timestamp"]) >= now - datetime.timedelta(days=30) for r in kept
        )

    def test_prune_is_atomic_and_idempotent(self, tmp_path):
        path = tmp_path / "state_history.jsonl"
        now  = wd.utcnow()
        path.write_text(
            json.dumps({"timestamp": (now - datetime.timedelta(days=1)).isoformat(),
                        "nav": 1.0}) + "\n",
            encoding="utf-8",
        )
        assert wd.prune_history(path, retention_days=30, now=now) == 0
        assert len(wd.read_history(path)) == 1
        assert not list(path.parent.glob("*.tmp"))

    def test_append_triggers_rotation(self, tmp_path):
        """append_history prunes on its first call in a fresh process."""
        path = tmp_path / "state_history.jsonl"
        now  = wd.utcnow()
        path.write_text(
            json.dumps({"timestamp": (now - datetime.timedelta(days=400)).isoformat(),
                        "nav": 1.0}) + "\n",
            encoding="utf-8",
        )
        wd.append_history({"timestamp": now.isoformat(), "nav": 2.0},
                          path=path, force_prune=True)
        navs = [r["nav"] for r in wd.read_history(path)]
        assert navs == [2.0]

    def test_reader_skips_corrupt_lines(self, tmp_path):
        """WD-18: a half-written line must not fail the whole request."""
        path = tmp_path / "state_history.jsonl"
        now  = wd.utcnow()
        path.write_text(
            json.dumps({"timestamp": now.isoformat(), "nav": 100.0}) + "\n"
            + '{"timestamp": "2026-01-01T00:00:00", "nav": 9\n'          # truncated
            + "\n"                                                       # blank
            + json.dumps({"timestamp": now.isoformat(), "nav": 101.0}) + "\n",
            encoding="utf-8",
        )
        assert [r["nav"] for r in wd.read_history(path)] == [100.0, 101.0]

    def test_reader_limit_keeps_newest(self, tmp_path):
        path = tmp_path / "state_history.jsonl"
        now  = wd.utcnow()
        path.write_text(
            "\n".join(
                json.dumps({"timestamp": now.isoformat(), "nav": float(i)}) for i in range(10)
            ) + "\n",
            encoding="utf-8",
        )
        assert [r["nav"] for r in wd.read_history(path, limit=3)] == [7.0, 8.0, 9.0]

    def test_session_history_filters_on_session_start(self, tmp_path):
        """WD-19: only points from the running session feed the equity curve."""
        path = tmp_path / "state_history.jsonl"
        now  = wd.utcnow()
        start = now - datetime.timedelta(hours=1)
        path.write_text(
            "\n".join(json.dumps(r) for r in [
                {"timestamp": (now - datetime.timedelta(days=2)).isoformat(), "nav": 1.0},
                {"timestamp": (start + datetime.timedelta(minutes=5)).isoformat(), "nav": 2.0},
                {"timestamp": now.isoformat(), "nav": 3.0},
            ]) + "\n",
            encoding="utf-8",
        )
        out = wd.session_history({"session_start": start.isoformat()}, path=path)
        assert out["count"] == 2
        assert [p["nav"] for p in out["points"]] == [2.0, 3.0]

    def test_session_history_falls_back_to_full_log(self, tmp_path):
        """A restarted bot with no points yet still shows the previous curve."""
        path = tmp_path / "state_history.jsonl"
        now  = wd.utcnow()
        path.write_text(
            json.dumps({"timestamp": (now - datetime.timedelta(days=3)).isoformat(),
                        "nav": 5.0}) + "\n",
            encoding="utf-8",
        )
        out = wd.session_history({"session_start": now.isoformat()}, path=path)
        assert out["count"] == 1 and out["session_start"] is None

    def test_missing_history_file_reads_empty(self, tmp_path):
        assert wd.read_history(tmp_path / "absent.jsonl") == []
        assert wd.prune_history(tmp_path / "absent.jsonl") == 0


# ---------------------------------------------------------------------------
# WD-20 … WD-23  Telegram /dashboard command
# ---------------------------------------------------------------------------

class _FakeMessage:
    """Captures reply_text() calls from a command handler."""

    def __init__(self) -> None:
        self.replies: list = []

    async def reply_text(self, text, **kwargs):
        self.replies.append(text)


class _FakeUpdate:
    def __init__(self) -> None:
        self.message = _FakeMessage()


class TestTelegramDashboardCommand:

    @pytest.fixture
    def notifier(self):
        from monitoring.telegram_notifier import TelegramNotifier
        return TelegramNotifier()          # disabled (no token) — handlers still callable

    def test_config_accepts_full_settings_or_section(self, notifier):
        notifier.set_web_dashboard_config(
            {"monitoring": {"web_dashboard": {"host": "127.0.0.1", "port": 8899}}}
        )
        assert notifier._dashboard_url() == "http://127.0.0.1:8899"

        notifier.set_web_dashboard_config({"host": "127.0.0.1", "port": 9001})
        assert notifier._dashboard_url() == "http://127.0.0.1:9001"

    def test_url_resolution(self, notifier):
        """WD-20."""
        notifier.set_web_dashboard_config({"public_url": "https://bot.example.ts.net/"})
        assert notifier._dashboard_url() == "https://bot.example.ts.net"

        notifier.set_web_dashboard_config({"host": "0.0.0.0", "port": 8899})
        assert notifier._dashboard_url() == "http://127.0.0.1:8899"

        notifier.set_web_dashboard_config({"host": "127.0.0.1", "port": "not-a-port"})
        assert notifier._dashboard_url() == "http://127.0.0.1:8899"

    def test_token_requirement_detection(self, notifier, monkeypatch):
        monkeypatch.delenv("DASHBOARD_AUTH_TOKEN", raising=False)
        notifier.set_web_dashboard_config({"host": "127.0.0.1"})
        assert notifier._dashboard_token_required() is False

        notifier.set_web_dashboard_config({"host": "127.0.0.1", "auth_token": "abc"})
        assert notifier._dashboard_token_required() is True

        notifier.set_web_dashboard_config({"host": "127.0.0.1"})
        monkeypatch.setenv("DASHBOARD_AUTH_TOKEN", "from-env")
        assert notifier._dashboard_token_required() is True

    def test_probe_treats_any_http_answer_as_alive(self, notifier, monkeypatch):
        """503 from /healthz still proves the dashboard process is running."""
        import urllib.error
        import urllib.request

        def _raise_503(*_a, **_kw):
            raise urllib.error.HTTPError("u", 503, "unhealthy", {}, None)

        monkeypatch.setattr(urllib.request, "urlopen", _raise_503)
        assert notifier._probe_dashboard("http://127.0.0.1:8899") is True

        def _raise_conn(*_a, **_kw):
            raise urllib.error.URLError("connection refused")

        monkeypatch.setattr(urllib.request, "urlopen", _raise_conn)
        assert notifier._probe_dashboard("http://127.0.0.1:8899") is False

    def test_disabled_dashboard_replies_not_active(self, notifier):
        """WD-21."""
        import asyncio
        notifier.set_web_dashboard_config({"enabled": False})
        update = _FakeUpdate()
        asyncio.run(notifier._cmd_dashboard(update, None))

        assert len(update.message.replies) == 1
        assert "non attiva" in update.message.replies[0]

    def test_enabled_but_unreachable_reports_url_and_warning(self, notifier, monkeypatch):
        """WD-22: the URL is still useful; the warning says it is not running."""
        import asyncio
        monkeypatch.setattr(notifier, "_probe_dashboard", lambda *_a, **_kw: False)
        notifier.set_web_dashboard_config(
            {"enabled": True, "host": "127.0.0.1", "port": 8899}
        )
        notifier.set_state_callback(lambda: {
            "nav": 100_000.0, "pnl_today": -120.0, "pnl_pct": -0.0012,
            "regime": "LOW_VOL_BULL", "cb_level": "NONE", "daily_trades": 2,
            "mode": "PAPER", "signals_paused": False,
        })
        update = _FakeUpdate()
        asyncio.run(notifier._cmd_dashboard(update, None))

        reply = update.message.replies[0]
        assert "http://127.0.0.1:8899" in reply
        assert "non attiva" in reply
        assert "LOW_VOL_BULL" in reply          # /status summary is reused

    def test_reachable_dashboard_includes_status_summary(self, notifier, monkeypatch):
        import asyncio
        monkeypatch.setattr(notifier, "_probe_dashboard", lambda *_a, **_kw: True)
        notifier.set_web_dashboard_config(
            {"enabled": True, "host": "127.0.0.1", "port": 8899, "auth_token": "abc"}
        )
        notifier.set_state_callback(lambda: {
            "nav": 100_000.0, "pnl_today": 250.0, "pnl_pct": 0.0025,
            "regime": "MID_VOL_NEUTRAL", "cb_level": "NONE", "daily_trades": 5,
            "mode": "DRY-RUN", "signals_paused": True,
        })
        update = _FakeUpdate()
        asyncio.run(notifier._cmd_dashboard(update, None))

        reply = update.message.replies[0]
        assert "non attiva" not in reply
        assert "?token=" in reply                # token hint when auth is on
        assert "DRY-RUN" in reply and "PAUSED" in reply

    def test_state_unavailable_still_reports_the_url(self, notifier, monkeypatch):
        import asyncio
        monkeypatch.setattr(notifier, "_probe_dashboard", lambda *_a, **_kw: True)
        notifier.set_web_dashboard_config({"enabled": True})
        update = _FakeUpdate()
        asyncio.run(notifier._cmd_dashboard(update, None))

        reply = update.message.replies[0]
        assert "http://127.0.0.1:8899" in reply
        assert "not available" in reply

    def test_dashboard_command_is_registered(self):
        """The handler must actually be wired into the Application."""
        import inspect
        from monitoring.telegram_notifier import TelegramNotifier

        source = inspect.getsource(TelegramNotifier._run_application)
        assert 'CommandHandler("dashboard"' in source
        assert "/dashboard" in inspect.getsource(TelegramNotifier._cmd_help)

    def test_notifier_does_not_depend_on_fastapi(self):
        """WD-23: /dashboard must work with the web stack uninstalled."""
        import ast
        import monitoring.telegram_notifier as tn

        tree = ast.parse(Path(tn.__file__).read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])

        assert "fastapi" not in imported
        assert "uvicorn" not in imported


# ---------------------------------------------------------------------------
# WD-24 … WD-26  LiveTrader snapshot → dashboards round-trip
# ---------------------------------------------------------------------------

class TestSnapshotRoundTrip:
    """
    The web dashboard shows what LiveTrader writes, so the two must agree.

    Builds a LiveTrader with stubbed broker components, writes a real
    snapshot through _save_snapshot_now(), and reads it back through both
    consumers — the web payload and the Rich dashboard's render_snapshot().
    """

    @pytest.fixture
    def trader(self, tmp_path, monkeypatch):
        import types
        import main as main_mod
        from broker.position_tracker import Position, PortfolioMetrics

        config = {
            "broker":   {"paper_trading": True, "symbols": ["SPY", "QQQ"]},
            "hmm":      {"flicker_window": 20},
            "strategy": {},
            "risk":     {"daily_dd_halt": 0.03, "weekly_dd_halt": 0.07,
                         "max_dd_from_peak": 0.10, "max_daily_trades": 20},
        }
        trader = main_mod.LiveTrader(config, dry_run=True)

        spy = Position(
            symbol="SPY", qty=10.0, avg_entry_price=500.0, current_price=510.0,
            market_value=5100.0, unrealised_pl=100.0, unrealised_pl_pct=0.02,
        )
        spy.stop_price      = 480.0
        spy.regime_at_entry = "LOW_VOL_BULL"
        spy.holding_bars    = 7

        metrics = PortfolioMetrics(
            total_nav=100_000.0, cash=94_900.0, gross_long_exposure=5_100.0,
            gross_short_exposure=0.0, net_exposure=5_100.0, leverage=0.051,
            unrealised_pl=100.0, realised_pl_today=0.0,
            positions={"SPY": spy}, weights=None,
        )

        tracker = types.SimpleNamespace(
            get_metrics=lambda: metrics,
            build_portfolio_state=lambda **_kw: types.SimpleNamespace(
                daily_pnl=-0.012, weekly_pnl=-0.02, drawdown_from_peak=-0.005,
            ),
        )
        trader.position_tracker = tracker
        trader.circuit_breaker  = types.SimpleNamespace(
            level=types.SimpleNamespace(value="REDUCE_DAILY")
        )
        trader.hmm_engine = types.SimpleNamespace(get_regime_flicker_rate=lambda: 3)
        trader._current_regime_state = types.SimpleNamespace(
            probability=0.83, consecutive_bars=4,
        )
        trader._last_regime_name  = "LOW_VOL_BULL"
        trader._daily_trades      = 4
        trader._daily_open_equity = 101_000.0
        trader._peak_equity       = 102_000.0
        trader._bar_count         = 120
        trader._record_event("order", "BUY SPY qty=10.0000 (limit · DRY-RUN)")
        trader._record_event("regime", "MID_VOL_NEUTRAL → LOW_VOL_BULL (p=83%)")

        # Redirect both output files into tmp_path.  Both writers resolve
        # their path from a default argument bound at import time, so the
        # functions themselves are wrapped rather than the path constants.
        snap_path = tmp_path / "state_snapshot.json"
        hist_path = tmp_path / "state_history.jsonl"

        bars_path = tmp_path / "state_bars.json"

        real_save = main_mod._save_snapshot
        monkeypatch.setattr(
            main_mod, "_save_snapshot",
            lambda state, path=None: real_save(state, snap_path),
        )
        real_save_bars = main_mod._save_bars
        monkeypatch.setattr(
            main_mod, "_save_bars",
            lambda payload, path=None: real_save_bars(payload, bars_path),
        )
        real_append = wd.append_history
        monkeypatch.setattr(
            wd, "append_history",
            lambda record, **_kw: real_append(record, path=hist_path),
        )
        return types.SimpleNamespace(
            bot=trader, snap=snap_path, hist=hist_path, bars=bars_path,
        )

    def test_snapshot_keeps_legacy_keys_and_adds_new_ones(self, trader):
        """WD-24: recovery and --dashboard must keep working unchanged."""
        bot, snap_path = trader.bot, trader.snap
        bot._save_snapshot_now()
        snap = json.loads(snap_path.read_text(encoding="utf-8"))

        legacy = {
            "saved_at", "session_start", "current_regime", "daily_trades",
            "trading_date", "daily_open_equity", "weekly_open_equity",
            "peak_equity", "last_train_date", "regime_history", "dry_run",
            "total_nav", "open_positions",
        }
        assert legacy <= set(snap)
        assert snap["total_nav"] == 100_000.0
        assert snap["open_positions"] == ["SPY"]

        added = {
            "mode", "cb_level", "signals_paused", "bar_count", "pnl_today",
            "regime_prob", "regime_stability_bars", "regime_flicker_count",
            "drawdowns", "positions_detail", "recent_events",
        }
        assert added <= set(snap)
        assert snap["mode"] == "DRY-RUN"
        assert snap["cb_level"] == "REDUCE_DAILY"
        assert snap["regime_prob"] == 0.83
        assert snap["regime_stability_bars"] == 4
        assert snap["regime_flicker_count"] == 3
        assert snap["drawdowns"]["daily_pct"] == -0.012
        assert snap["drawdowns"]["daily_limit_pct"] == 0.03

    def test_web_payload_and_rich_dashboard_agree(self, trader):
        """WD-25: both consumers read the same snapshot into the same numbers."""
        bot, snap_path, hist_path = trader.bot, trader.snap, trader.hist
        bot._save_snapshot_now()

        snap, err = wd.load_snapshot(snap_path)
        assert err is None
        payload = wd.build_state_payload(snap, err)

        assert payload["mode"] == "DRY-RUN"
        assert payload["regime"]["name"] == "LOW_VOL_BULL"
        assert payload["regime"]["probability"] == 0.83
        assert payload["portfolio"]["nav"] == 100_000.0
        assert payload["risk"]["cb_level"] == "REDUCE_DAILY"
        assert payload["trading"]["daily_trades"] == 4
        assert [e["kind"] for e in payload["events"]] == ["order", "regime"]

        pos = payload["positions"][0]
        assert pos["symbol"] == "SPY"
        assert pos["current_price"] == 510.0
        assert pos["stop_price"] == 480.0
        assert pos["weight_pct"] == pytest.approx(0.051)

        # Same snapshot through the Rich terminal dashboard (--dashboard path)
        from monitoring.dashboard import Dashboard
        dash = Dashboard({"broker": {"paper_trading": True}, "monitoring": {}})
        dash.render_snapshot(snap)
        assert dash.state.regime_name == payload["regime"]["name"]
        assert dash.state.equity == payload["portfolio"]["nav"]
        assert [p.symbol for p in dash.state.positions] == \
            [p["symbol"] for p in payload["positions"]]

        # One equity-curve point per save
        points = wd.read_history(hist_path)
        assert len(points) == 1
        assert points[0]["nav"] == 100_000.0
        assert points[0]["regime"] == "LOW_VOL_BULL"
        assert points[0]["cb_level"] == "REDUCE_DAILY"

        bot._save_snapshot_now()
        assert len(wd.read_history(hist_path)) == 2

    def test_snapshot_survives_a_broken_position_tracker(self, trader):
        """WD-26: monitoring must never be the thing that stops the bot."""
        bot, snap_path = trader.bot, trader.snap

        def _boom(*_a, **_kw):
            raise RuntimeError("broker connection lost")

        bot.position_tracker.get_metrics            = _boom
        bot.position_tracker.build_portfolio_state  = _boom
        bot._save_snapshot_now()

        snap = json.loads(snap_path.read_text(encoding="utf-8"))
        assert snap["total_nav"] == 0.0
        assert snap["open_positions"] == []
        assert snap["positions_detail"] == []
        # Falls back to the locally tracked equity baselines
        assert snap["drawdowns"]["daily_pct"] == pytest.approx(-1.0)
        assert wd.build_state_payload(snap, None)["available"] is True

    def test_bar_export_round_trip(self, trader):
        """WD-30: the buffers reach /api/bars through state_bars.json."""
        bot = trader.bot
        for i in range(300):
            bot._bar_buffers["SPY"].append({
                "symbol": "SPY", "timestamp": f"2026-01-01 00:00:00+00:00/{i}",
                "open": 100.0 + i, "high": 101.0 + i, "low": 99.0 + i,
                "close": 100.5 + i, "volume": 1_000 + i,
            })
        bot._bar_buffers["QQQ"].append({
            "symbol": "QQQ", "timestamp": "2026-01-02 00:00:00+00:00",
            "open": 400.0, "high": 402.0, "low": 399.0, "close": 401.0, "volume": 5_000,
        })
        bot._save_snapshot_now()

        data, err = wd.load_bars(trader.bars)
        assert err is None
        assert data["timeframe"] == "1Day"
        assert data["primary"] == "SPY"
        assert set(data["symbols"]) == {"SPY", "QQQ"}

        import main as main_mod
        assert len(data["symbols"]["SPY"]) == main_mod._BARS_KEEP   # tail only
        assert data["symbols"]["SPY"][-1]["close"] == 100.5 + 299

        payload = wd.build_bars_payload(data, err)
        assert payload["symbol"] == "SPY"                            # primary wins
        assert payload["count"] == main_mod._BARS_KEEP
        assert payload["bars"][-1]["high"] == 101.0 + 299

        qqq = wd.build_bars_payload(data, err, symbol="QQQ")
        assert qqq["symbol"] == "QQQ" and qqq["count"] == 1

    def test_bar_export_skipped_when_buffers_are_empty(self, trader):
        """No bars yet → no file, and the API says so instead of showing zeros."""
        trader.bot._save_snapshot_now()
        assert not trader.bars.exists()

        data, err = wd.load_bars(trader.bars)
        assert data is None and err == "missing"
        payload = wd.build_bars_payload(data, err)
        assert payload["available"] is False
        assert payload["symbols"] == [] and payload["bars"] == []


# ---------------------------------------------------------------------------
# WD-27 … WD-29  OHLC bar export
# ---------------------------------------------------------------------------

def _bars_file(path: Path, **symbols) -> Path:
    path.write_text(json.dumps({
        "saved_at":  wd.utcnow().isoformat(),
        "timeframe": "1Day",
        "primary":   "SPY",
        "symbols":   symbols,
    }), encoding="utf-8")
    return path


def _ohlc(n: int, base: float = 100.0) -> list:
    return [
        {"timestamp": f"2026-01-{(i % 28) + 1:02d} 00:00:00+00:00",
         "open": base + i, "high": base + i + 1, "low": base + i - 1,
         "close": base + i + 0.5, "volume": 1_000 + i}
        for i in range(n)
    ]


class TestBarExport:

    def test_missing_and_corrupt_exports(self, tmp_path):
        """WD-27."""
        data, err = wd.load_bars(tmp_path / "absent.json")
        assert data is None and err == "missing"

        corrupt = tmp_path / "state_bars.json"
        corrupt.write_text('{"symbols": {"SPY": [', encoding="utf-8")
        data, err = wd.load_bars(corrupt)
        assert data is None and err == "corrupt"

        malformed = tmp_path / "malformed.json"
        malformed.write_text('{"symbols": "not-a-dict"}', encoding="utf-8")
        data, err = wd.load_bars(malformed)
        assert data is None and err == "corrupt"

        payload = wd.build_bars_payload(None, "missing")
        assert payload["available"] is False
        assert "No bar export yet" in payload["message"]

    def test_symbol_selection(self, tmp_path):
        """WD-28: explicit symbol, primary fallback, unknown symbol."""
        path = _bars_file(tmp_path / "state_bars.json",
                          SPY=_ohlc(5), QQQ=_ohlc(3, base=400.0))
        data, err = wd.load_bars(path)

        assert wd.build_bars_payload(data, err)["symbol"] == "SPY"          # primary
        assert wd.build_bars_payload(data, err, symbol="QQQ")["symbol"] == "QQQ"
        assert wd.build_bars_payload(data, err, symbol="ZZZZ")["symbol"] == "SPY"
        assert wd.build_bars_payload(data, err)["symbols"] == ["QQQ", "SPY"]

    def test_primary_absent_falls_back_to_first_symbol(self, tmp_path):
        path = tmp_path / "state_bars.json"
        path.write_text(json.dumps({
            "timeframe": "5Min", "primary": "SPY", "symbols": {"AMD": _ohlc(2)},
        }), encoding="utf-8")
        data, err = wd.load_bars(path)
        assert wd.build_bars_payload(data, err)["symbol"] == "AMD"

    def test_limit_keeps_the_newest_candles(self, tmp_path):
        path = _bars_file(tmp_path / "state_bars.json", SPY=_ohlc(50))
        data, err = wd.load_bars(path)
        payload = wd.build_bars_payload(data, err, limit=10)
        assert payload["count"] == 10
        assert payload["bars"][-1]["close"] == 100.0 + 49 + 0.5

    def test_junk_values_are_coerced_not_raised(self, tmp_path):
        """A malformed row must not blank the whole chart."""
        path = _bars_file(tmp_path / "state_bars.json", SPY=[
            {"timestamp": "2026-01-01 00:00:00+00:00", "open": "n/a", "high": None,
             "low": float("nan"), "close": "101.5", "volume": ""},
            "not-a-dict",
        ])
        data, err = wd.load_bars(path)
        payload = wd.build_bars_payload(data, err)
        assert payload["count"] == 1
        row = payload["bars"][0]
        assert row["open"] == 0.0 and row["high"] == 0.0 and row["low"] == 0.0
        assert row["close"] == 101.5

    def test_bars_endpoint(self, tmp_path):
        """WD-29: served under the same auth rules as the other API routes."""
        pytest.importorskip("fastapi", reason="FastAPI not installed")
        from fastapi.testclient import TestClient

        bars_path = _bars_file(tmp_path / "state_bars.json",
                               SPY=_ohlc(30), QQQ=_ohlc(30, base=400.0))
        snap_path = _write(tmp_path / "state_snapshot.json", _snapshot(wd.utcnow()))

        def _client(token=""):
            app = wd.create_app(
                web_config    = wd.WebDashboardConfig(host="127.0.0.1", auth_token=token),
                snapshot_path = snap_path,
                history_path  = tmp_path / "state_history.jsonl",
                bars_path     = bars_path,
            )
            return TestClient(app)

        body = _client().get("/api/bars?limit=5").json()
        assert body["available"] is True
        assert body["symbol"] == "SPY" and body["symbols"] == ["QQQ", "SPY"]
        assert body["count"] == 5
        assert set(body["bars"][0]) == {
            "timestamp", "open", "high", "low", "close", "volume",
        }

        assert _client().get("/api/bars?symbol=QQQ").json()["symbol"] == "QQQ"

        secured = _client(token="s3cr3t")
        assert secured.get("/api/bars").status_code == 401
        assert secured.get("/api/bars?token=s3cr3t").status_code == 200

    def test_bars_endpoint_without_export(self, tmp_path):
        """The panel degrades to a message when the bot has written no bars."""
        pytest.importorskip("fastapi", reason="FastAPI not installed")
        from fastapi.testclient import TestClient

        app = wd.create_app(
            web_config    = wd.WebDashboardConfig(host="127.0.0.1"),
            snapshot_path = tmp_path / "absent.json",
            history_path  = tmp_path / "absent.jsonl",
            bars_path     = tmp_path / "absent_bars.json",
        )
        body = TestClient(app).get("/api/bars").json()
        assert body["available"] is False and body["error"] == "missing"


# ---------------------------------------------------------------------------
# WD-31 … WD-33  Feed staleness
# ---------------------------------------------------------------------------

class TestFeedHealth:
    """
    ``LiveTrader._check_feed_health`` and ``/healthz`` must agree on when a
    silent feed is a problem.  Out of hours the REST poller keeps re-reading
    the same unchanged daily bar and drops it as a duplicate, so no bar
    reaches the pipeline and the wall-clock gap grows all night on a feed
    that is perfectly healthy.
    """

    @pytest.fixture
    def bot(self):
        import main as main_mod
        return main_mod.LiveTrader(
            {"broker": {"paper_trading": True, "symbols": ["SPY"],
                        "timeframe": "1Day"}},
            dry_run=True,
        )

    @staticmethod
    def _age(bot, seconds):
        import pandas as pd
        bot._last_bar_received_at = pd.Timestamp.now(tz="UTC") - pd.Timedelta(
            seconds=seconds
        )

    def test_stale_during_market_hours_warns(self, bot, monkeypatch, caplog):
        """WD-31: past the 15-minute daily threshold with the market open."""
        import main as main_mod
        monkeypatch.setattr(main_mod, "_is_market_hours", lambda: True)
        self._age(bot, 1000)

        with caplog.at_level("WARNING"):
            bot._check_feed_health()
        assert bot._feed_healthy is False
        assert "Bar feed stale" in caplog.text

        # Latched: the warning is not repeated every second.
        caplog.clear()
        bot._check_feed_health()
        assert "Bar feed stale" not in caplog.text

    def test_market_closed_is_never_stale(self, bot, monkeypatch, caplog):
        """WD-32: the same gap out of hours must stay silent."""
        import main as main_mod
        monkeypatch.setattr(main_mod, "_is_market_hours", lambda: False)
        self._age(bot, 86_400)

        with caplog.at_level("WARNING"):
            bot._check_feed_health()
        assert bot._feed_healthy is True
        assert "Bar feed stale" not in caplog.text

    def test_feed_recovers(self, bot, monkeypatch, caplog):
        """WD-33: a fresh bar inside market hours clears the flag."""
        import main as main_mod
        monkeypatch.setattr(main_mod, "_is_market_hours", lambda: True)
        bot._feed_healthy = False
        self._age(bot, 60)

        with caplog.at_level("INFO"):
            bot._check_feed_health()
        assert bot._feed_healthy is True
        assert "Bar feed resumed" in caplog.text

    def test_helper_matches_the_dashboard(self, monkeypatch):
        """The trading loop delegates to the dashboard's market-hours check."""
        import main as main_mod
        monkeypatch.setattr(wd, "is_market_hours", lambda *_a, **_kw: False)
        assert main_mod._is_market_hours() is False
        monkeypatch.setattr(wd, "is_market_hours", lambda *_a, **_kw: True)
        assert main_mod._is_market_hours() is True


class TestRealisedPnlIsSurfaced:
    """The money actually banked today must reach the API.

    The dashboard's headline figure is ``pnl_today``, which is *unrealised* —
    what the open book is worth on paper.  Realised P&L lived only inside the
    tracker and as a fragment of individual event lines, so a profitable exit
    was invisible unless you happened to be watching the feed scroll past.
    """

    def test_realised_today_reaches_the_payload(self):
        now  = wd.utcnow()
        snap = _snapshot(now, pnl_today=-250.0, realised_today=487.71)

        payload = wd.build_state_payload(snap, None, now=now)

        assert payload["portfolio"]["realised_today"] == 487.71
        assert payload["portfolio"]["pnl_today"] == -250.0, "unrealised is a separate figure"

    def test_a_losing_day_keeps_its_sign(self):
        now  = wd.utcnow()
        snap = _snapshot(now, realised_today=-138.33)

        payload = wd.build_state_payload(snap, None, now=now)

        assert payload["portfolio"]["realised_today"] == -138.33

    def test_an_old_snapshot_without_the_key_reads_zero(self):
        """Snapshots written before this existed must not break the panel."""
        now  = wd.utcnow()

        payload = wd.build_state_payload(_snapshot(now), None, now=now)

        assert payload["portfolio"]["realised_today"] == 0.0
