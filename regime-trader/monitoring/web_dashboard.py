"""
monitoring/web_dashboard.py
===========================
Read-only web dashboard for regime-trader.

Runs in a SEPARATE process from the trading loop (``python main.py
--web-dashboard``) and never imports or touches trading state in-process:
its only inputs are the files ``LiveTrader._save_snapshot_now()`` writes
atomically: ``state_snapshot.json``, the OHLC export ``state_bars.json``, and
the append-only equity log ``logs/state_history.jsonl``.
If the trading loop dies the dashboard stays
up (showing a stale-data banner); if the dashboard dies the trading loop is
unaffected.

Endpoints
---------
GET /              Single self-contained HTML page (no build step, no CDN).
GET /api/state     Enriched snapshot as JSON — also consumed by Telegram.
GET /api/history   NAV / regime / circuit-breaker series for the equity curve.
GET /api/bars      OHLC candles per symbol, from the loop's bar buffers.
GET /healthz       200 when the snapshot is fresh (or the market is closed),
                   503 when the market is open and the snapshot is stale.

Security
--------
* Default bind is 127.0.0.1 — loopback only.
* Binding a non-loopback host REQUIRES ``monitoring.web_dashboard.auth_token``
  (or the ``DASHBOARD_AUTH_TOKEN`` env var, which takes precedence); startup is
  refused otherwise.
* When a token is configured, every endpoint except ``/healthz`` requires
  ``Authorization: Bearer <token>`` or ``?token=<token>``.
* Only snapshot-derived data is exposed — never API keys, account ids or .env.

FastAPI / uvicorn are imported lazily inside :func:`create_app` /
:func:`run_web_dashboard` so that ``main.py`` (and the Telegram notifier) can
import the history helpers without pulling in the web stack.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from timeutils import utcnow

logger = logging.getLogger(__name__)

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT           = Path(__file__).resolve().parent.parent
SNAPSHOT_PATH  = ROOT / "state_snapshot.json"
BARS_PATH      = ROOT / "state_bars.json"
HISTORY_PATH   = ROOT / "logs" / "state_history.jsonl"
INDEX_PATH     = Path(__file__).resolve().parent / "web_static" / "index.html"

# ─── Defaults ─────────────────────────────────────────────────────────────────
DEFAULT_HOST      = "127.0.0.1"
DEFAULT_PORT      = 8899
LOOPBACK_HOSTS    = {"127.0.0.1", "localhost", "::1"}
STALE_AFTER_SECS  = 15 * 60      # /healthz threshold at market hours
HISTORY_RETENTION_DAYS = 30
HISTORY_MAX_POINTS     = 5000    # cap returned by /api/history
BARS_MAX_POINTS        = 500     # cap returned by /api/bars
_PRUNE_INTERVAL_SECS   = 3600.0  # at most one history rewrite per hour

_ENV_TOKEN_VAR = "DASHBOARD_AUTH_TOKEN"


# ═══════════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class WebDashboardConfig:
    """Resolved ``monitoring.web_dashboard`` settings."""

    enabled:    bool = False
    host:       str  = DEFAULT_HOST
    port:       int  = DEFAULT_PORT
    auth_token: str  = ""
    public_url: str  = ""

    @property
    def requires_auth(self) -> bool:
        """True when a token is configured (then every non-health route needs it)."""
        return bool(self.auth_token)

    @property
    def is_loopback(self) -> bool:
        return self.host in LOOPBACK_HOSTS

    @property
    def url(self) -> str:
        """Browsable URL — ``public_url`` wins when set (tunnel / reverse proxy)."""
        if self.public_url:
            return self.public_url.rstrip("/")
        host = "127.0.0.1" if self.host in ("0.0.0.0", "::", "") else self.host
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"          # IPv6 literal
        return f"http://{host}:{self.port}"


def _env_flag(name: str) -> bool:
    """True when environment variable *name* holds an affirmative value."""
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def resolve_auth_token(section: Optional[dict] = None) -> str:
    """
    Return the dashboard auth token.

    ``DASHBOARD_AUTH_TOKEN`` in the environment takes precedence over the value
    in settings.yaml, so deployments can keep the secret out of the repo.
    """
    env = os.environ.get(_ENV_TOKEN_VAR, "")
    if env.strip():
        return env.strip()
    return str((section or {}).get("auth_token", "") or "").strip()


def load_web_config(
    config: Optional[dict] = None,
    *,
    host: Optional[str] = None,
    port: Optional[int] = None,
) -> WebDashboardConfig:
    """
    Build a :class:`WebDashboardConfig` from settings.yaml + CLI overrides.

    Raises
    ------
    ValueError
        When a non-loopback host is requested without an auth token — that
        would publish the dashboard to the LAN unauthenticated.
    """
    section = ((config or {}).get("monitoring", {}) or {}).get("web_dashboard", {}) or {}

    resolved_host = str(host or section.get("host", DEFAULT_HOST) or DEFAULT_HOST).strip()
    try:
        resolved_port = int(port or section.get("port", DEFAULT_PORT) or DEFAULT_PORT)
    except (TypeError, ValueError):
        resolved_port = DEFAULT_PORT

    token = resolve_auth_token(section)

    cfg = WebDashboardConfig(
        enabled    = bool(section.get("enabled", True)),
        host       = resolved_host,
        port       = resolved_port,
        auth_token = token,
        public_url = str(section.get("public_url", "") or "").strip(),
    )

    if not cfg.is_loopback and not cfg.auth_token:
        raise ValueError(
            f"Refusing to bind the web dashboard to {cfg.host!r} without an auth "
            f"token. Set monitoring.web_dashboard.auth_token in settings.yaml or "
            f"the {_ENV_TOKEN_VAR} environment variable, or bind to 127.0.0.1."
        )
    return cfg


# ═══════════════════════════════════════════════════════════════════════════════
# Snapshot reading
# ═══════════════════════════════════════════════════════════════════════════════

def load_snapshot(path: Path = SNAPSHOT_PATH) -> Tuple[Optional[dict], Optional[str]]:
    """
    Read ``state_snapshot.json``.

    Returns ``(data, error)`` where *error* is ``None``, ``"missing"``,
    ``"corrupt"`` or ``"unreadable"``.  Never raises: a dead or half-written
    snapshot must not take the dashboard down.
    """
    try:
        if not Path(path).exists():
            return None, "missing"
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None, "corrupt"
    except OSError as exc:
        logger.debug("Snapshot unreadable (%s): %s", path, exc)
        return None, "unreadable"
    if not isinstance(data, dict):
        return None, "corrupt"
    return data, None


def _f(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if out == out and out not in (float("inf"), float("-inf")) else default


def _i(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _parse_iso(value: Any) -> Optional[datetime.datetime]:
    """Parse an ISO-8601 timestamp into a NAIVE UTC datetime (or None)."""
    if not value:
        return None
    text = str(value).strip().replace("Z", "+00:00")
    try:
        dt = datetime.datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(datetime.timezone.utc).replace(tzinfo=None)
    return dt


def snapshot_age_seconds(
    snap: Optional[dict],
    now: Optional[datetime.datetime] = None,
) -> Optional[float]:
    """Seconds since ``saved_at``; None when unknown."""
    if not snap:
        return None
    saved = _parse_iso(snap.get("saved_at"))
    if saved is None:
        return None
    return max(0.0, ((now or utcnow()) - saved).total_seconds())


def is_market_hours(now: Optional[datetime.datetime] = None) -> bool:
    """
    Rough US-equities regular-session check (Mon–Fri, 09:30–16:00 ET).

    Market holidays are not modelled — a holiday simply makes /healthz more
    forgiving (it reports healthy on a stale snapshot), never stricter.
    """
    now = now or utcnow()
    aware = now.replace(tzinfo=datetime.timezone.utc) if now.tzinfo is None else now
    try:
        from zoneinfo import ZoneInfo
        et = aware.astimezone(ZoneInfo("America/New_York"))
    except Exception:                                   # pragma: no cover - tzdata absent
        et = aware.astimezone(datetime.timezone(datetime.timedelta(hours=-5)))
    if et.weekday() >= 5:
        return False
    minutes = et.hour * 60 + et.minute
    return 9 * 60 + 30 <= minutes <= 16 * 60


def build_state_payload(
    snap: Optional[dict],
    error: Optional[str] = None,
    now: Optional[datetime.datetime] = None,
) -> dict:
    """
    Turn a raw snapshot into the enriched JSON served by ``/api/state``.

    Tolerates snapshots written by older builds: every field is looked up with
    a default, so a pre-web-dashboard snapshot still renders (with zeros for
    the fields it does not carry).
    """
    now  = now or utcnow()
    snap = snap if isinstance(snap, dict) else None

    payload: Dict[str, Any] = {
        "available":   snap is not None,
        "error":       error,
        "server_time": now.isoformat(timespec="seconds") + "Z",
    }
    if snap is None:
        payload.update({
            "message": {
                "missing":    "Waiting for state snapshot — trading bot not running yet.",
                "corrupt":    "State snapshot is corrupt — waiting for the next write.",
                "unreadable": "State snapshot could not be read.",
            }.get(error or "", "State snapshot unavailable."),
        })
        return payload

    age = snapshot_age_seconds(snap, now)
    dd  = snap.get("drawdowns", {}) or {}

    nav = _f(snap.get("total_nav"))
    payload.update({
        "saved_at":      snap.get("saved_at"),
        "age_seconds":   age,
        "stale":         bool(age is not None and age > STALE_AFTER_SECS),
        "session_start": snap.get("session_start"),
        "trading_date":  snap.get("trading_date"),
        "mode":          str(snap.get("mode") or ("DRY-RUN" if snap.get("dry_run") else "PAPER")),
        "dry_run":       bool(snap.get("dry_run", False)),

        "regime": {
            "name":           str(snap.get("current_regime") or "UNKNOWN"),
            "probability":    _f(snap.get("regime_prob")),
            "stability_bars": _i(snap.get("regime_stability_bars")),
            "flicker_count":  _i(snap.get("regime_flicker_count")),
            "flicker_window": _i(snap.get("regime_flicker_window"), 20),
            "history":        list(snap.get("regime_history") or [])[-10:],
        },

        "portfolio": {
            "nav":                nav,
            "cash":               _f(snap.get("cash")),
            "pnl_today":          _f(snap.get("pnl_today")),
            "pnl_pct":            _f(snap.get("pnl_pct")),
            "realised_today":     _f(snap.get("realised_today")),
            "gross_exposure":     _f(snap.get("gross_exposure")),
            "exposure_pct":       _f(snap.get("gross_exposure")) / nav if nav > 1 else 0.0,
            "leverage":           _f(snap.get("leverage")),
            "daily_open_equity":  _f(snap.get("daily_open_equity")),
            "weekly_open_equity": _f(snap.get("weekly_open_equity")),
            "peak_equity":        _f(snap.get("peak_equity")),
        },

        "positions": _normalise_positions(snap, nav),

        "risk": {
            "cb_level":            str(snap.get("cb_level") or "NONE"),
            "daily_dd_pct":        _f(dd.get("daily_pct")),
            "daily_dd_limit_pct":  _f(dd.get("daily_limit_pct"),  0.03),
            "weekly_dd_pct":       _f(dd.get("weekly_pct")),
            "weekly_dd_limit_pct": _f(dd.get("weekly_limit_pct"), 0.07),
            "peak_dd_pct":         _f(dd.get("peak_pct")),
            "peak_dd_limit_pct":   _f(dd.get("peak_limit_pct"),   0.10),
        },

        "trading": {
            "daily_trades":     _i(snap.get("daily_trades")),
            "max_daily_trades": _i(snap.get("max_daily_trades"), 20),
            "signals_paused":   bool(snap.get("signals_paused", False)),
            "bar_count":        _i(snap.get("bar_count")),
            "last_bar_time":    snap.get("last_bar_time"),
            "last_train_date":  snap.get("last_train_date"),
        },

        "events": list(snap.get("recent_events") or [])[-25:],
    })
    return payload


def _normalise_positions(snap: dict, nav: float) -> List[dict]:
    """
    Position rows for the UI.

    Prefers the detailed rows written by newer snapshots; falls back to the
    ``open_positions`` symbol list so older snapshots still show what is open.
    """
    detail = snap.get("positions_detail")
    if isinstance(detail, list) and detail:
        rows = []
        for pos in detail:
            if not isinstance(pos, dict):
                continue
            market_value = _f(pos.get("market_value"))
            rows.append({
                "symbol":            str(pos.get("symbol", "?")),
                "qty":               _f(pos.get("qty")),
                "avg_entry_price":   _f(pos.get("avg_entry_price")),
                "current_price":     _f(pos.get("current_price")),
                "market_value":      market_value,
                "unrealised_pl":     _f(pos.get("unrealised_pl")),
                "unrealised_pl_pct": _f(pos.get("unrealised_pl_pct")),
                "stop_price":        (
                    _f(pos.get("stop_price")) if pos.get("stop_price") is not None else None
                ),
                "weight_pct":        (
                    _f(pos.get("weight_pct")) if pos.get("weight_pct") is not None
                    else (market_value / nav if nav > 1 else 0.0)
                ),
                "regime_at_entry":   str(pos.get("regime_at_entry") or "?"),
                "holding_bars":      _i(pos.get("holding_bars")),
                # What this position is waiting for.  None where a snapshot
                # predates these keys, or the bot has not evaluated the
                # symbol yet — the UI says "not known yet" rather than
                # inventing a price.
                "target_value":      (
                    _f(pos.get("target_value"))
                    if pos.get("target_value") is not None else None
                ),
                "trim_above_price":  (
                    _f(pos.get("trim_above_price"))
                    if pos.get("trim_above_price") is not None else None
                ),
                "closing_next":      bool(pos.get("closing_next")),
            })
        return rows

    return [
        {
            "symbol": str(sym), "qty": 0.0, "avg_entry_price": 0.0,
            "current_price": 0.0, "market_value": 0.0, "unrealised_pl": 0.0,
            "unrealised_pl_pct": 0.0, "stop_price": None, "weight_pct": 0.0,
            "regime_at_entry": "?", "holding_bars": 0,
            "target_value": None, "trim_above_price": None, "closing_next": False,
        }
        for sym in (snap.get("open_positions") or [])
    ]


def health_status(
    snap: Optional[dict],
    now: Optional[datetime.datetime] = None,
) -> Tuple[int, dict]:
    """
    ``(http_status, body)`` for ``/healthz``.

    Healthy (200) when the snapshot is fresher than 15 minutes, or when the
    market is closed (no bars are expected then).  503 otherwise, including a
    missing/corrupt snapshot during market hours.
    """
    now       = now or utcnow()
    open_now  = is_market_hours(now)
    age       = snapshot_age_seconds(snap, now)
    body: Dict[str, Any] = {
        "snapshot":      snap is not None,
        "age_seconds":   age,
        "market_open":   open_now,
        "stale_after_s": STALE_AFTER_SECS,
        "server_time":   now.isoformat(timespec="seconds") + "Z",
    }

    if not open_now:
        body["status"] = "ok"
        body["detail"] = "market closed — snapshot freshness not enforced"
        return 200, body

    if snap is None:
        body["status"] = "unhealthy"
        body["detail"] = "no state snapshot during market hours"
        return 503, body

    if age is None or age > STALE_AFTER_SECS:
        body["status"] = "unhealthy"
        body["detail"] = "snapshot older than the staleness threshold"
        return 503, body

    body["status"] = "ok"
    return 200, body


# ═══════════════════════════════════════════════════════════════════════════════
# OHLC bars  (state_bars.json)
# ═══════════════════════════════════════════════════════════════════════════════

def load_bars(path: Path = BARS_PATH) -> Tuple[Optional[dict], Optional[str]]:
    """
    Read ``state_bars.json`` — the OHLC export written by the trading loop.

    Same contract as :func:`load_snapshot`: ``(data, error)``, never raises.
    A bot running an older build simply has no such file.
    """
    try:
        if not Path(path).exists():
            return None, "missing"
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None, "corrupt"
    except OSError as exc:
        logger.debug("Bar export unreadable (%s): %s", path, exc)
        return None, "unreadable"
    if not isinstance(data, dict) or not isinstance(data.get("symbols"), dict):
        return None, "corrupt"
    return data, None


def build_bars_payload(
    data: Optional[dict],
    error: Optional[str] = None,
    symbol: Optional[str] = None,
    limit: int = BARS_MAX_POINTS,
) -> dict:
    """
    Candles for one symbol plus the list of symbols the UI can switch between.

    An unknown or omitted *symbol* falls back to the exporter's primary symbol,
    then to the first one available — the page never has to guess.
    """
    if data is None:
        return {
            "available": False,
            "error":     error or "missing",
            "message":   {
                "missing":    "No bar export yet — the trading bot writes it once bars arrive.",
                "corrupt":    "Bar export is corrupt — waiting for the next write.",
                "unreadable": "Bar export could not be read.",
            }.get(error or "", "Bar export unavailable."),
            "symbols":   [],
            "symbol":    None,
            "bars":      [],
        }

    all_symbols = sorted(str(s) for s in (data.get("symbols") or {}))
    chosen = symbol if symbol in all_symbols else None
    if chosen is None:
        primary = data.get("primary")
        chosen  = primary if primary in all_symbols else (all_symbols[0] if all_symbols else None)

    rows: List[dict] = []
    for bar in (data.get("symbols", {}).get(chosen) or []):
        if not isinstance(bar, dict):
            continue
        rows.append({
            "timestamp": str(bar.get("timestamp", "")),
            "open":      _f(bar.get("open")),
            "high":      _f(bar.get("high")),
            "low":       _f(bar.get("low")),
            "close":     _f(bar.get("close")),
            "volume":    _f(bar.get("volume")),
        })
    if limit and limit > 0:
        rows = rows[-limit:]

    return {
        "available":     bool(rows),
        "error":         None if rows else "empty",
        "saved_at":      data.get("saved_at"),
        "timeframe":     str(data.get("timeframe") or ""),
        "symbols":       all_symbols,
        "symbol":        chosen,
        "count":         len(rows),
        "bars":          rows,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# History log  (logs/state_history.jsonl)
# ═══════════════════════════════════════════════════════════════════════════════

_prune_lock  = threading.Lock()
_last_prune: Optional[float] = None


def append_history(
    record: dict,
    path: Path = HISTORY_PATH,
    retention_days: int = HISTORY_RETENTION_DAYS,
    force_prune: bool = False,
) -> None:
    """
    Append one JSON line to ``logs/state_history.jsonl``.

    Called from ``LiveTrader._save_snapshot_now()``.  Never raises — losing an
    equity-curve point must not disturb the trading loop.  The file is pruned
    to *retention_days* at most once an hour per process (and on the first
    append after start-up).
    """
    global _last_prune
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
    except OSError as exc:
        logger.debug("Could not append state history: %s", exc)
        return

    now = time.monotonic()
    with _prune_lock:
        due = force_prune or _last_prune is None or (now - _last_prune) >= _PRUNE_INTERVAL_SECS
        if due:
            _last_prune = now
    if due:
        prune_history(path, retention_days)


def prune_history(
    path: Path = HISTORY_PATH,
    retention_days: int = HISTORY_RETENTION_DAYS,
    now: Optional[datetime.datetime] = None,
) -> int:
    """
    Drop records older than *retention_days*; returns the number removed.

    Rewrites the file through a temp file + atomic replace so a concurrent
    reader never sees a truncated log.  Lines without a parsable timestamp are
    kept (they are cheap and may carry meaning we do not model here).
    """
    path = Path(path)
    if not path.exists():
        return 0
    cutoff = (now or utcnow()) - datetime.timedelta(days=retention_days)

    try:
        with open(path, encoding="utf-8") as fh:
            lines = fh.readlines()
    except OSError as exc:
        logger.debug("Could not read state history for pruning: %s", exc)
        return 0

    kept: List[str] = []
    dropped = 0
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            ts = _parse_iso(json.loads(stripped).get("timestamp"))
        except (json.JSONDecodeError, AttributeError):
            dropped += 1                        # unparsable line — drop it
            continue
        if ts is not None and ts < cutoff:
            dropped += 1
            continue
        kept.append(stripped + "\n")

    if dropped == 0:
        return 0

    try:
        fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.writelines(kept)
        os.replace(tmp_name, path)
    except OSError as exc:
        logger.debug("Could not rewrite state history: %s", exc)
        return 0
    return dropped


def read_history(
    path: Path = HISTORY_PATH,
    limit: int = HISTORY_MAX_POINTS,
    since: Optional[datetime.datetime] = None,
) -> List[dict]:
    """
    Read the equity-curve series, newest last.

    Corrupt lines (half-written by a crash, for instance) are skipped rather
    than failing the request.
    """
    path = Path(path)
    if not path.exists():
        return []
    points: List[dict] = []
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict):
                    continue
                if since is not None:
                    ts = _parse_iso(rec.get("timestamp"))
                    if ts is None or ts < since:
                        continue
                points.append(rec)
    except OSError as exc:
        logger.debug("Could not read state history: %s", exc)
        return []
    if limit and limit > 0:
        points = points[-limit:]
    return points


def session_history(
    snap: Optional[dict],
    path: Path = HISTORY_PATH,
    limit: int = HISTORY_MAX_POINTS,
) -> dict:
    """Equity curve for the current session (falls back to the whole log)."""
    since  = _parse_iso((snap or {}).get("session_start"))
    points = read_history(path, limit=limit, since=since)
    if not points and since is not None:
        points = read_history(path, limit=limit)
        since  = None
    return {
        "session_start": since.isoformat() if since else None,
        "count":         len(points),
        "points":        points,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# FastAPI application
# ═══════════════════════════════════════════════════════════════════════════════

def _read_index_html() -> str:
    try:
        return INDEX_PATH.read_text(encoding="utf-8")
    except OSError as exc:                              # pragma: no cover - packaging error
        logger.error("Dashboard page missing at %s: %s", INDEX_PATH, exc)
        return (
            "<!doctype html><meta charset='utf-8'><title>regime-trader</title>"
            "<body style='font-family:monospace;background:#0d1117;color:#e6edf3;padding:2rem'>"
            "<h1>regime-trader</h1><p>Dashboard page not found — the JSON API at "
            "<code>/api/state</code> is still available.</p></body>"
        )


def create_app(
    config: Optional[dict] = None,
    *,
    web_config: Optional[WebDashboardConfig] = None,
    snapshot_path: Path = SNAPSHOT_PATH,
    history_path:  Path = HISTORY_PATH,
    bars_path:     Path = BARS_PATH,
):
    """
    Build the FastAPI application.

    Parameters
    ----------
    config        : full settings.yaml dict (ignored when *web_config* is given).
    web_config    : pre-resolved :class:`WebDashboardConfig`.
    snapshot_path : override for tests.
    history_path  : override for tests.
    bars_path     : override for tests.
    """
    # NOTE: parameters of the route/dependency functions below are annotated
    # with builtins only.  This module uses `from __future__ import annotations`,
    # so FastAPI resolves annotations against MODULE globals — a name imported
    # into this function's local scope (e.g. Request) would not resolve and the
    # parameter would silently degrade into a required query parameter.
    from fastapi import Depends, FastAPI, Header, HTTPException, Query
    from fastapi.responses import HTMLResponse, JSONResponse

    cfg = web_config or load_web_config(config)

    app = FastAPI(
        title       = "regime-trader dashboard",
        description = "Read-only view of the trading bot state snapshot.",
        version     = "1.0.0",
        docs_url    = None,       # no interactive docs — this is an ops surface
        redoc_url   = None,
        openapi_url = None,
    )
    app.state.web_config    = cfg
    app.state.snapshot_path = snapshot_path
    app.state.history_path  = history_path
    app.state.bars_path     = bars_path

    def require_token(
        token: str = Query(default=""),
        authorization: str = Header(default=""),
    ) -> None:
        """Bearer-header or ?token= auth. No-op when no token is configured."""
        if not cfg.requires_auth:
            return
        supplied = token or ""
        if authorization.lower().startswith("bearer "):
            supplied = authorization[7:].strip() or supplied
        if not _tokens_match(supplied, cfg.auth_token):
            raise HTTPException(
                status_code = 401,
                detail      = "Missing or invalid dashboard token.",
                headers     = {"WWW-Authenticate": "Bearer"},
            )

    @app.get("/", response_class=HTMLResponse, dependencies=[Depends(require_token)])
    def index() -> HTMLResponse:
        return HTMLResponse(_read_index_html())

    @app.get("/api/state", dependencies=[Depends(require_token)])
    def api_state() -> JSONResponse:
        snap, err = load_snapshot(app.state.snapshot_path)
        return JSONResponse(build_state_payload(snap, err))

    @app.get("/api/history", dependencies=[Depends(require_token)])
    def api_history(limit: int = Query(default=HISTORY_MAX_POINTS, ge=1, le=50000)) -> JSONResponse:
        snap, _ = load_snapshot(app.state.snapshot_path)
        return JSONResponse(session_history(snap, app.state.history_path, limit=limit))

    @app.get("/api/bars", dependencies=[Depends(require_token)])
    def api_bars(
        symbol: str = Query(default=""),
        limit:  int = Query(default=BARS_MAX_POINTS, ge=1, le=2000),
    ) -> JSONResponse:
        data, err = load_bars(app.state.bars_path)
        return JSONResponse(build_bars_payload(data, err, symbol=symbol or None, limit=limit))

    @app.get("/healthz")
    def healthz() -> JSONResponse:
        snap, _ = load_snapshot(app.state.snapshot_path)
        status, body = health_status(snap)
        return JSONResponse(body, status_code=status)

    return app


def _tokens_match(supplied: str, expected: str) -> bool:
    """Constant-time token comparison."""
    import hmac
    return hmac.compare_digest(str(supplied), str(expected))


def run_web_dashboard(
    config: Optional[dict] = None,
    host: Optional[str] = None,
    port: Optional[int] = None,
) -> None:
    """
    Blocking entry point used by ``python main.py --web-dashboard``.

    Raises ValueError on an unsafe host/token combination (see
    :func:`load_web_config`) and ImportError when FastAPI/uvicorn are missing.
    """
    try:
        import uvicorn
    except ImportError as exc:                          # pragma: no cover - env dependent
        raise ImportError(
            "The web dashboard needs FastAPI and uvicorn:  pip install -r requirements.txt"
        ) from exc

    cfg = load_web_config(config, host=host, port=port)
    app = create_app(web_config=cfg)

    logger.info(
        "Web dashboard on %s  (auth=%s, snapshot=%s)",
        cfg.url, "on" if cfg.requires_auth else "off", SNAPSHOT_PATH,
    )
    if not cfg.is_loopback:
        logger.warning(
            "Web dashboard bound to %s — reachable beyond this machine. "
            "Prefer a Tailscale/cloudflared tunnel over opening a port.", cfg.host,
        )

    # Access logging is off by default — a dashboard polled every 5 seconds
    # fills a log with nothing anyone wants to read.  DASHBOARD_ACCESS_LOG
    # turns it on, which is the only way to tell "the page never reached the
    # server" apart from "the page arrived and the client failed to render
    # it": without it, a blank Telegram Mini App leaves no evidence at all.
    access_log = _env_flag("DASHBOARD_ACCESS_LOG")
    uvicorn.run(
        app,
        host       = cfg.host,
        port       = cfg.port,
        log_level  = "info" if access_log else "warning",
        access_log = access_log,
    )
